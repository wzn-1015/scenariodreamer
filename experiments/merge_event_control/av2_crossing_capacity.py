"""Measure observed two-vehicle approach coverage at transverse lane crossings."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from av2_forecast_audit import ORIGIN, STATE_COLUMNS, assign_lanes
from av2_matched_sim import load_scene
from av2_motion_fidelity import CACHE
from collision_evaluation import HERE, write_json

sys.path.insert(0, str(HERE.parents[1]))
from scripts.analyze_conflict_points import crossings, polyline


def angle_and_height(center, fraction):
    xy = center[:, :2]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    station = length[-1] * fraction
    height = np.interp(station, length, center[:, 2])
    before = [np.interp(station - 0.2, length, xy[:, j]) for j in (0, 1)]
    after = [np.interp(station + 0.2, length, xy[:, j]) for j in (0, 1)]
    delta = np.asarray(after) - before
    return height, delta / max(np.linalg.norm(delta), 1e-6)


def approachable(tracks, lanes, follow_successor=False, *, slow_approach=False):
    vehicle_lanes = {lane["id"]: lane for lane in lanes.values()
                     if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    centers = {i: np.array([(xy["x"], xy["y"], xy.get("z", np.nan)) for xy in lane["centerline"]])
               for i, lane in vehicle_lanes.items()}
    present = tracks[tracks["timestep"].eq(ORIGIN) & tracks["observed"] & tracks["object_type"].eq("vehicle")]
    speed = np.linalg.norm(present[STATE_COLUMNS[2:4]], axis=1)
    minimum_speed = 1 if slow_approach else 3
    present = present[(speed >= minimum_speed) & (speed <= 20)].set_index("track_id")
    if len(present) < 2:
        return [], Counter()
    assigned = assign_lanes(present, {i: pts[:, :2] for i, pts in centers.items()})
    lengths = {i: polyline(center[:, :2]) for i, center in centers.items()}
    vehicles = {track: np.linalg.norm(present.loc[track, STATE_COLUMNS[2:4]].to_numpy(dtype=float))
                for track in assigned}
    options = {}
    for track, (lane, remaining) in assigned.items():
        options[track] = [(lane, remaining - lengths[lane][-1][-1])]
        if follow_successor:
            for successor in vehicle_lanes[lane]["successors"]:
                if successor not in centers:
                    continue
                gap = np.linalg.norm(centers[lane][-1, :2] - centers[successor][0, :2])
                if gap <= 1.0:
                    options[track].append((successor, remaining + gap))
    observed = tracks[tracks["timestep"].between(ORIGIN, ORIGIN + 24)].groupby("track_id")["timestep"].nunique()
    rejections = Counter()
    results = []
    candidates = ((a, b, left, right, start_a, start_b) for a, b in combinations(sorted(assigned), 2)
                  for left, start_a in options[a] for right, start_b in options[b])
    cache = {}
    for a, b, left, right, start_a, start_b in candidates:
        if slow_approach and min(vehicles[a], vehicles[b]) >= 3:
            continue
        if left == right or right in vehicle_lanes[left]["successors"] or left in vehicle_lanes[right]["successors"]:
            continue
        la, lb = lengths[left], lengths[right]
        pair = (left, right)
        if pair not in cache:
            cache[pair] = crossings(la, lb)
        for hit in cache[pair]:
            va, da = angle_and_height(centers[left], hit["t1"])
            vb, db = angle_and_height(centers[right], hit["t2"])
            if not np.isfinite([va, vb]).all() or abs(va - vb) > 2 or abs(da @ db) > np.cos(np.deg2rad(25)):
                rejections["angle_or_elevation"] += 1
                continue
            approach = np.array((start_a + hit["t1"] * la[-1][-1], start_b + hit["t2"] * lb[-1][-1]))
            eta = approach / np.array((vehicles[a], vehicles[b]))
            if min(eta) < 1.2 or max(eta) > 6 or abs(eta[0] - eta[1]) > 2.5 or max(approach) > 45:
                rejections["approach_window"] += 1
                continue
            if min(observed.get(a, 0), observed.get(b, 0)) < 25:
                rejections["missing_motion_window"] += 1
                continue
            results.append({"tracks": [a, b], "lanes": [left, right], "arc_fractions": [hit["t1"], hit["t2"]],
                            "crossing_xy": [hit["x"], hit["y"]], "approach_eta_s": eta.tolist()})
    return results, rejections


def run(ids_path, output, follow_successor=False, exclude_scan=None, limit=1024):
    # Use later source blocks, disjoint from both closed-loop inputs and the short-motion audit's source blocks.
    excluded = set()
    for name in ("av2_motion_transfer_expansion", "av2_motion_transfer_anchor_challenge"):
        cases = json.loads((HERE / name / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
        excluded.update(case["source"] for case in cases)
    if exclude_scan is not None:
        excluded.update(json.loads(exclude_scan.read_text(encoding="utf-8"))["scanned"])
    source = json.loads(ids_path.read_text(encoding="utf-8"))[1024:]
    ids = [scene for scene in source if scene not in excluded][:limit]
    cache = CACHE.with_name("forecast_expansion")
    rows, removed = [], Counter()
    for index, scene in enumerate(ids, 1):
        tracks, lanes = load_scene(cache, scene)
        pairs, rejections = approachable(tracks, lanes, follow_successor)
        removed.update(rejections)
        if pairs:
            example = min(pairs, key=lambda pair: abs(pair["approach_eta_s"][0] - pair["approach_eta_s"][1]))
            rows.append({"scene": scene, "pair_candidates": len(pairs), "example": example})
        if index % 256 == 0:
            print(f"{index}/{len(ids)} scanned, {len(rows)} crossing scenes", flush=True)
    report = {"scanned": ids, "source_count": len(ids), "eligible_scenes": len(rows), "rows": rows,
              "follow_one_successor": follow_successor,
              "pair_rejections": removed}
    write_json(output, report)


def recorded_conflicts(capacity_path, output):
    cases = json.loads(capacity_path.read_text(encoding="utf-8"))["rows"]
    cache = CACHE.with_name("forecast_expansion")
    steps = np.arange(61)
    rows = []
    for case in cases:
        tracks, _ = load_scene(cache, case["scene"])
        result = recorded_pair(tracks, case["example"], steps)
        rows.append({"scene": case["scene"], **result})
    counts = {"selected": len(rows), "both_fully_observed": sum(all(row["visible_in_full_window"]) for row in rows),
              "both_observed_near_center": sum(all(time is not None for time in row["first_near_center_s"]) for row in rows),
              "simultaneously_near_center": sum(row["simultaneously_near_center"] for row in rows)}
    write_json(output, {"counts": counts, "rows": rows})
    print(json.dumps(counts), flush=True)


def recorded_pair(tracks, example, steps):
    center = np.array(example["crossing_xy"])
    near, fully_observed = [], []
    for track in example["tracks"]:
        record = tracks.loc[tracks["track_id"].eq(track)].set_index("timestep")
        points = record.reindex(ORIGIN + steps)[STATE_COLUMNS[:2]].to_numpy(dtype=float)
        observed = np.isfinite(points).all(axis=1)
        fully_observed.append(bool(observed.all()))
        near.append(np.linalg.norm(points - center, axis=1) <= 2.5)
    times = [float(steps[inside][0] * 0.1) if inside.any() else None for inside in near]
    return {"visible_in_full_window": fully_observed, "first_near_center_s": times,
            "simultaneously_near_center": bool((near[0] & near[1]).any())}


def recorded_route_support(capacity_path, output):
    capacity = json.loads(capacity_path.read_text(encoding="utf-8"))
    cases = capacity["rows"]
    cache = CACHE.with_name("forecast_expansion")
    steps = np.arange(61)
    retained = []
    for case in cases:
        tracks, lanes = load_scene(cache, case["scene"])
        pairs, _ = approachable(tracks, lanes, capacity.get("follow_one_successor", True))
        for pair in pairs:
            outcome = recorded_pair(tracks, pair, steps)
            if all(time is not None for time in outcome["first_near_center_s"]):
                retained.append({"scene": case["scene"], "crossing": pair, "observed": outcome})
    counts = {"source_count": capacity["source_count"], "possible_scenes": len(cases),
              "recorded_path_pairs": len(retained), "recorded_path_scenes": len({x["scene"] for x in retained}),
              "simultaneously_near_center": sum(row["observed"]["simultaneously_near_center"] for row in retained)}
    write_json(output, {"counts": counts, "rows": retained})
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-manifest", type=Path)
    mode.add_argument("--recorded-check", type=Path)
    mode.add_argument("--recorded-route-support", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--follow-successor", action="store_true")
    parser.add_argument("--exclude-scan", type=Path)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.recorded_check:
        recorded_conflicts(args.recorded_check, args.output)
    elif args.recorded_route_support:
        recorded_route_support(args.recorded_route_support, args.output)
    else:
        run(args.source_manifest, args.output, args.follow_successor, args.exclude_scan, args.limit)
