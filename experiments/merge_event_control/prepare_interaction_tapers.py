"""Find matched initial states at mapped taper joins in INTERACTION recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyproj

from av2_forecast_audit import assign_lanes
from av2_motion_fidelity import ORIGIN
from collision_evaluation import write_json
from prepare_av2_motion_cohort import qualify


def resample_boundary(points, n):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] <= 1e-6:
        return np.broadcast_to(points[0], (n, 2))
    dist = np.linspace(0, arc[-1], n)
    return np.column_stack([np.interp(dist, arc, points[:, j]) for j in range(2)])


def load_lanes(filename, *, include_boundaries=False):
    root = ET.parse(filename).getroot()
    projection = pyproj.Proj(proj="utm", zone=31, ellps="WGS84")
    origin = np.asarray(projection(0, 0))
    xy = {node.get("id"): np.asarray(projection(float(node.get("lon")), float(node.get("lat")))) - origin
          for node in root.findall("node")}
    ways = {way.get("id"): [node.get("ref") for node in way.findall("nd")] for way in root.findall("way")}
    bounds = {}
    centers = {}
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("subtype") not in {"highway", "road"}:
            continue
        members = {member.get("role"): member.get("ref") for member in relation.findall("member")}
        a, b = [ways[members[side]] for side in ("left", "right")]
        left, right = [np.stack([xy[node] for node in boundary]) for boundary in (a, b)]
        ends = [0, -1]
        if np.linalg.norm(left[ends] - right[ends[::-1]], axis=1).sum() < np.linalg.norm(
                left[ends] - right[ends], axis=1).sum():
            b, right = b[::-1], right[::-1]
        lane = int(relation.get("id"))
        bounds[lane] = (a, b)
        size = max(len(a), len(b), 8)
        centers[lane] = (resample_boundary(left, size) + resample_boundary(right, size)) / 2
    edges = {i: [j for j, (c, d) in bounds.items() if j != i and (a[-1], b[-1]) == (c[0], d[0])]
             for i, (a, b) in bounds.items()}
    tapers = []
    for taper, (a, b) in bounds.items():
        if edges[taper] or np.linalg.norm(xy[a[-1]] - xy[b[-1]]) > 0.2:
            continue
        for across, (c, d) in bounds.items():
            shared = (len(set(a).intersection(d)) >= 2 or len(set(b).intersection(c)) >= 2)
            if across == taper or not shared or len(edges[across]) != 1:
                continue
            successor = edges[across][0]
            if np.linalg.norm(centers[taper][-1] - centers[successor][0]) <= 3:
                tapers.append((across, taper, successor))
    for _, taper, successor in tapers:
        edges[taper].append(successor)
    lanes = {i: {"id": i, "lane_type": "VEHICLE", "successors": edges[i],
                 "centerline": [{"x": x, "y": y} for x, y in center]}
             for i, center in centers.items()}
    if include_boundaries:
        polygons = {lane: np.stack([xy[node] for node in left + right[::-1]])
                    for lane, (left, right) in bounds.items()}
        return lanes, centers, sorted(set(tapers)), polygons
    return lanes, centers, sorted(set(tapers))


def eligible_pairs(frame, centers, gates):
    speed = np.linalg.norm(frame[["velocity_x", "velocity_y"]], axis=1)
    fast = frame[(speed >= 3) & (speed <= 20)].set_index("track_id")
    if len(fast) < 2:
        return
    nearest = assign_lanes(fast, centers)
    for main, taper, after in gates:
        ego = sorted((dist, track) for track, (lane, dist) in nearest.items() if lane == main)
        merging = sorted((dist, track) for track, (lane, dist) in nearest.items() if lane == taper)
        for _, lead in ego:
            for _, entering in merging:
                yield {"lane_a": main, "lane_b": taper, "shared_lane": after,
                       "track_a": lead, "track_b": entering}


def prepare(source, output, downstream_m):
    maps = output / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    cases, statistics = [], {}
    for map_path in sorted((source / "maps").glob("*Merging*.osm")):
        lanes, centers, tapers = load_lanes(map_path)
        site = map_path.stem
        stats = Counter()
        statistics[site] = {"mapped_tapers": tapers, "exclusions": stats}
        if not tapers:
            continue
        lane_ids = {lane: idx for idx, lane in enumerate(sorted(lanes))}
        for path in sorted((source / "recorded_trackfiles" / site).glob("vehicle_tracks_*.csv")):
            read = pd.read_csv(path).rename(columns={"x": "position_x", "y": "position_y",
                                                     "vx": "velocity_x", "vy": "velocity_y", "psi_rad": "heading"})
            read["timestep"] = read["timestamp_ms"] // 100
            read["object_type"] = "vehicle"
            read["observed"] = True
            read["track_id"] = read["track_id"].astype(str)
            record = f"{site}_{path.stem[-3:]}"
            found = set()
            relevant = read[read["timestep"].mod(5).eq(0)]
            for tick, frame in relevant.groupby("timestep", sort=True):
                if len(found) == len(tapers):
                    break
                known = set(tapers) - found
                gates = sorted(known)
                for pair in eligible_pairs(frame, centers, gates):
                    gate = (pair["lane_a"], pair["lane_b"], pair["shared_lane"])
                    if gate in found:
                        continue
                    window = read.loc[read["timestep"].between(tick, tick + 24)].copy()
                    window["timestep"] += ORIGIN - tick
                    name = f"{record}_{gate[-1]}"
                    result, reason = qualify(name, site, window, lanes, pair, lane_ids, downstream_m=downstream_m)
                    if result is None:
                        stats[reason] += 1
                        continue
                    env, case = result
                    case.update({"source": record, "recording": path.name, "timestamp_ms": int(tick * 100),
                                 "site": site, "taper_lane": gate[1], "main_lane": gate[0], "receiving_lane": gate[2]})
                    payload = pickle.dumps(env)
                    destination = maps / case["scene"]
                    if destination.exists() and destination.read_bytes() != payload:
                        raise ValueError(f"Frozen map changed for {name}")
                    destination.write_bytes(payload)
                    cases.append(case)
                    found.add(gate)
            print(record, len(found), len(tapers), flush=True)
    manifest = {"input": "INTERACTION DR v1.1", "geometry": "inferred shared successor at tapered lane end",
                "policy": "earliest qualifying initial snapshot per recording and mapped taper",
                "minimum_downstream_m": downstream_m, "scenes": cases, "sites": statistics}
    manifest_path = output / "cohort_testing.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen interaction taper cohort changed")
    write_json(manifest_path, manifest)
    print(f"{len(cases)} admitted test snapshots", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--downstream-m", type=float, default=40)
    args = parser.parse_args()
    prepare(args.source, args.output, args.downstream_m)
