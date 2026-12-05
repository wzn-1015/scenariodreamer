"""Find recorded vehicle pairs that actually traverse a common mapped crossing."""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from av2_forecast_audit import assign_lanes
from av2_matched_sim import navigation_route
from collision_evaluation import BOX, HERE, write_json
from prepare_interaction_tapers import load_lanes
from utils.collision_helpers import batched_collision_checker

sys.path.insert(0, str(HERE.parents[1]))
from scripts.analyze_conflict_points import crossings, polyline


def mapped_crossings(lanes, centers):
    lines = {key: polyline(center) for key, center in centers.items()}
    for first, second in combinations(sorted(lines), 2):
        if second in lanes[first]["successors"] or first in lanes[second]["successors"]:
            continue
        for cross in crossings(lines[first], lines[second]):
            headings = []
            for line, fraction in ((lines[first], cross["t1"]), (lines[second], cross["t2"])):
                _, segments, sizes, arc = line
                index = np.clip(np.searchsorted(arc, arc[-1] * fraction, side="right") - 1, 0, len(segments) - 1)
                headings.append(segments[index] / sizes[index])
            if abs(headings[0] @ headings[1]) <= np.cos(np.deg2rad(25)):
                yield (first, second), cross, headings


def paired_passages(track_file, points):
    tracks = pd.read_csv(track_file)
    xy = tracks[["x", "y"]].to_numpy()
    yaw = tracks["psi_rad"].to_numpy()
    direction = np.column_stack((np.cos(yaw), np.sin(yaw)))
    tree = cKDTree(xy)
    pairs = {}
    for lanes, cross, headings in points:
        center = np.array([cross["x"], cross["y"]])
        nearby = np.array(tree.query_ball_point(center, 2.5), dtype=int)
        if not len(nearby):
            continue
        distances = np.linalg.norm(xy[nearby] - center, axis=1)
        order = nearby[np.argsort(distances, kind="stable")]
        passages = []
        for heading in headings:
            indices = order[(direction[order] @ heading) >= 0.68]
            arrivals = tracks.iloc[indices].drop_duplicates("track_id")[["track_id", "timestamp_ms"]]
            passages.append(list(arrivals.itertuples(index=False, name=None)))
        for (left, ta), (right, tb) in product(*passages):
            gap = abs(ta - tb)
            if left == right or not 500 <= gap <= 5000:
                continue
            key = tuple(sorted((int(left), int(right))))
            if key not in pairs or gap < pairs[key]["arrival_gap_ms"]:
                pairs[key] = {"tracks": [int(left), int(right)], "lanes": list(lanes),
                              "xy": center.tolist(), "arc_fractions": [cross["t1"], cross["t2"]],
                              "arrival_timestamp_ms": [int(ta), int(tb)], "arrival_gap_ms": int(gap)}
    return list(pairs.values())


def run(source, out, map_pattern="*Intersection*.osm"):
    report = {}
    for map_file in sorted((source / "maps").glob(map_pattern)):
        lanes, centers, _ = load_lanes(map_file)
        points = list(mapped_crossings(lanes, centers))
        records = {}
        for recording in sorted((source / "recorded_trackfiles" / map_file.stem).glob("vehicle_tracks_*.csv")):
            records[recording.name] = paired_passages(recording, points)
        report[map_file.stem] = {"map_crossing_points": len(points), "pairs_by_recording": records}
        print(map_file.stem, len(points), [len(pairs) for pairs in records.values()], flush=True)
    write_json(out, report)


def mapped_length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def snapshot_candidates(capacity, source, output, lead_times, min_downstream=0, max_transitions=1, min_speed=3):
    catalog = json.loads(capacity.read_text(encoding="utf-8"))
    reasons = Counter()
    accepted = []
    for site, meta in catalog.items():
        lanes, centers, _ = load_lanes(source / "maps" / f"{site}.osm")
        graph = nx.DiGraph()
        graph.add_nodes_from(centers)
        graph.add_edges_from((lane, successor) for lane in centers for successor in lanes[lane]["successors"]
                             if successor in centers and np.linalg.norm(centers[lane][-1] - centers[successor][0]) <= 3)
        approaches = dict(nx.all_pairs_shortest_path(graph, cutoff=max_transitions))
        available = {lane: mapped_length(np.concatenate([centers[key]
                     for key in navigation_route(graph, centers, [lane])])) for lane in centers}
        lane_lengths = {lane: mapped_length(center) for lane, center in centers.items()}
        for filename, candidates in meta["pairs_by_recording"].items():
            raw = pd.read_csv(source / "recorded_trackfiles" / site / filename)
            by_track = {int(t): group.set_index("timestamp_ms") for t, group in raw.groupby("track_id")}
            by_time = {int(t): group for t, group in raw.groupby("timestamp_ms")}
            if min_downstream:
                supported = [candidate for candidate in candidates if all(
                    available[lane] - fraction * lane_lengths[lane] >= min_downstream
                    for lane, fraction in zip(candidate["lanes"], candidate["arc_fractions"]))]
                reasons["short_downstream_route"] += len(candidates) - len(supported)
                candidates = supported
            ordered = sorted(candidates, key=lambda x: (x["arrival_gap_ms"], x["arrival_timestamp_ms"], x["tracks"]))
            for candidate, lead in product(ordered, lead_times):
                tick = min(candidate["arrival_timestamp_ms"]) - lead
                states = [by_track[track].reindex(tick + 100 * np.arange(25)) for track in candidate["tracks"]]
                columns = ["x", "y", "vx", "vy", "psi_rad", "length", "width"]
                start = np.stack([state[columns].to_numpy(dtype=float) for state in states])
                if not np.isfinite(start).all():
                    reasons["incomplete_future"] += 1
                    continue
                actor_states = start[:, 0]
                speeds = np.linalg.norm(actor_states[:, 2:4], axis=1)
                if min(speeds) < min_speed or max(speeds) > 20:
                    reasons["initial_speed"] += 1
                    continue
                queries = pd.DataFrame(actor_states[:, :5], index=candidate["tracks"],
                                       columns=["position_x", "position_y", "velocity_x", "velocity_y", "heading"])
                matched = assign_lanes(queries, centers)
                active_lanes = [matched[track][0] if track in matched else None for track in candidate["tracks"]]
                paths = [approaches.get(start_lane, {}).get(cross_lane)
                         for start_lane, cross_lane in zip(active_lanes, candidate["lanes"])]
                if not all(paths):
                    reasons["route_support"] += 1
                    continue
                initial = by_time[tick]
                for track, state in zip(candidate["tracks"], actor_states):
                    others = initial[initial["track_id"].ne(track)][columns].to_numpy(dtype=float)
                    if batched_collision_checker(state[BOX][None, None], others[:, BOX][:, None]).any():
                        reasons["initial_contact"] += 1
                        break
                else:
                    accepted.append({"site": site, "recording": filename, **candidate,
                                     "initial_timestamp_ms": tick, "initial_lanes": active_lanes, "lead_ms": lead,
                                     "approach_lanes": paths, "initial_speeds_m_s": speeds.tolist()})
                    break
    report = {"snapshots": accepted, "rejected_candidates": reasons, "lead_times_ms": lead_times,
              "minimum_downstream_m": min_downstream, "max_approach_lane_transitions": max_transitions,
              "minimum_initial_speed_m_s": min_speed,
              "selection": "First feasible observed pair per recording ordered by arrival gap. Uses later observed tracks for construction only."}
    write_json(output, report)
    print(json.dumps(dict(Counter(row["site"] for row in accepted))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--planned-snapshots", type=Path)
    parser.add_argument("--lead-ms", type=int, nargs="+", default=[1500])
    parser.add_argument("--min-downstream", type=float, default=0)
    parser.add_argument("--max-transitions", type=int, choices=(1, 2), default=1)
    parser.add_argument("--min-speed", type=float, default=3)
    parser.add_argument("--map-pattern", default="*Intersection*.osm")
    args = parser.parse_args()
    if args.planned_snapshots:
        snapshot_candidates(args.planned_snapshots, args.source, args.output, args.lead_ms, args.min_downstream,
                            args.max_transitions, args.min_speed)
    else:
        run(args.source, args.output, args.map_pattern)
