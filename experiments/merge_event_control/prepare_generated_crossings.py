"""Find a frozen transverse crossing while preserving generated road and actor states."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from collision_evaluation import BOX, write_json
from geometry import GATE_OFFSET, Path as RoutePath
from prepare_waymo import closest_lanes, downstream
from utils.collision_helpers import batched_collision_checker


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from analyze_conflict_points import crossings, polyline


def crossing_candidate(data, *, require_clipped_route_support=False):
    states = data["agents"][:, 0]
    ego = data.get("ego_index", len(states) - 1)
    lanes = np.asarray(data["lanes"], dtype=float)
    graph = data["lane_graph"].copy()
    route = list(data["route_lane_indices"])
    lengths = np.linalg.norm(np.diff(lanes, axis=1), axis=-1).sum(axis=1)
    speed = np.linalg.norm(states[:, 2:4], axis=1)
    moving = (data["agent_types"].argmax(axis=1) == 1) & (states[:, 7] == 1) & (speed >= 1) & (speed <= 20)
    if not moving[ego] or moving.sum() < 2 or not route:
        return None, "no_moving_vehicle_pair"
    visible = states[:, 7] == 1
    indices = np.arange(len(states))
    keep = []
    for u, v in graph.edges:
        if np.linalg.norm(lanes[u, -1] - lanes[v, 0]) > 1.25:
            keep.append((u, v))
    graph.remove_edges_from(keep)
    e_poly = polyline(np.concatenate(lanes[route]))
    if len(e_poly[0]) < 2:
        return None, "insufficient_ego_route"
    matched = closest_lanes(lanes, states)
    sampled_route = polyline(data["route"]) if require_clipped_route_support else None
    if sampled_route is not None and sampled_route[3][-1] < 8:
        return None, "insufficient_ego_route"
    for actor in np.flatnonzero(moving & (matched >= 0)):
        if actor == ego or matched[actor] in route:
            continue
        actor_route = downstream(graph, lengths, int(matched[actor]), forbidden=route)
        a_poly = polyline(np.concatenate(lanes[actor_route]))
        for hit in crossings(e_poly, a_poly):
            station = np.array([hit["t1"] * e_poly[3][-1], hit["t2"] * a_poly[3][-1]])
            if np.any(np.array([e_poly[3][-1], a_poly[3][-1]]) - station < 8):
                continue
            if sampled_route is not None:
                points, segments, lengths, cumulative = sampled_route
                displacement = np.array([hit["x"], hit["y"]]) - points[:-1]
                fraction = np.clip(np.sum(displacement * segments, axis=1)
                                   / lengths ** 2, 0, 1)
                distances = np.linalg.norm(displacement - fraction[:, None] * segments, axis=1)
                closest = distances.argmin()
                station_on_route = cumulative[closest] + fraction[closest] * lengths[closest]
                remaining = cumulative[-1] - station_on_route
                if distances[closest] > 1.8 or remaining < 8:
                    continue
            pair = np.stack((states[ego], states[actor]))
            paths = [RoutePath([], [line[0]], gate_station=s)
                     for line, s in zip((e_poly, a_poly), station, strict=True)]
            approach = np.array([path.project(state) for path, state in zip(paths, pair, strict=True)])[:, :, 0]
            times = -(approach[:, 0] + GATE_OFFSET) / speed[[ego, actor]]
            if ((approach[:, 1] > 1.8).any() or (approach[:, 2] < 0.75).any()
                    or min(times) < 1.2 or max(times) > 6 or abs(times[0] - times[1]) > 2.5):
                continue
            if any(batched_collision_checker(states[index, BOX][None, None],
                   states[visible & (indices != index)][:, None, BOX]).any() for index in (ego, actor)):
                continue
            crossing = [{"points": line[0], "station": float(s), "lanes": nodes}
                        for line, s, nodes in zip((e_poly, a_poly), station, (route, actor_route), strict=True)]
            return {"paths": crossing, "ego": int(ego), "actor": int(actor),
                    "xy": [hit["x"], hit["y"]], "initial_cv_times_s": times.tolist()}, None
    return None, "no_supported_crossing"


def prepare(source, output, partial_route_length=None, exclude_source=None):
    entries = []
    excluded = Counter()
    excluded_names = {p.name for p in exclude_source.glob("*.pkl")} if exclude_source else set()
    files = sorted(p for p in source.glob("*.pkl") if p.name not in excluded_names)
    if not files:
        raise ValueError("No generated simulation environments")
    if partial_route_length is not None:
        from utils.lane_graph_helpers import resample_polyline_every
        from utils.sim_env_helpers import postprocess_sim_env
    pending = {}
    for file in files:
        original = file.read_bytes()
        data = pickle.loads(original)
        if partial_route_length is not None:
            if len(resample_polyline_every(data["route"], every=1)) < partial_route_length:
                excluded["short_generated_route"] += 1
                continue
            data = postprocess_sim_env(data, partial_route_length, "waymo")
            if not data["route_lane_indices"]:
                excluded["no_postprocessed_route"] += 1
                continue
        crossing, reason = crossing_candidate(data)
        if crossing is None:
            excluded[reason] += 1
            continue
        data["crossing_paths"] = crossing["paths"]
        payload = pickle.dumps(data)
        pending[file.name] = payload
        entries.append({"scene": file.name, "source": file.stem, "site": "Scenario Dreamer Waymo",
                        "source_ego_index": crossing["ego"], "crossing_xy": crossing["xy"],
                        "nearest_moving_vehicle": crossing["actor"],
                        "ego_actor_cv_times_s": crossing["initial_cv_times_s"],
                        "candidate_vehicles": [{"actor_index": crossing["actor"],
                                                "merge_node": int(crossing["paths"][0]["lanes"][0])}],
                        "source_sha256": hashlib.sha256(original).hexdigest(),
                        "snapshot_sha256": hashlib.sha256(payload).hexdigest()})
    maps = output / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    for name, payload in pending.items():
        path = maps / name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Frozen generated crossing snapshot changed: {path}")
        if not path.exists():
            path.write_bytes(payload)
    manifest = {"fixture": "Scenario Dreamer generated transverse crossing", "source": source.as_posix(),
                "scanned": len(files), "scenes": entries, "exclusions": dict(excluded)}
    if partial_route_length is not None:
        manifest["postprocessed_route_length_m"] = partial_route_length
    if excluded_names:
        manifest["excluded_source_filenames"] = sorted(excluded_names)
    path = output / "cohort_testing.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen generated crossing membership changed")
    write_json(path, manifest)
    print(f"Selected {len(entries)}/{len(files)} generated crossings; {dict(excluded)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial-route-length", type=int)
    parser.add_argument("--exclude-source", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output, args.partial_route_length, args.exclude_source)
