"""Construct a disjoint initial-state cohort from official Waymo test preprocessing."""

import argparse
import json
import pickle
import random

import networkx as nx
import numpy as np

from geometry import GATE_OFFSET, Path
from rollout import HERE, ROOT
from utils.collision_helpers import batched_collision_checker
from utils.lane_graph_helpers import resample_polyline, resample_polyline_every
from utils.metrics_helpers import get_networkx_lane_graph


def closest_lanes(lanes, states):
    start, delta = lanes[:, :-1], np.diff(lanes, axis=1)
    length = np.linalg.norm(delta, axis=-1)
    unit = delta / np.maximum(length[..., None], 1e-8)
    diff = states[:, None, None, :2] - start
    heading = np.column_stack((np.cos(states[:, 4]), np.sin(states[:, 4])))
    dot = np.einsum("ai,lpi->alp", heading, unit)
    advance = np.clip(np.einsum("alpi,lpi->alp", diff, unit), 0, length)
    distance = np.linalg.norm(diff - advance[..., None] * unit, axis=-1)
    distance[(dot < 0.75) | (length == 0)] = np.inf
    rows = distance.reshape(len(states), -1).argmin(axis=1)
    lane_ids, _ = np.unravel_index(rows, distance.shape[1:])
    return np.where(distance.reshape(len(states), -1)[np.arange(len(states)), rows] <= 1.8, lane_ids, -1)


def downstream(graph, lengths, start, forbidden=()):
    paths = [[start]]
    for _ in range(6):
        extensions = [p + [j] for p in paths for j in graph.successors(p[-1]) if j not in p and j not in forbidden]
        paths = sorted(paths + extensions, key=lambda seq: sum(lengths[seq]), reverse=True)[:12]
    return paths[0]


def candidate(data, min_downstream=25.0, simple_routes=False):
    raw = data["agent_states"]
    types = data["agent_types"].argmax(axis=1)
    vehicle = (types == 0) & (raw[:, 2] >= 3.0) & (raw[:, 2] <= 20.0)
    if not vehicle[0] or vehicle.sum() < 2:
        return None
    graph, lanes = get_networkx_lane_graph(data)
    if not any(v > 1 for _, v in graph.in_degree()):
        return None
    lengths = np.linalg.norm(np.diff(lanes, axis=1), axis=-1).sum(axis=1)
    for a, b in list(graph.edges()):
        if np.linalg.norm(lanes[a, -1] - lanes[b, 0]) > 1.25:
            graph.remove_edge(a, b)

    yaw = np.arctan2(raw[:, 4], raw[:, 3])
    states = np.column_stack((raw[:, :2], raw[:, 2] * np.cos(yaw), raw[:, 2] * np.sin(yaw), yaw,
                              raw[:, 5:7], np.ones(len(raw))))
    boxes = states[:, [0, 1, 4, 5, 6]]
    if batched_collision_checker(boxes[:1, None], boxes[1:, None]).any():
        return None
    lane = closest_lanes(lanes, states)
    if lane[0] < 0:
        return None
    ego_reach = nx.single_source_shortest_path(graph, lane[0], cutoff=3)
    best = None
    for actor in np.flatnonzero(vehicle & (lane >= 0) & (lane != lane[0])):
        reachable = nx.single_source_shortest_path(graph, lane[actor], cutoff=3)
        for merge, ego_nodes in ego_reach.items():
            if merge not in reachable or len(ego_nodes) < 2:
                continue
            actor_nodes = reachable[merge]
            if len(actor_nodes) < 2 or ego_nodes[-2] == actor_nodes[-2]:
                continue
            forbidden = set(ego_nodes[:-1]) | set(actor_nodes[:-1]) if simple_routes else ()
            after = downstream(graph, lengths, merge, forbidden)
            if sum(lengths[after]) < min_downstream:
                continue
            ego_path = Path(lanes[ego_nodes[:-1]], lanes[after])
            actor_path = Path(lanes[actor_nodes[:-1]], lanes[after])
            e_s, e_d, e_h = (x[0] for x in ego_path.project(states[0]))
            a_s, a_d, a_h = (x[0] for x in actor_path.project(states[actor]))
            e_eta, a_eta = -e_s / raw[0, 2], -a_s / raw[actor, 2]
            if (max(e_d, a_d) > 1.8 or min(e_h, a_h) < 0.75 or max(e_s, a_s) > -GATE_OFFSET - 2 or
                    not (1.2 <= e_eta <= 6 and 1.2 <= a_eta <= 6 and abs(e_eta - a_eta) <= 2.5)):
                continue
            cost = (abs(e_eta - a_eta), int(actor), int(merge))
            if best is None or cost < best[0]:
                best = (cost, ego_nodes[:-1] + after, actor, int(lane[actor]), int(merge), e_eta, a_eta)
    if best is None:
        return None
    _, route_nodes, actor, source, merge, e_eta, a_eta = best
    route = resample_polyline_every(np.concatenate(lanes[route_nodes]), every=1)
    start = np.linalg.norm(route - states[0, :2], axis=1).argmin()
    route = route[start:]
    if len(route) < 30:
        return None
    agents = np.roll(states, -1, axis=0)[:, None]
    environment = {"agents": agents, "agent_types": np.roll(np.eye(5)[types], -1, axis=0)[:, [4, 0, 1, 2, 3]],
                   "num_agents": len(agents), "lanes": np.array([resample_polyline(x, 50) for x in lanes]),
                   "num_lanes": len(lanes), "route": route, "lane_graph": graph, "route_lane_indices": route_nodes}
    nearest = min(np.flatnonzero(vehicle[1:]), key=lambda j: np.linalg.norm(agents[j, 0, :2] - states[0, :2]))
    label = {"candidate_vehicles": [{"actor_index": int(actor - 1), "actor_lane": source, "merge_node": merge}],
             "nearest_moving_vehicle": int(nearest), "ego_cv_eta": float(e_eta), "actor_cv_eta": float(a_eta),
             "downstream_length_m": float(sum(lengths[route_nodes[route_nodes.index(merge):]]))}
    return environment, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-scan", type=int, default=12000)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--prepared-only", action="store_true")
    args = parser.parse_args()
    cache = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    maps = HERE / "waymo_test/maps"
    maps.mkdir(parents=True, exist_ok=True)
    source_dir = maps if args.prepared_only else cache
    files = sorted((cache / p.name) for p in source_dir.glob("testing.tfrecord-*.pkl")
                   if p.stem.rsplit("_", 2)[-2] == "0")
    random.Random(47).shuffle(files)
    scenes, seen = [], set()
    for scanned, file in enumerate(files[:args.max_scan], 1):
        source = file.stem.rsplit("_", 2)[0]
        if source in seen:
            continue
        with file.open("rb") as handle:
            sample = pickle.load(handle)
        if sample["lg_type"] != 0:
            continue
        result = candidate(sample)
        if result is None:
            continue
        environment, label = result
        seen.add(source)
        label.update(scene=file.name, source=source)
        if not args.prepared_only:
            (maps / file.name).write_bytes(pickle.dumps(environment))
        scenes.append(label)
        print(f"{len(scenes)} qualifying out of {scanned} scanned: {file.name}", flush=True)
        if len(scenes) == args.count:
            break
    result = {"input": "preprocessed WOMD test initial snapshots (one per original source)",
              "scanned": scanned, "scenes": scenes}
    result["prepared_only"] = args.prepared_only
    (maps.parent / "cohort_testing.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
