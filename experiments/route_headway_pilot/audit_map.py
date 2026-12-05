"""Inspect whether the bundled maps can support a topology-sensitive pilot."""
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAPS = ROOT / "metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles"


def nearest_lane(lanes, state):
    start = lanes[:, :-1, :2]
    delta = np.diff(lanes[:, :, :2], axis=1)
    length = np.linalg.norm(delta, axis=-1)
    tangent = delta / np.maximum(length[..., None], 1e-8)
    relative = state[:2] - start
    aligned = tangent @ np.array([np.cos(state[4]), np.sin(state[4])]) >= 0.75
    along = np.clip(np.sum(relative * tangent, axis=-1), 0, length)
    d = np.linalg.norm(relative - along[..., None] * tangent, axis=-1)
    d[~aligned] = np.inf
    lane, step = np.unravel_index(d.argmin(), d.shape)
    return int(lane) if d[lane, step] <= 2.0 else None


def main():
    items = []
    for file in sorted(MAPS.glob("*.pkl")):
        with file.open("rb") as handle:
            data = pickle.load(handle)
        lanes = data["lanes"]
        graph = data["lane_graph"]
        route = [int(v) for v in data["route_lane_indices"]]
        assert set(graph.nodes()).issubset(range(len(lanes)))
        assert all(graph.has_edge(a, b) for a, b in zip(route, route[1:]))
        merge_nodes = [node for node in route if graph.in_degree(node) >= 2]
        ego = data["agents"][-1, 0]
        vehicle_mask = (data["agent_types"][:-1, 1] == 1) & (data["agents"][:-1, 0, 7] == 1)
        descriptors = []
        nearby = []
        for index in np.flatnonzero(vehicle_mask):
            actor = data["agents"][index, 0]
            distance = float(np.linalg.norm(actor[:2] - ego[:2]))
            if distance > 45 or np.linalg.norm(actor[2:4]) < 2:
                continue
            nearby.append((distance, int(index)))
            lane = nearest_lane(lanes, actor)
            if lane is None or lane in route:
                continue
            reachable = set(nx.single_source_shortest_path_length(graph, lane, cutoff=3))
            merge = next((node for node in merge_nodes if node != lane and node in reachable
                          and np.linalg.norm(lanes[node, 0, :2] - ego[:2]) <= 55), None)
            if merge is not None:
                descriptors.append({"actor_index": int(index), "actor_lane": lane, "merge_node": merge})
        items.append({"scene": file.name, "route_with_incoming_merge": bool(merge_nodes),
                      "candidate_vehicles": descriptors, "available_keys": sorted(data),
                      "nearest_moving_vehicle": min(nearby)[1] if nearby else None})
    result = {"scene_count": len(items), "routes_with_incoming_merge": sum(i["route_with_incoming_merge"] for i in items),
              "scenes_with_candidate_merger": sum(bool(i["candidate_vehicles"]) for i in items),
              "nearest_moving_vehicle_outside_merge_candidate_set": sum(
                  bool(i["candidate_vehicles"]) and i["nearest_moving_vehicle"] not in
                  {a["actor_index"] for a in i["candidate_vehicles"]} for i in items),
              "map_keys": sorted(set().union(*(i["available_keys"] for i in items))),
              "scope": "graph reachability and heading-aligned proximity screen only, not regulatory or rollout evidence",
              "scenes": items}
    (HERE / "map_capacity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    main()
