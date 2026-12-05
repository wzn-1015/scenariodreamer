"""Build and evaluate unmodified simulation replays of frozen AV2 initial states."""

import argparse
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np
import pandas as pd

from av2_forecast_audit import ORIGIN, STATE_COLUMNS, choose_pair, paired_errors, write_json
from av2_route_support import segment_tangent
from utils.lane_graph_helpers import resample_polyline, resample_polyline_every


BOXES = {"vehicle": (1, 4.5, 1.8), "bus": (1, 11.0, 2.5), "pedestrian": (2, 0.6, 0.6),
         "cyclist": (3, 1.8, 0.6), "motorcyclist": (3, 2.1, 0.8), "riderless_bicycle": (4, 1.8, 0.6),
         "static": (4, 1.0, 1.0)}
STEPS = 24


def load_scene(cache, scene):
    folder = cache / scene
    tracks = pd.read_parquet(folder / f"scenario_{scene}.parquet")
    lanes = json.loads((folder / f"log_map_archive_{scene}.json").read_text(encoding="utf-8"))["lane_segments"]
    return tracks, lanes


def navigation_route(graph, centers, initial):
    route = list(initial)
    for _ in range(4):
        current = route[-1]
        heading = segment_tangent(centers[current], at_end=True)
        if heading is None:
            break
        candidates = []
        for neighbor in graph.successors(current):
            if neighbor in route:
                continue
            next_heading = segment_tangent(centers[neighbor], at_end=False)
            if next_heading is not None:
                candidates.append((float(-heading @ next_heading), neighbor))
        if not candidates:
            break
        route.append(min(candidates)[1])
    return route


def environment(tracks, raw_lanes, pair):
    present = tracks.loc[tracks["timestep"].eq(ORIGIN) & tracks["observed"]].sort_values("track_id")
    present = present.loc[present["object_type"].isin(BOXES)].set_index("track_id")
    present = present.loc[np.isfinite(present[STATE_COLUMNS]).all(axis=1)]
    ego, actor = pair["track_a"], pair["track_b"]
    present = present.loc[[track for track in present.index if track != ego] + [ego]]
    states = present[STATE_COLUMNS].to_numpy(dtype=float)
    dims = np.asarray([BOXES[kind] for kind in present["object_type"]])
    if {"length", "width"}.issubset(present.columns):
        measured = present[["length", "width"]].to_numpy(dtype=float)
        valid = (np.isfinite(measured) & (measured > 0)).all(axis=1)
        dims[valid, 1:] = measured[valid]
    agents = np.column_stack((states, dims[:, 1:], np.ones(len(present))))[:, None, :]
    kinds = np.eye(5)[dims[:, 0].astype(int)]
    raw = {lane["id"]: lane for lane in raw_lanes.values()}
    centers = {lane_id: np.array([(p["x"], p["y"]) for p in raw[lane_id]["centerline"]])
               for lane_id in sorted(raw) if raw[lane_id]["lane_type"] == "VEHICLE"
               and len(raw[lane_id]["centerline"]) >= 2}
    ids = {lane_id: index for index, lane_id in enumerate(centers)}
    graph = nx.DiGraph()
    graph.add_nodes_from(ids.values())
    for lane, index in ids.items():
        for successor in raw[lane]["successors"]:
            if successor in ids and np.linalg.norm(centers[lane][-1] - centers[successor][0]) <= 3.0:
                graph.add_edge(index, ids[successor])
    indexed = {ids[lane]: center for lane, center in centers.items()}
    initial = [ids[lane] for lane in pair["ego_lanes"]] if "ego_lanes" in pair else [
        ids[pair["lane_a"]], ids[pair["shared_lane"]]]
    route_ids = navigation_route(graph, indexed, initial)
    route = resample_polyline_every(np.concatenate([indexed[lane] for lane in route_ids]), every=1)
    start = int(np.argmin(np.linalg.norm(route - states[-1, :2], axis=1)))
    route = route[start:]
    if len(route) < 3:
        return None
    data = {"agents": agents, "agent_types": kinds, "num_agents": len(agents),
            "lanes": np.asarray([resample_polyline(center, 50) for center in centers.values()]),
            "num_lanes": len(centers), "route": route, "lane_graph": graph, "route_lane_indices": route_ids}
    return data, int(present.index.get_loc(actor))


def prepare(cache, source, cohort):
    report = json.loads(source.read_text(encoding="utf-8"))
    maps = cohort / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    scenes, skipped = [], []
    for row in report["rows"]:
        if row["results"].get(str(STEPS)) is None:
            continue
        scene, pair = row["scene"], row["pair"]
        built = environment(*load_scene(cache, scene), pair)
        if built is None:
            skipped.append(scene)
            continue
        data, actor = built
        name = f"{scene}.pkl"
        path = maps / name
        payload = pickle.dumps(data)
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Prepared simulation input changed for {scene}")
        if not path.exists():
            path.write_bytes(payload)
        scenes.append({"scene": name, "source": scene, "candidate_vehicles": [{"actor_index": actor}]})
    manifest = {"source": source.name, "scenes": scenes, "route_too_short": skipped}
    manifest_path = cohort / "cohort_testing.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Prepared simulation manifest changed")
    write_json(manifest_path, manifest)
    print(f"Prepared {len(scenes)} scenes and excluded {len(skipped)} short navigation routes", flush=True)


def evaluate(cache, source, cohort, output, seed=0):
    report = json.loads(source.read_text(encoding="utf-8"))
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    cases = {case["source"]: case for case in manifest["scenes"]}
    rows = []
    for row in report["rows"]:
        real = row["results"].get(str(STEPS))
        if real is None:
            continue
        scene = row["scene"]
        result = {"scene": scene, "city": row["city"], "real_errors_m": real["errors_m"]}
        rows.append(result)
        if scene not in cases:
            result["excluded"] = "short_navigation_route"
            continue
        case = cases[scene]
        trajectory = cohort / "trajectories" / f"{scene}_{seed}_original.npz"
        if not trajectory.is_file():
            raise FileNotFoundError(trajectory)
        tracks, lanes = load_scene(cache, scene)
        pair, roads = choose_pair(tracks, lanes)
        actor_index = case["candidate_vehicles"][0]["actor_index"]
        with np.load(trajectory) as record:
            ego, actor = record["ego"], record["actors"][:, actor_index]
            actors = (ego, actor)
            for track_id, states in zip(pair[-2:], actors):
                observed = tracks.loc[tracks["track_id"].eq(track_id) & tracks["timestep"].eq(ORIGIN), STATE_COLUMNS]
                np.testing.assert_allclose(states[0, :5], observed.to_numpy()[0], atol=1e-4, rtol=0)
            if len(ego) <= STEPS or not record["visible"][:STEPS + 1, actor_index].all():
                result["excluded"] = "simulation_ended_or_invisible"
                continue
        frames = []
        for track_id, states in zip(pair[-2:], actors):
            frame = pd.DataFrame(states[:STEPS + 1, :5], columns=STATE_COLUMNS)
            frame["track_id"] = track_id
            frame["timestep"] = ORIGIN + np.arange(len(frame))
            frames.append(frame)
        simulation, reason = paired_errors(pd.concat(frames, ignore_index=True), pair, roads, STEPS)
        if reason:
            raise ValueError(f"Same initial state should qualify in both domains: {scene}, {reason}")
        np.testing.assert_allclose(simulation["geometry_disagreement_m"], real["geometry_disagreement_m"],
                                   atol=1e-4, rtol=0)
        result["sim_errors_m"] = simulation["errors_m"]
    write_json(output, {"eligible": len(rows), "observed": sum("sim_errors_m" in row for row in rows),
                        "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.cache, args.source, args.cohort, args.evaluate, args.seed)
    else:
        prepare(args.cache, args.source, args.cohort)
