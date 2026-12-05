"""Build independent route paths for frozen INTERACTION crossing snapshots."""

import argparse
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np
import pandas as pd

from av2_forecast_audit import ORIGIN
from av2_matched_sim import environment, navigation_route
from collision_evaluation import write_json
from geometry import GATE_OFFSET, make_merge
from prepare_interaction_tapers import load_lanes


def arc_length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def add_crossing_paths(data, centers, target_prefix, crossing_lanes, fractions, min_downstream):
    lane_ids = {key: index for index, key in enumerate(sorted(centers))}
    inverse = dict(enumerate(sorted(centers)))
    graph = nx.relabel_nodes(data["lane_graph"], inverse)
    routes = [list(map(inverse.__getitem__, data["route_lane_indices"])), navigation_route(graph, centers, target_prefix)]
    paths = []
    for route, cross, fraction in zip(routes, crossing_lanes, fractions):
        pre = route[:route.index(cross)]
        station = arc_length(np.concatenate([*(centers[key] for key in pre), centers[cross][:1]]))
        station += fraction * arc_length(centers[cross])
        points = np.concatenate([centers[key] for key in route])
        if arc_length(points) - station < min_downstream:
            return False
        paths.append({"points": points, "station": station, "lanes": [lane_ids[key] for key in route]})
    data["crossing_paths"] = paths
    return True


def snapshot(row, source, lanes, centers, min_downstream):
    raw = pd.read_csv(source / "recorded_trackfiles" / row["site"] / row["recording"])
    tick = row["initial_timestamp_ms"]
    current = raw.loc[raw["timestamp_ms"].eq(tick)].rename(
        columns={"x": "position_x", "y": "position_y", "vx": "velocity_x", "vy": "velocity_y", "psi_rad": "heading"}
    ).copy()
    current["timestep"], current["observed"], current["object_type"] = ORIGIN, True, "vehicle"
    current["track_id"] = current["track_id"].astype(str)
    tracks = list(map(str, row["tracks"]))
    prefixes = row.get("approach_lanes")
    if prefixes is None:
        prefixes = [list(dict.fromkeys((first, cross))) for first, cross in zip(row["initial_lanes"], row["lanes"])]
    built = environment(current, lanes, {"track_a": tracks[0], "track_b": tracks[1], "ego_lanes": prefixes[0]})
    if built is None:
        return None
    data, actor = built
    if not add_crossing_paths(data, centers, prefixes[1], row["lanes"], row["arc_fractions"], min_downstream):
        return None
    lane_ids = {key: index for index, key in enumerate(sorted(centers))}
    name = f'{row["site"]}_{Path(row["recording"]).stem[-3:]}'
    case = {"scene": name + ".pkl", "source": name, "site": row["site"], "recording": row["recording"],
            "timestamp_ms": tick, "observed_track_ids": tracks, "source_ego_index": len(data["agents"]) - 1,
            "nearest_moving_vehicle": actor, "arc_fractions": row["arc_fractions"], "crossing_xy": row["xy"],
            "candidate_vehicles": [{"actor_index": actor, "merge_node": lane_ids[row["lanes"][0]]}]}
    geometry = make_merge(data, case)
    for path in (geometry.ego_path, geometry.actor_path):
        np.testing.assert_allclose(path.position(-GATE_OFFSET), row["xy"], atol=1e-5, rtol=0)
    return data, case


def prepare(source, split_file, output, min_downstream=15):
    split = json.loads(split_file.read_text(encoding="utf-8"))
    site_maps = {}
    for name in ("development", "holdout"):
        destination = output / name
        maps = destination / "maps"
        maps.mkdir(parents=True, exist_ok=True)
        scenes, excluded = [], []
        for row in split[name]:
            site = row["site"]
            if site not in site_maps:
                site_maps[site] = load_lanes(source / "maps" / (site + ".osm"))[:2]
            result = snapshot(row, source, *site_maps[site], min_downstream)
            if result is None:
                excluded.append({"site": site, "recording": row["recording"], "reason": "short_downstream_route"})
                continue
            data, case = result
            path = maps / case["scene"]
            payload = pickle.dumps(data)
            if path.exists() and path.read_bytes() != payload:
                raise ValueError(f"Frozen crossing snapshot changed: {path}")
            if not path.exists():
                path.write_bytes(payload)
            scenes.append(case)
        manifest = {"fixture": "INTERACTION transverse crossing", "scenes": scenes, "excluded": excluded}
        if min_downstream != 15:
            manifest["minimum_downstream_m"] = min_downstream
        path = destination / "cohort_testing.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Frozen crossing cohort changed: {path}")
        write_json(path, manifest)
        print(name, len(scenes), len(excluded), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-downstream", type=float, default=15)
    args = parser.parse_args()
    prepare(args.source, args.split, args.output, args.min_downstream)
