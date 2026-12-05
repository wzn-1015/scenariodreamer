"""Build AV2 crossing snapshots from independently verified recorded route pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from av2_forecast_audit import ORIGIN, assign_lanes
from av2_matched_sim import environment, load_scene
from collision_evaluation import BOX, write_json
from geometry import GATE_OFFSET, make_merge
from prepare_crossing_rollouts import add_crossing_paths
from utils.collision_helpers import batched_collision_checker


def snapshot(scene, tracks, lanes, crossing, min_downstream, *, dataset="expansion"):
    centers = {lane["id"]: np.asarray([[p["x"], p["y"]] for p in lane["centerline"]])
               for lane in lanes.values() if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    ids = {lane: index for index, lane in enumerate(sorted(centers))}
    pair = crossing["tracks"]
    initial = tracks.loc[tracks["timestep"].eq(ORIGIN) & tracks["track_id"].isin(pair)].set_index("track_id")
    matched = assign_lanes(initial, centers)
    if set(matched) != set(pair):
        return None, "missing_initial_lane"
    prefixes = [list(dict.fromkeys((matched[track][0], lane))) for track, lane in zip(pair, crossing["lanes"])]
    successors = {lane["id"]: lane["successors"] for lane in lanes.values()}
    for prefix in prefixes:
        if len(prefix) == 2:
            initial_lane, cross_lane = prefix
            if cross_lane not in successors[initial_lane] or np.linalg.norm(
                    centers[initial_lane][-1] - centers[cross_lane][0]) > 1:
                return None, "disconnected_approach"
    result = environment(tracks, lanes, {"track_a": pair[0], "track_b": pair[1], "ego_lanes": prefixes[0]})
    if result is None:
        return None, "missing_navigation_route"
    data, target = result
    if not add_crossing_paths(data, centers, prefixes[1], crossing["lanes"], crossing["arc_fractions"], min_downstream):
        return None, "short_downstream_route"
    state = data["agents"][:, 0]
    for i in (len(state) - 1, target):
        others = np.arange(len(state)) != i
        if batched_collision_checker(state[i, BOX][None, None], state[others][:, None, BOX]).any():
            return None, "initial_contact_with_default_dimensions"
    city = str(initial["city"].iloc[0])
    case = {"scene": f"{scene}.pkl", "source": scene, "site": city, "city": city, "dataset": dataset,
            "observed_track_ids": pair, "source_ego_index": len(state) - 1, "nearest_moving_vehicle": target,
            "crossing_xy": crossing["crossing_xy"],
            "candidate_vehicles": [{"actor_index": target, "merge_node": ids[crossing["lanes"][0]]}]}
    geometry = make_merge(data, case)
    for path in (geometry.ego_path, geometry.actor_path):
        np.testing.assert_allclose(path.position(-GATE_OFFSET), crossing["crossing_xy"], atol=1e-5, rtol=0)
    return (data, case), None


def prepare(cache, catalogs, out, min_downstream, *, dataset="expansion"):
    candidates = defaultdict(list)
    for catalog in catalogs:
        rows = json.loads(catalog.read_text(encoding="utf-8"))["rows"]
        for row in rows:
            candidates[row["scene"]].append(row)
    maps = out / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    scenes, exclusions = [], []
    for scene, rows in sorted(candidates.items()):
        tracks, lanes = load_scene(cache, scene)
        ordered = sorted(rows, key=lambda row: (abs(np.diff(row["observed"]["first_near_center_s"])[0]),
                                                row["crossing"]["tracks"]))
        for row in ordered:
            origin = row.get("origin", ORIGIN)
            aligned = tracks if origin == ORIGIN else tracks.assign(timestep=tracks["timestep"] + ORIGIN - origin)
            built, reason = snapshot(scene, aligned, lanes, row["crossing"], min_downstream, dataset=dataset)
            if built is None:
                exclusions.append({"scene": scene, "tracks": row["crossing"]["tracks"], "reason": reason})
                continue
            data, case = built
            case["origin"] = origin
            payload = pickle.dumps(data)
            path = maps / case["scene"]
            if path.exists() and path.read_bytes() != payload:
                raise ValueError(f"Prepared AV2 snapshot changed: {path}")
            if not path.exists():
                path.write_bytes(payload)
            scenes.append(case)
            break
    manifest = {"fixture": "AV2 transverse crossing", "catalogs": [p.name for p in catalogs], "scenes": scenes,
                "excluded_pairs": exclusions, "minimum_downstream_m": min_downstream, "measured_vehicle_dimensions": False}
    filename = out / "cohort_testing.json"
    if filename.exists() and json.loads(filename.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Prepared AV2 crossing manifest changed: {filename}")
    write_json(filename, manifest)
    print(f"Prepared {len(scenes)} AV2 crossing scenes from {len(candidates)} recordings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--catalogs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-downstream", type=float, default=8)
    parser.add_argument("--dataset", default="expansion", help="Cache suffix used later to recover observed tracks")
    args = parser.parse_args()
    prepare(args.cache, args.catalogs, args.output, args.min_downstream, dataset=args.dataset)
