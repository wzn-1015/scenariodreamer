"""Construct a map- and trajectory-matched AV2 evaluation cohort."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import pickle

import networkx as nx
import numpy as np

from av2_forecast_audit import assign_lanes
from av2_matched_sim import environment, load_scene
from av2_motion_fidelity import CACHE, ORIGIN, SOURCE, STATE_COLUMNS
from collision_evaluation import HERE, write_json
from geometry import GATE_OFFSET, Path as RoadPath, make_merge
from utils.collision_helpers import batched_collision_checker


OUTPUT = HERE / "av2_motion_transfer"


def pair_candidates(tracks, lanes):
    """Enumerate the same initial topology as the forecast audit."""
    centers = {lane["id"]: np.array([(p["x"], p["y"]) for p in lane["centerline"]])
               for lane in lanes.values() if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    successors = {lane["id"]: set(lane["successors"]) & centers.keys() for lane in lanes.values()}
    present = tracks[(tracks["timestep"] == ORIGIN) & tracks["observed"] & (tracks["object_type"] == "vehicle")]
    speed = np.linalg.norm(present[STATE_COLUMNS[2:4]], axis=1)
    matched = assign_lanes(present[(speed >= 3) & (speed <= 20)].set_index("track_id"), centers)
    choices = []
    for left, right in combinations(sorted(matched), 2):
        lane_a, dist_a = matched[left]
        lane_b, dist_b = matched[right]
        approach = max(dist_a, dist_b)
        if lane_a == lane_b or approach > 45:
            continue
        for shared in sorted((successors[lane_a] & successors[lane_b]) - {lane_a, lane_b}):
            try:
                RoadPath([centers[lane_a]], [centers[shared]])
                RoadPath([centers[lane_b]], [centers[shared]])
            except ValueError:
                continue
            choices.append((approach, lane_a, lane_b, shared, left, right))
    return sorted(choices)


def qualify(scene, city, tracks, lanes, pair, lane_ids, downstream_m=40):
    built = environment(tracks, lanes, pair)
    if built is None:
        return None, "route_missing"
    env, actor = built
    specification = {"actor_index": actor, "actor_lane": lane_ids[pair["lane_b"]],
                     "merge_node": lane_ids[pair["shared_lane"]]}
    state = env["agents"][:, 0]
    ego = state[-1]
    types = np.argmax(env["agent_types"], axis=1)
    moving = np.flatnonzero((types[:-1] == 1) & (np.linalg.norm(state[:-1, 2:4], axis=1) >= 3))
    case = {"scene": f"{scene}.pkl", "source": scene, "city": city,
            "source_ego_index": len(state) - 1, "candidate_vehicles": [specification],
            "nearest_moving_vehicle": int(moving[np.linalg.norm(state[moving, :2] - ego[:2], axis=1).argmin()]),
            "observed_track_ids": [pair["track_a"], pair["track_b"]]}
    try:
        merge = make_merge(env, case)
    except (ValueError, nx.NetworkXNoPath, nx.NodeNotFound):
        return None, "invalid_route_geometry"
    box = [0, 1, 4, 5, 6]
    if batched_collision_checker(ego[None, None, box], state[:-1, None, box]).any():
        return None, "initial_overlap"
    projections = [path.project(vehicle) for path, vehicle in ((merge.ego_path, ego),
                                                               (merge.actor_path, state[actor]))]
    along = np.asarray([p[0][0] for p in projections])
    offsets = [p[1][0] for p in projections]
    headings = [p[2][0] for p in projections]
    speeds = np.linalg.norm(state[[-1, actor], 2:4], axis=1)
    eta = -along / speeds
    if (max(offsets) > 1.8 or min(headings) < 0.75 or max(along) > -GATE_OFFSET - 2
            or min(eta) < 1.2 or max(eta) > 6 or abs(eta[0] - eta[1]) > 2.5):
        return None, "approach_coverage"
    if len(env["route"]) < 30 or merge.actor_path.s_end + GATE_OFFSET < downstream_m:
        return None, "downstream_coverage"
    for index, track in zip((-1, actor), case["observed_track_ids"]):
        history = tracks.loc[tracks["track_id"].eq(track)].set_index("timestep")
        window = history.reindex(np.arange(ORIGIN, ORIGIN + 25))[STATE_COLUMNS].to_numpy()
        if not np.isfinite(window).all():
            return None, "incomplete_real_window"
        np.testing.assert_allclose(state[index, :5], window[0], atol=1e-4, rtol=0)
    return (env, case), None


def prepare(args):
    maps = args.output / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    kept, exclusions = [], {}
    anchors = (ORIGIN - 10, ORIGIN - 5) if args.earlier_anchors else (ORIGIN,)
    already_used = set()
    for path in args.exclude_cohort:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        already_used.update(row["source"] for row in manifest["scenes"])
    for dataset in args.datasets:
        source = SOURCE if dataset == "confirmation" else SOURCE.parent
        cache = CACHE.with_name(f"forecast_{dataset}")
        catalog_path = args.expansion_catalog if dataset == "expansion" else source / f"av2_{dataset}.json"
        if catalog_path is None:
            raise ValueError("An expansion manifest requires --expansion-catalog")
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        scanned = 0
        for row in catalog["rows"]:
            if row["scene"] in already_used or (not row["pair"] and not args.earlier_anchors):
                continue
            if args.max_scan is not None and scanned >= args.max_scan:
                break
            scanned += 1
            scene = row["scene"]
            tracks, lanes = load_scene(cache, scene)
            center_ids = sorted(lane["id"] for lane in lanes.values()
                                if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2)
            lane_ids = {lane: idx for idx, lane in enumerate(center_ids)}
            why = set()
            matched = False
            for origin in anchors:
                aligned = tracks if origin == ORIGIN else tracks.assign(timestep=tracks["timestep"] + ORIGIN - origin)
                for spec in pair_candidates(aligned, lanes):
                    pair = dict(zip(("approach_m", "lane_a", "lane_b", "shared_lane", "track_a", "track_b"), spec))
                    result, reason = qualify(scene, row["city"], aligned, lanes, pair, lane_ids)
                    if result is None:
                        why.add(reason)
                        continue
                    env, case = result
                    case["dataset"] = dataset
                    if args.earlier_anchors:
                        case["origin"] = origin
                    filename = maps / case["scene"]
                    payload = pickle.dumps(env)
                    if filename.exists() and filename.read_bytes() != payload:
                        raise ValueError(f"Input changed for {scene}")
                    if not filename.exists():
                        filename.write_bytes(payload)
                    kept.append(case)
                    matched = True
                    break
                if matched:
                    break
            if not matched:
                exclusions[scene] = sorted(why)
            if args.earlier_anchors and scanned % 256 == 0:
                print(f"{dataset}: {scanned} scanned, {len(kept)} qualified", flush=True)

    manifest = {"input": "Argoverse 2 logs with observed 2.4 s futures",
                "datasets": list(args.datasets),
                "exclusions": exclusions, "scenes": kept}
    if args.earlier_anchors:
        manifest.update({"earlier_anchors": list(anchors), "excluded_prior_sources": sorted(already_used)})
    path = args.output / "cohort_testing.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen manifest changed")
    write_json(path, manifest)
    print(f"{len(kept)} retained, {len(exclusions)} excluded", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT.with_name("av2_motion_transfer_all_pairs"))
    parser.add_argument("--datasets", nargs="+", choices=("validation", "confirmation", "expansion"),
                        default=("validation", "confirmation"))
    parser.add_argument("--expansion-catalog", type=Path)
    parser.add_argument("--earlier-anchors", action="store_true")
    parser.add_argument("--max-scan", type=int)
    parser.add_argument("--exclude-cohort", type=Path, action="append", default=[])
    prepare(parser.parse_args())
