"""Measure closed-loop crossing eligibility in the official single-tile cache."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import pickle
import random

from collision_evaluation import write_json
from prepare_generated_crossings import crossing_candidate
from utils.lane_graph_helpers import resample_polyline_every
from utils.sim_env_helpers import check_scene_validity, clean_up_scene, postprocess_sim_env, sample_route


def scan(source, output, first_id, count, seed):
    paths = [source / f"0_{i}.pkl" for i in range(first_id, first_id + count)]
    manifest = {"file_names": [p.name for p in paths], "route_seed": seed, "route_points": [50, 100]}
    output.mkdir(parents=True, exist_ok=True)
    registration = output / "registration.json"
    if registration.exists() and json.loads(registration.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing registration does not match the requested screen")
    if not registration.exists():
        write_json(registration, manifest)

    counts = {points: Counter() for points in manifest["route_points"]}
    eligible = {points: [] for points in counts}
    hashes = {}
    for index, path in enumerate(paths, start=first_id):
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        data = pickle.loads(raw)
        valid = check_scene_validity(data, "waymo")
        if valid:
            # A frozen seed for each sample makes route choice independent of prior exclusions.
            random.seed(f"{seed}:{index}")
            route, found = sample_route(data, "waymo")
            valid = found
        if not valid:
            for tally in counts.values():
                tally["invalid_map_or_no_route"] += 1
            continue
        route_points = len(resample_polyline_every(route, every=1))
        cleaned = clean_up_scene(data, "waymo", mode="initial_scene")
        cleaned["route"] = route
        for points, tally in counts.items():
            if route_points < points:
                tally["short_route"] += 1
                continue
            # The official converter replaces the actor arrays in its input dictionary.
            env = postprocess_sim_env(cleaned.copy(), points, "waymo")
            if not env["route_lane_indices"]:
                tally["no_postprocessed_route"] += 1
                continue
            candidate, reason = crossing_candidate(env, require_clipped_route_support=True)
            if candidate is None:
                tally[reason] += 1
                continue
            tally["eligible"] += 1
            eligible[points].append({"file": path.name, "xy": candidate["xy"],
                                     "initial_cv_times_s": candidate["initial_cv_times_s"]})
    assert all(sum(tally.values()) == count for tally in counts.values())
    summary = {"scanned": count, "counts": counts, "eligible": eligible, "source_sha256": hashes}
    write_json(output / "capacity.json", summary)
    print(json.dumps({"scanned": count, "counts": counts}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-id", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.first_id < 0 or args.count < 1:
        parser.error("first ID and count must define a nonempty sample range")
    scan(args.source, args.output, args.first_id, args.count, args.seed)
