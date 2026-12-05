"""Prepare longer, non-overlapping Waymo initial states without rollout labels."""

import argparse
import json
from pathlib import Path
import pickle
import random

import numpy as np

from prepare_waymo import candidate
from rollout import HERE, ROOT


OUT = HERE / "waymo_prospective"
MIN_DOWNSTREAM = 40.0
SCAN_SEED = 409


def atomic_write(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def eligible_anchors(sample):
    speed = sample["agent_states"][:, 2]
    vehicles = sample["agent_types"].argmax(axis=1) == 0
    return np.flatnonzero(vehicles & (speed >= 3.0) & (speed <= 20.0))[:8]


def find_pair(sample):
    anchors = eligible_anchors(sample)
    if len(anchors) < 2 or np.sum(sample["road_connection_types"][:, 1]) < 2:
        return None
    order = np.arange(len(sample["agent_states"]))
    for anchor in anchors:
        perm = np.r_[anchor, order[order != anchor]]
        anchored = {**sample, "agent_states": sample["agent_states"][perm], "agent_types": sample["agent_types"][perm]}
        found = candidate(anchored, min_downstream=MIN_DOWNSTREAM, simple_routes=True)
        if found:
            env, case = found
            case["source_ego_index"] = int(anchor)
            case["source_target_index"] = int(perm[case["candidate_vehicles"][0]["actor_index"] + 1])
            return env, case
    return None


def main(args):
    archive = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    used_shards = set()
    for cohort in [HERE / "waymo_test/cohort_testing.json", *args.exclude_cohort]:
        pilot = json.loads(cohort.read_text(encoding="utf-8"))
        used_shards.update(case["source"].split("_")[0] for case in pilot["scenes"])
    files = sorted(path for path in archive.glob(f"{args.source_split}.tfrecord-*.pkl")
                   if path.stem.rsplit("_", 2)[-2] == "0" and path.stem.split("_")[0] not in used_shards)
    random.Random(SCAN_SEED).shuffle(files)
    maps = args.output / "maps"
    labels = args.output / "cohort_testing.json"
    if labels.exists():
        raise FileExistsError(f"A prospective cohort already exists in {args.output}")
    if not files:
        raise FileNotFoundError("No eligible Waymo source files after excluding existing cohorts")
    maps.mkdir(parents=True, exist_ok=True)
    document = {"input": f"WOMD initial {args.source_split} snapshots, excluding all pilot shards",
                "excluded_shards": sorted(used_shards),
                "scan_seed": SCAN_SEED, "min_downstream_m": MIN_DOWNSTREAM, "scenes": [], "completed": False}
    sources = set()
    for scanned, path in enumerate(files[:args.max_scan], 1):
        source = path.stem.rsplit("_", 2)[0]
        if source not in sources:
            sample = pickle.loads(path.read_bytes())
            found = find_pair(sample) if sample["lg_type"] == 0 else None
            if found:
                env, case = found
                sources.add(source)
                case.update(scene=path.name, source=source)
                atomic_write(maps / path.name, pickle.dumps(env))
                document["scenes"].append(case)
                print(f"{len(sources)}/{args.count} eligible after {scanned} inspected: {path.name}", flush=True)
        if scanned % 500 == 0:
            print(f"{scanned} inspected, {len(sources)} eligible", flush=True)
        if len(sources) >= args.count:
            break
    document.update(scanned=scanned, completed=True, requested_count=args.count)
    atomic_write(labels, json.dumps(document, indent=2).encode())
    print(f"Finished {scanned} inspected, {len(sources)} eligible", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--max-scan", type=int, default=12000)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--exclude-cohort", type=Path, action="append", default=[])
    parser.add_argument("--source-split", choices=("testing", "validation"), default="testing")
    args = parser.parse_args()
    if args.count < 1 or args.max_scan < 1:
        parser.error("--count and --max-scan must be positive")
    main(args)
