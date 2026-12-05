"""Audit two-seed collision and motion comparisons against the official reference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import HERE, measure, write_json
from geometry import make_merge
from motion_compare import motion_features, observed_prefix


COHORT = HERE / "waymo_collision_holdout"
OUTPUT = COHORT / "rounds/reference_motion_audit"
ARMS = ("original", "risk_distance", "risk_route")
SEEDS = (3, 4)
HORIZONS = (10, 15, 24, 30)
STATS = ("target_collision", "qualified_merge_collision", "unrelated_collision", "target_left_corridor")
MOTION = ("abs_accel_p95_m_s2", "abs_jerk_p95_m_s3", "abs_yaw_rate_p95_rad_s", "off_corridor_fraction")


def shard_ci(delta, sources, *, statistic):
    shards = defaultdict(list)
    for value, source in zip(delta, sources, strict=True):
        shards[source].append(value)
    groups = [np.stack(group) for group in shards.values()]
    if len(groups) < 2:
        return [None] * delta.shape[-1]
    rng = np.random.default_rng(47)
    draws = rng.integers(0, len(groups), (10_000, len(groups)))
    estimates = [statistic(np.concatenate([groups[i] for i in draw]), axis=0) for draw in draws]
    return np.quantile(estimates, [.025, .975], axis=0).T.tolist()


def collect(cohort, arms, seeds):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    rows = []
    for case in manifest["scenes"]:
        if not case["candidate_vehicles"]:
            continue
        scene = case["scene"]
        with (cohort / "maps" / scene).open("rb") as handle:
            event = make_merge(pickle.load(handle), case)
        for seed in seeds:
            outcomes, prefixes = [], []
            for arm in arms:
                path = cohort / "trajectories" / f"{Path(scene).stem}_{seed}_{arm}.npz"
                with np.load(path, allow_pickle=False) as record:
                    outcomes.append(measure(event, record))
                    prefixes.append(observed_prefix(record, event.actor))
            source_group = case["source"] if "recording" in case else case["source"].split("_")[0]
            rows.append({
                "scene": scene, "seed": seed, "shard": source_group,
                "outcomes": dict(zip(arms, outcomes)),
                "available_frames": dict(zip(arms, map(len, prefixes))),
                "windows": {
                    str(steps): [motion_features(prefix[:steps + 1], event.actor_path)
                                 if len(prefix) >= steps + 1 else None for prefix in prefixes]
                    for steps in HORIZONS
                },
            })
    return rows


def binary(rows, arms):
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row)
    outcomes = {arm: {metric: sum(row["outcomes"][arm][metric] for row in rows) for metric in STATS}
                for arm in arms}
    comparisons = {}
    for ref in arms[:-1]:
        delta = np.array([
            np.mean([[int(r["outcomes"][arms[-1]][key]) - int(r["outcomes"][ref][key])
                      for key in STATS] for r in cases], axis=0)
            for cases in by_scene.values()
        ])
        ci = shard_ci(delta * 100, [cases[0]["shard"] for cases in by_scene.values()], statistic=np.mean)
        comparisons[ref] = {key: {"delta_pp": float(value * 100), "ci95_pp": interval}
                            for key, value, interval in zip(STATS, delta.mean(axis=0), ci)}
    return {"pairs_per_arm": len(rows), "counts": outcomes, "comparisons": comparisons}


def fixed_motion(rows, steps, arms, seeds):
    by_scene = defaultdict(list)
    valid = []
    for row in rows:
        windows = row["windows"][str(steps)]
        if all(window is not None for window in windows):
            valid.append(row)
            by_scene[row["scene"]].append(row)
    # A scene enters the main motion comparison if both seeds are present for all arms.
    paired = [scene for scene in by_scene.values() if len(scene) == len(seeds)]
    if not paired:
        return {"common_pairs": len(valid), "complete_scenes": 0}
    values = np.array([np.mean([r["windows"][str(steps)] for r in cases], axis=0) for cases in paired])
    medians = {arm: dict(zip(MOTION, vector.tolist())) for arm, vector in zip(arms, np.median(values, axis=0))}
    comparisons = {}
    for i, arm in enumerate(arms[:-1]):
        delta = values[:, -1] - values[:, i]
        ci = shard_ci(delta, [cases[0]["shard"] for cases in paired], statistic=np.median)
        comparisons[arm] = {key: {"median_paired_delta": float(value), "ci95": interval}
                            for key, value, interval in zip(MOTION, np.median(delta, axis=0), ci)}
    return {"common_pairs": len(valid), "complete_scenes": len(paired), "medians": medians,
            "comparisons": comparisons,
            "available_per_arm": {arm: sum(r["available_frames"][arm] >= steps + 1 for r in rows)
                                  for arm in arms}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--round", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plan_path = args.round / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig")) if plan_path.is_file() else {
        "arms": ARMS, "seeds": SEEDS,
    }
    arms, seeds = plan["arms"], plan["seeds"]
    rows = collect(args.cohort, arms, seeds)
    combined = binary(rows, arms)
    per_seed = {str(seed): binary([row for row in rows if row["seed"] == seed], arms) for seed in seeds}
    windows = {str(steps): fixed_motion(rows, steps, arms, seeds) for steps in HORIZONS}
    filename = "waymo_two_seed_audit.json" if args.round == OUTPUT else "fixed_windows_audit.json"
    write_json(args.round / filename, {
        "seeds": seeds, "rows": rows, "combined": combined, "per_seed": per_seed, "fixed_windows": windows,
    })
    print(json.dumps({"combined": combined, "fixed_windows": windows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
