"""Compare each transfer arm with the observed motion of the same AV2 actor."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, METRICS, ORIGIN, STATE_COLUMNS, motion
from collision_evaluation import HERE, write_json
from motion_compare import observed_prefix, trajectory_directory
from reference_motion_audit import shard_ci


COHORT = HERE / "av2_motion_transfer_all_pairs"
ROUND = COHORT / "rounds/seed6"
WINDOWS = (15, 24)


def observed_target(case, scene, interaction_source):
    track = case["observed_track_ids"][1]
    if interaction_source is not None:
        raw = pd.read_csv(interaction_source / "recorded_trackfiles" / case["site"] / case["recording"])
        target = raw[raw["track_id"].astype(str).eq(str(track))].set_index("timestamp_ms")
        tick = case.get("target_timestamp_ms", case["timestamp_ms"])
        columns = ["x", "y", "vx", "vy", "psi_rad"]
        return target.loc[tick + 100 * np.arange(max(WINDOWS) + 1), columns].to_numpy(dtype=float)
    raw = pd.read_parquet(CACHE.with_name(f"forecast_{case['dataset']}") / scene / f"scenario_{scene}.parquet")
    target = raw.loc[raw["track_id"].eq(track)].set_index("timestep")
    origin = case.get("origin", ORIGIN)
    return target.loc[np.arange(origin, origin + max(WINDOWS) + 1), STATE_COLUMNS].to_numpy(dtype=float)


def analyze(cohort, round_dir, interaction_source=None):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    cases = manifest["scenes"]
    methods = plan["arms"]
    trajectories = trajectory_directory(cohort, plan)
    crossing = manifest.get("fixture") in {"INTERACTION transverse crossing", "AV2 transverse crossing"} or methods[-1].startswith("crossing_")
    rows = []
    pairwise = defaultdict(list)
    for case in cases:
        scene = Path(case["scene"]).stem
        actor = case["candidate_vehicles"][0]["actor_index"]
        real = observed_target(case, scene, interaction_source)
        for seed in plan["seeds"]:
            history = {}
            for arm in methods:
                with np.load(trajectories / f"{scene}_{seed}_{arm}.npz") as record:
                    np.testing.assert_allclose(record["actors"][0, actor, :5], real[0], atol=1e-4, rtol=0)
                    history[arm] = observed_prefix(record, actor)
            windows = {}
            for steps in WINDOWS:
                measurements = {arm: motion(states[:steps + 1]).tolist() if len(states) >= steps + 1 else None
                                for arm, states in history.items()}
                windows[str(steps)] = {"real": motion(real[:steps + 1]).tolist(), **measurements}
            if crossing:
                for ref in methods[:-1]:
                    count = min(len(history[ref]), len(history[methods[-1]]), len(real))
                    if count < 11:
                        continue
                    observed = motion(real[:count])
                    effect = (np.abs(motion(history[methods[-1]][:count]) - observed)
                              - np.abs(motion(history[ref][:count]) - observed))
                    pairwise[ref].append((case["source"], count, effect))
            rows.append({"scene": scene, "source": case["source"], "seed": seed,
                         "city": case.get("city", case.get("site")), "windows": windows})

    results = {}
    for steps in WINDOWS:
        key = str(steps)
        valid = [row for row in rows if all(row["windows"][key][arm] is not None for arm in methods)]
        groups = defaultdict(list)
        for row in valid:
            groups[row["scene"]].append([row["windows"][key][arm] for arm in ["real", *methods]])
        complete = {scene: np.mean(group, axis=0) for scene, group in groups.items() if len(group) == len(plan["seeds"])}
        if not complete:
            results[key] = {"scenes": 0, "common_scene_seed_pairs": len(valid)}
            continue
        source_by_scene = {row["scene"]: row["source"] for row in valid}
        blocks = defaultdict(list)
        for scene, array in complete.items():
            blocks[source_by_scene[scene]].append(array)
        values = np.array([np.mean(block, axis=0) for block in blocks.values()])
        indices = np.random.default_rng(47).integers(0, len(values), (10_000, len(values)))
        mismatch = np.abs(values[:, 1:] - values[:, :1])
        medians = dict(zip(["real", *methods], (dict(zip(METRICS, row.tolist()))
                                               for row in np.median(values, axis=0))))
        comparisons = {}
        refs = methods[:-1] if crossing else ("risk_distance", "risk_route")
        for ref in refs:
            if ref not in methods or ref == methods[-1]:
                continue
            delta = mismatch[:, -1] - mismatch[:, methods.index(ref)]
            ci = np.quantile(np.median(delta[indices], axis=1), [.025, .975], axis=0).T
            comparisons[ref] = {name: {"paired_median_delta": float(value), "ci95": bounds.tolist()}
                                for name, value, bounds in zip(METRICS, np.median(delta, axis=0), ci)}
        results[key] = {
            "scenes": len(complete), "source_groups": len(values), "common_scene_seed_pairs": len(valid), "medians": medians,
            "available_by_arm": {arm: sum(row["windows"][key][arm] is not None for row in rows) for arm in methods},
            "candidate_arm": methods[-1], "real_absolute_error_comparisons": comparisons,
        }
        if methods[-1] == "risk_route_motion_envelope" and "risk_route" in comparisons:
            results[key]["envelope_minus_route_real_absolute_error"] = comparisons["risk_route"]
    report = {"rows": rows, "results": results}
    if crossing:
        report["pairwise_matched_prefix"] = {}
        for ref in methods[:-1]:
            paired = pairwise[ref]
            if not paired:
                report["pairwise_matched_prefix"][ref] = {"pairs": 0}
                continue
            values = np.stack([effect for _, _, effect in paired])
            bounds = shard_ci(values, [source for source, _, _ in paired], statistic=np.median)
            report["pairwise_matched_prefix"][ref] = {
                "pairs": len(paired), "median_duration_s": float(np.median([frames - 1 for _, frames, _ in paired]) / 10),
                "absolute_error_comparisons": {
                    key: {"paired_median_delta": float(delta), "ci95": ci}
                    for key, delta, ci in zip(METRICS, np.median(values, axis=0), bounds)
                },
            }
    write_json(round_dir / "matched_real_motion.json", report)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--round", type=Path, default=ROUND)
    parser.add_argument("--interaction-source", type=Path)
    args = parser.parse_args()
    analyze(args.cohort, args.round, args.interaction_source)
