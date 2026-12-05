"""Stratify paired recorded-motion errors by actual opportunity overrides."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from motion_compare import trajectory_directory


def audit(cohort, round_dir):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    motion = json.loads((round_dir / "common_prefix_motion_factors_position.json").read_bytes())
    reference, candidate = motion["arms"]
    if candidate != plan["arms"][-1] or reference not in plan["arms"]:
        raise ValueError("Motion audit does not compare the registered candidate and reference")
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    stems = [Path(row["scene"]).stem for row in cases if row["candidate_vehicles"]]
    store = trajectory_directory(cohort, plan)
    interventions = {}
    for scene in stems:
        for seed in plan["seeds"]:
            with np.load(store / f"{scene}_{seed}_{candidate}.npz") as replay:
                guidance = json.loads(replay["outcomes"].item())["guidance"]
            interventions[scene, seed] = guidance["overlap_override_steps"] > 0
    groups = {}
    for label, active in (("at_least_one_opportunity_override", True), ("no_opportunity_override", False)):
        subset = [row for row in motion["rows"] if interventions[row["scene"], row["seed"]] == active]
        stats = {"rollouts": sum(value == active for value in interventions.values()),
                 "paired_windows": len(subset),
                 "near_crossing_windows": sum(row["recorded_target_near_crossing"] for row in subset)}
        if subset:
            deltas = np.stack([np.asarray(row["errors"][candidate]) - np.asarray(row["errors"][reference])
                               for row in subset])
            metrics = motion["metrics"]
            stats["median_differences"] = dict(zip(metrics, np.median(deltas, axis=0).tolist(), strict=True))
            stats["p75_differences"] = dict(zip(metrics, np.quantile(deltas, .75, axis=0).tolist(), strict=True))
            stats["worse_count"] = dict(zip(metrics, (deltas > 1e-9).sum(axis=0).tolist(), strict=True))
        groups[label] = stats
    return {"scope": "Grouping uses complete candidate replay logs; common pre-contact windows may end before an intervention. This is descriptive and not a causal comparison.",
            "reference": reference, "candidate": candidate, "groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "motion_by_intervention.json", report)
    print(json.dumps(report))
