"""Check actual candidate budgets and quantify whether filtering changes trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from motion_compare import trajectory_directory


def audit(cohort, round_dir, reference, candidate):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    output = trajectory_directory(cohort, plan)
    if not {reference, candidate}.issubset(plan["arms"]):
        raise ValueError("Both methods must be in the frozen plan")
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    rows = []
    for case in cases:
        if not case.get("candidate_vehicles"):
            continue
        scene = Path(case["scene"]).stem
        for seed in plan["seeds"]:
            trajectories = []
            outcomes = []
            for arm in (reference, candidate):
                file = output / f"{scene}_{seed}_{arm}.npz"
                with np.load(file, allow_pickle=False) as record:
                    trajectories.append(tuple(record[key] for key in ("ego", "actors", "visible")))
                    outcomes.append(json.loads(record["outcomes"].item()))
            ref, cand = outcomes
            left, right = ref["guidance"], cand["guidance"]
            if left["max_k"] != right["max_k"]:
                raise ValueError(f"Candidate cap differs for {scene}, seed {seed}")
            triggers = right["corridor_filtered_steps"]
            identical = all(np.array_equal(x, y) for x, y in zip(*trajectories, strict=True))
            rows.append({"scene": scene, "seed": seed, "candidate_cap": left["max_k"],
                         "filtered_steps": triggers, "no_clear_steps": right["corridor_no_clear_steps"],
                         "replacement_steps": right.get("corridor_replacements"),
                         "replacement_rule_changed_choices": right.get("corridor_motion_changed_choices"),
                         "trajectories_identical": identical,
                         "guided_steps": {"reference": left["guided"], "candidate": right["guided"]},
                         "ms_per_step": {label: outcome["wall_s"] * 1000 / outcome["steps"]
                                         if outcome["steps"] else None
                                         for label, outcome in zip(("reference", "candidate"), outcomes, strict=True)}})
    if not rows:
        raise ValueError("No completed pairs")
    eligible = [row["ms_per_step"] for row in rows if None not in row["ms_per_step"].values()]
    gap = [p["candidate"] - p["reference"] for p in eligible]
    summary = {"pairs": len(rows), "candidate_caps": sorted({r["candidate_cap"] for r in rows}),
               "filter_triggered_pairs": sum(r["filtered_steps"] > 0 for r in rows),
               "pairs_without_filter_and_different_trajectory": sum(
                   r["filtered_steps"] == 0 and not r["trajectories_identical"] for r in rows),
               "identical_trajectory_pairs": sum(r["trajectories_identical"] for r in rows),
               "median_ms_per_step": {arm: float(np.median([pair[arm] for pair in eligible])) if eligible else None
                                      for arm in ("reference", "candidate")},
               "paired_median_delta_ms_per_step": float(np.median(gap)) if gap else None}
    if all(row["replacement_steps"] is not None for row in rows):
        summary["replacement_steps"] = sum(row["replacement_steps"] for row in rows)
        summary["replacement_rule_changed_choices"] = sum(row["replacement_rule_changed_choices"] for row in rows)
        summary["different_trajectory_pairs_without_replacement_rule_effect"] = sum(
            row["replacement_rule_changed_choices"] == 0 and not row["trajectories_identical"] for row in rows)
    return {"reference": reference, "candidate": candidate, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", default="risk_distance")
    parser.add_argument("--candidate", default="risk_distance_corridor_lookahead")
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.reference, args.candidate)
    write_json(args.round / "crossing_budget_audit.json", report)
    print(json.dumps(report["summary"]))
