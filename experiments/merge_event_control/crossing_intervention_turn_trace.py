"""Measure when yaw realism changes after the first differing target action."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import DT, write_json
from crossing_filter_effect_audit import first_change
from crossing_recorded_route_audit import contiguous, observed_pair
from crossing_round_report import eligible
from motion_compare import observed_prefix, trajectory_directory


PHASES = {"first_changed_transition": (0, 1), "following_half_second": (1, 6),
          "next_half_second": (6, 11)}


def rates(track):
    wrapped = (np.diff(track[:, 4]) + np.pi) % (2 * np.pi) - np.pi
    return np.abs(wrapped) / DT


def audit(cohort, round_dir, reference):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    candidate = plan["arms"][-1]
    if reference not in plan["arms"][:-1]:
        raise ValueError("The reference is absent from the frozen plan")
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    scores = {(row["scene"], row["seed"], row["arm"]): eligible(row, 8, .5)
              for row in json.loads((round_dir / "collision_rows.json").read_bytes())}
    store = trajectory_directory(cohort, plan)
    rows = []
    for case in cases:
        scene = case["scene"]
        actor = case["candidate_vehicles"][0]["actor_index"]
        observed = contiguous(observed_pair(case, None, frames=81)[1])
        for seed in plan["seeds"]:
            with (np.load(store / f"{Path(scene).stem}_{seed}_{reference}.npz") as baseline,
                  np.load(store / f"{Path(scene).stem}_{seed}_{candidate}.npz") as method):
                before, after = (observed_prefix(record, actor) for record in (baseline, method))
            first = first_change(before, after)
            if first is None:
                continue
            if first == 0:
                raise ValueError(f"The candidate and reference initial states differ for {scene}")
            n = min(len(observed), len(before), len(after))
            observed_rate = rates(observed[:n])
            delta = np.abs(rates(after[:n]) - observed_rate) - np.abs(rates(before[:n]) - observed_rate)
            errors = {}
            for phase, (start, stop) in PHASES.items():
                lower, upper = first - 1 + start, first - 1 + stop
                errors[phase] = float(delta[lower:upper].mean()) if upper <= len(delta) else None
            outcome_change = int(scores[scene, seed, candidate]) - int(scores[scene, seed, reference])
            rows.append({"scene": scene, "seed": seed, "first_change_s": first * DT,
                         "qualified_change": outcome_change, "yaw_rate_error_delta_rad_s": errors})
    summary = {}
    for group, subset in (("all_changed_before_contact", rows),
                          ("qualified_gains", [row for row in rows if row["qualified_change"] == 1]),
                          ("qualified_losses", [row for row in rows if row["qualified_change"] == -1])):
        summary[group] = {"pairs": len(subset), "phases": {}}
        for phase in PHASES:
            changes = [row["yaw_rate_error_delta_rad_s"][phase] for row in subset]
            values = np.asarray([change for change in changes if change is not None])
            summary[group]["phases"][phase] = {
                "matched": len(values), "worse": int((values > 1e-6).sum()),
                "better": int((values < -1e-6).sum()),
                "median_delta_rad_s": float(np.median(values)) if len(values) else None,
            }
    return {"reference": reference, "candidate": candidate, "summary": summary, "rows": rows,
            "scope": "First differing target transition strictly before contact or disappearance in both arms. "
                     "Later windows require complete, observed precontact trajectories; intervention timing "
                     "and outcome-defined groups are descriptive."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", default="risk_distance_corridor_lookahead")
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.reference)
    write_json(args.round / f"intervention_turn_trace_vs_{args.reference}.json", report)
    print(json.dumps(report["summary"]))
