"""Measure proposal and contact-criterion effects on the complete paired replay grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from crossing_paired_evidence import two_sided_sign_flip
from crossing_round_report import eligible
from motion_compare import trajectory_directory
from reference_motion_audit import shard_ci


ARMS = ("risk_distance_corridor_lookahead", "crossing_swept_qualified_window_opportunity_guard",
        "risk_distance_corridor_heading_proposals", "crossing_swept_qualified_window_heading_proposals")
CONTRASTS = {
    "heading_proposals_with_planar": [-1, 0, 1, 0],
    "heading_proposals_with_contact": [0, -1, 0, 1],
    "contact_with_original_proposals": [-1, 1, 0, 0],
    "contact_with_heading_proposals": [0, 0, -1, 1],
    "interaction": [1, -1, -1, 1],
}


def audit(cohort, round_dir):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    if len(plan["seeds"]) != 1 or set(ARMS) - set(plan["arms"]):
        raise ValueError("The four factorial arms must be from one frozen seed")
    seed, = plan["seeds"]
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    recordings = [case["source"] for case in cases]
    rows = json.loads((round_dir / "collision_rows.json").read_bytes())
    table = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    expected = {(case["scene"], seed, arm) for case in cases for arm in plan["arms"]}
    if len(table) != len(rows) or set(table) != expected or len(set(recordings)) != len(cases):
        raise ValueError("The replay grid must contain one complete pair per frozen recording")
    trajectory = trajectory_directory(cohort, plan)
    metrics = {"qualified_contact": lambda row: eligible(row, 8, .5),
               "specified_pair_contact": lambda row: row["target_collision"],
               "third_party_contact": lambda row: row["unrelated_collision"],
               "full_route_departure": lambda row: row["target_left_corridor"]}
    arms_by_recording = [[table[case["scene"], seed, arm] for arm in ARMS] for case in cases]
    evidence = {}
    for name, metric in metrics.items():
        events = np.asarray([[int(metric(row)) for row in pair] for pair in arms_by_recording])
        effects = events @ np.asarray(list(CONTRASTS.values())).T
        bounds = shard_ci(100.0 * effects, recordings, statistic=np.mean)
        evidence[name] = {"counts_by_arm": dict(zip(ARMS, events.sum(axis=0).tolist(), strict=True)),
                          "paired_effects": {
                              label: {"delta_pp": float(100 * delta.mean()), "ci95_pp": interval,
                                      "positive": int((delta > 0).sum()), "negative": int((delta < 0).sum()),
                                      "recording_sign_flip_p_two_sided": two_sided_sign_flip(delta.tolist())}
                              for label, delta, interval in zip(CONTRASTS, effects.T, bounds, strict=True)}}
    utilization = {}
    for arm in ARMS[2:]:
        swapped, selected = [], []
        for case in cases:
            scene = Path(case["scene"]).stem
            with np.load(trajectory / f"{scene}_{seed}_{arm}.npz") as replay:
                diagnostics = json.loads(replay["outcomes"].item())["guidance"]
            if diagnostics["max_k"] != 32:
                raise ValueError(f"The same-budget proposal arm did not preserve 32 candidates: {scene}")
            swapped.append(diagnostics["heading_proposal_swaps"])
            selected.append(diagnostics["heading_proposal_selected_steps"])
        utilization[arm] = {"inserted_tokens": sum(swapped), "steps_executing_inserted_token": sum(selected),
                            "recordings_executing_inserted_token": sum(value > 0 for value in selected)}
    return {"recordings": len(cases), "seed": seed, "outcomes": evidence, "proposal_utilization": utilization,
            "scope": "Paired historical development outcomes. Full-route departures are exposure-dependent. "
                     "The paired interaction is the difference of the two effects."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "heading_proposal_factorial.json", report)
    print(json.dumps(report["outcomes"]["qualified_contact"]))
