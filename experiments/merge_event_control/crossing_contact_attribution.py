"""Attribute paired event differences to changed contact or eligibility."""

import argparse
from collections import Counter
import json
from pathlib import Path

from collision_evaluation import write_json
from crossing_round_report import eligible


def contact_state(row):
    if eligible(row, 8.0, 0.5):
        return "qualified_contact"
    if row["target_collision"]:
        return "unqualified_contact"
    return "no_target_contact"


def audit(round_dir, reference):
    plan = json.loads((round_dir / "plan.json").read_bytes())
    arms = plan["arms"]
    rows = json.loads((round_dir / "collision_rows.json").read_bytes())
    by_arm = {arm: {} for arm in arms}
    for row in rows:
        key = row["scene"], row["seed"]
        if key in by_arm[row["arm"]]:
            raise ValueError(f"Duplicate scene/seed/arm {key} {row['arm']}")
        by_arm[row["arm"]][key] = row
    keys = sorted(by_arm[reference])
    if not keys or any(set(run) != set(keys) for run in by_arm.values()):
        raise ValueError("Attribution requires the complete paired replay grid")
    comparisons = {}
    for candidate in arms:
        if candidate == reference:
            continue
        change_counts = Counter()
        changes = []
        for key in keys:
            before, after = by_arm[reference][key], by_arm[candidate][key]
            before_state, after_state = contact_state(before), contact_state(after)
            change_counts[f"{before_state} -> {after_state}"] += 1
            if before_state != after_state:
                changes.append({"scene": key[0], "seed": key[1], "before": before_state, "after": after_state,
                                "before_contact_s": before["first_collision_s"],
                                "after_contact_s": after["first_collision_s"]})
        comparisons[candidate] = {"transition_counts": dict(sorted(change_counts.items())), "changed": changes}
    return {"reference": reference, "pairs": len(keys), "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    result = audit(args.round, args.reference)
    write_json(args.round / f"contact_attribution_vs_{args.reference}.json", result)
    print(json.dumps({arm: row["transition_counts"] for arm, row in result["comparisons"].items()}), flush=True)
