"""Re-evaluate the same saved contacts across prechosen qualification thresholds."""

import argparse
import json
from pathlib import Path

from collision_evaluation import write_json
from crossing_paired_evidence import two_sided_sign_flip
from crossing_round_report import eligible


RADII = (6., 8., 10.)
DELAYS = (.3, .5, .8)


def audit(cohort, round_dir):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    cases = [case for case in cases if case.get("candidate_vehicles")]
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    arms, seeds = plan["arms"], plan["seeds"]
    if len(seeds) != 1 or len({case["source"] for case in cases}) != len(cases):
        raise ValueError("The qualification sensitivity requires single-seed, unique-source pairs")
    seed, = seeds
    rows = json.loads((round_dir / "collision_rows.json").read_bytes())
    table = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    expected = {(case["scene"], seed, arm) for case in cases for arm in arms}
    if not expected or len(rows) != len(table) or set(table) != expected:
        raise ValueError("The frozen collision grid must be complete")
    results = []
    candidate = arms[-1]
    for radius in RADII:
        for delay in DELAYS:
            events = {arm: [int(eligible(table[case["scene"], seed, arm], radius, delay)) for case in cases]
                      for arm in arms}
            effects = {}
            for arm in arms[:-1]:
                changes = [a - b for a, b in zip(events[candidate], events[arm], strict=True)]
                effects[arm] = {"added": changes.count(1), "lost": changes.count(-1),
                                "delta_pp": 100 * sum(changes) / len(cases),
                                "paired_two_sided_p": two_sided_sign_flip(changes)}
            results.append({"radius_m": radius, "minimum_time_s": delay, "frozen_primary": radius == 8 and delay == .5,
                            "counts": {arm: sum(flags) for arm, flags in events.items()}, "comparisons": effects})
    return {"recordings": len(cases), "candidate": candidate, "thresholds": results,
            "scope": "Postsimulation qualification sensitivity on the complete paired grid. "
                     "The 8 m and 0.5 s outcome remains primary."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round)
    target = args.round / "contact_threshold_sensitivity.json"
    write_json(target, result)
    print(target)
