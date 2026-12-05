"""Compare filter effects across ego policies on the same recordings."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from collision_evaluation import HERE, write_json
from crossing_round_report import eligible
from reference_motion_audit import shard_ci


OUTCOMES = {
    "qualified": lambda row: eligible(row, 8.0, 0.5),
    "raw_target_contact": lambda row: row["target_collision"],
    "third_party": lambda row: row["unrelated_collision"],
    "target_route_departure": lambda row: row["target_left_corridor"],
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_rows(round_dir, cases, seed, arms):
    rows = read_json(round_dir / "collision_rows.json")
    data = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    expected = {(case["scene"], seed, arm) for case in cases for arm in arms}
    if len(rows) != len(data) or set(data) != expected:
        raise ValueError(f"Incomplete or duplicated paired outcome grid in {round_dir}")
    return data


def compare_policies(idm_dir, rl_dir, cohort):
    idm = read_json(idm_dir / "plan.json")
    rl = read_json(rl_dir / "plan.json")
    cohort_file = cohort / "cohort_testing.json"
    cohort_hash = hashlib.sha256(cohort_file.read_bytes()).hexdigest().upper()
    if (idm.get("ego_policy") != "idm" or rl.get("ego_policy") != "rl"
            or idm["seeds"] != rl["seeds"] or len(idm["seeds"]) != 1 or idm["arms"] != rl["arms"]
            or idm["hashes"]["cohort_testing.json"] != cohort_hash
            or rl["hashes"]["cohort_testing.json"] != cohort_hash):
        raise ValueError("Planner comparison requires the same frozen cohort, arms and single seed")
    cases = [case for case in read_json(cohort_file)["scenes"] if case.get("candidate_vehicles")]
    relative = cohort.resolve().relative_to(HERE)
    for case in cases:
        snapshot = cohort / "maps" / case["scene"]
        key = (relative / "maps" / case["scene"]).as_posix()
        actual = hashlib.sha256(snapshot.read_bytes()).hexdigest().upper()
        if idm["hashes"].get(key, "").upper() != actual or rl["hashes"].get(key, "").upper() != actual:
            raise ValueError(f"Snapshot changed across policies for {case['scene']}")
    sources = [case["source"] for case in cases]
    if len(set(sources)) != len(cases):
        raise ValueError("Expected one independent pair per source recording")
    arms, seed = idm["arms"], idm["seeds"][0]
    candidate = arms[-1]
    tables = [validate_rows(path, cases, seed, arms) for path in (idm_dir, rl_dir)]
    comparisons = {}
    for reference in arms[:-1]:
        comparisons[reference] = {}
        for metric, label in OUTCOMES.items():
            events = np.array([
                [[int(label(table[case["scene"], seed, arm])) for arm in (reference, candidate)]
                 for table in tables] for case in cases
            ])
            effects = events[:, :, 1] - events[:, :, 0]
            interaction = 100 * (effects[:, 1:2] - effects[:, 0:1])
            overlap = Counter(zip(effects[:, 0].tolist(), effects[:, 1].tolist()))
            comparisons[reference][metric] = {
                "reference_candidate_counts_by_policy": dict(zip(("idm", "rl"), events.sum(axis=0).tolist())),
                "paired_effect_pp_by_policy": dict(zip(("idm", "rl"), (100 * effects.mean(axis=0)).tolist())),
                "rl_effect_minus_idm_effect_pp": float(interaction.mean()),
                "recording_bootstrap_ci95_pp": shard_ci(interaction, sources, statistic=np.mean)[0],
                "idm_rl_effect_counts": {f"{a:+d},{b:+d}": n for (a, b), n in sorted(overlap.items())},
                "both_gain_recording_ids": [source for source, row in zip(sources, effects, strict=True)
                                            if (row == [1, 1]).all()],
            }
    return {"candidate": candidate, "recordings": len(cases), "seed": seed,
            "difference_definition": "(candidate - reference) under RL minus the same difference under IDM",
            "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--idm", type=Path, required=True)
    parser.add_argument("--rl", type=Path, required=True)
    args = parser.parse_args()
    report = compare_policies(args.idm, args.rl, args.cohort)
    output = args.rl / "crossing_policy_transfer.json"
    write_json(output, report)
    print(json.dumps({reference: result["qualified"] for reference, result in report["comparisons"].items()}),
          flush=True)
