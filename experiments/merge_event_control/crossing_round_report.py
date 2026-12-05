"""Report side-by-side crossing outcomes from the same saved event rows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from reference_motion_audit import shard_ci


def eligible(row, radius, minimum_time):
    if not row["qualified_collision"] or row["first_collision_s"] < minimum_time:
        return False
    return (abs(row["ego_contact_from_merge_start_m"]) <= radius and
            abs(row["target_contact_from_merge_start_m"]) <= radius)


def summarize(rows, methods, cases, radius, minimum_time):
    by_arm = {}
    for method in methods:
        by_arm[method] = {(row["scene"], row["seed"]): row for row in rows if row["arm"] == method}
    keys = set(by_arm[methods[0]])
    if not keys or any(set(values) != keys for values in by_arm.values()):
        raise ValueError("Crossing methods do not share a complete rollout grid")
    sites = defaultdict(list)
    for key in sorted(keys):
        sites[cases[key[0]]["site"]].append(key)
    metrics = ("qualified_crossing_collision", "unrelated_collision", "target_left_corridor")

    def vector(row):
        return [int(eligible(row, radius, minimum_time)), int(row["unrelated_collision"]),
                int(row["target_left_corridor"])]

    counts = {method: dict(zip(metrics, np.sum([vector(row) for row in data.values()], axis=0).tolist()))
              for method, data in by_arm.items()}
    site_counts = {site: {"pairs": len(selected), "counts": {
        method: sum(eligible(by_arm[method][key], radius, minimum_time) for key in selected) for method in methods}}
        for site, selected in sites.items()}
    candidate = methods[-1]
    comparisons = {}
    for ref in methods[:-1]:
        differences = defaultdict(list)
        for key in sorted(keys):
            differences[key[0]].append(np.array(vector(by_arm[candidate][key])) - vector(by_arm[ref][key]))
        values = np.stack([np.mean(deltas, axis=0) for deltas in differences.values()]) * 100
        bounds = shard_ci(values, [cases[scene]["source"] for scene in differences], statistic=np.mean)
        comparisons[ref] = {metric: {"paired_effect_pp": float(mean), "ci95_pp": ci}
                            for metric, mean, ci in zip(metrics, values.mean(axis=0), bounds)}
    return {"pairs": len(keys), "counts": counts, "by_site": site_counts, "candidate": candidate,
            "comparisons": comparisons}


def run(cohort, round_dir):
    rows = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    cases = {row["scene"]: row for row in json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]}
    methods = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))["arms"]
    results = {str(delay): summarize(rows, methods, cases, 8.0, delay) for delay in (0, 0.5, 1.0)}
    write_json(round_dir / "crossing_comparisons.json", results)
    print(json.dumps(results["0"]["counts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.round)
