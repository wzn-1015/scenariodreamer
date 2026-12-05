"""Compare geometry forecast gains on scenes shared by two ego policies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json


def paired_interval(shards):
    totals = np.asarray([sum(values) for values in shards.values()])
    sizes = np.asarray([len(values) for values in shards.values()])
    draws = np.random.default_rng(47).integers(len(sizes), size=(10000, len(sizes)))
    samples = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def compare(reference, treatment):
    if any(reference[key] != treatment[key] for key in ("seed", "cohort")):
        raise ValueError("The inputs must share the cohort and seed")
    result = []
    for left, right in zip(reference["results"], treatment["results"], strict=True):
        if left["horizon_s"] != right["horizon_s"]:
            raise ValueError("The inputs must share the same horizons")
        left_rows = {row["scene"]: row for row in left["rows"]}
        right_rows = {row["scene"]: row for row in right["rows"]}
        if left_rows.keys() != right_rows.keys():
            raise ValueError("The inputs must share the same scenes")
        common = []
        shards = defaultdict(list)
        for scene, row in left_rows.items():
            other = right_rows[scene]
            if row["shard"] != other["shard"]:
                raise ValueError(f"Different source shards for {scene}")
            if row["windows"] and other["windows"]:
                planar_left, center_left, _ = row["means_m"]
                planar_right, center_right, _ = other["means_m"]
                left_gain, right_gain = planar_left - center_left, planar_right - center_right
                common.append((left_gain, right_gain))
                shards[row["shard"]].append(right_gain - left_gain)
        comparison = {"horizon_s": left["horizon_s"], "shared_scenes": len(common), "total_scenes": len(left_rows)}
        if common:
            baseline, treatment_gain = np.mean(common, axis=0)
            comparison.update({
                "shards": len(shards),
                "baseline_centerline_improvement_m": float(baseline),
                "treatment_centerline_improvement_m": float(treatment_gain),
                "treatment_minus_baseline_m": float(treatment_gain - baseline),
                "shard_ci95_m": paired_interval(shards),
            })
        result.append(comparison)
    return {"baseline": reference["policy"], "treatment": treatment["policy"], "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("treatment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    treatment = json.loads(args.treatment.read_text(encoding="utf-8"))
    write_json(args.output, compare(baseline, treatment))
