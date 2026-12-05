"""Bound the effect of unavailable simulation endpoints on the paired gain."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json


def bound(source, comparisons):
    recorded = {row["scene"]: row["results"]["24"] for row in source["rows"]
                if row["results"].get("24") is not None}
    by_seed = [{row["scene"]: row for row in comparison["rows"]} for comparison in comparisons]
    if any(rows.keys() != recorded.keys() for rows in by_seed):
        raise ValueError("Censoring bounds require the same frozen recorded scenes")
    lower, upper = [], []
    missing = 0
    for scene, row in recorded.items():
        recorded_gain = row["errors_m"][0] - row["errors_m"][1]
        separation = row["geometry_disagreement_m"]
        low, high = [], []
        for rows in by_seed:
            simulation = rows[scene].get("sim_errors_m")
            if simulation is None:
                low.append(-separation)
                high.append(separation)
                missing += 1
            else:
                gain = simulation[0] - simulation[1]
                if abs(gain) > separation + 1e-4:
                    raise ValueError(f"Predictions do not satisfy the geometry bound for {scene}")
                low.append(gain)
                high.append(gain)
        lower.append(float(np.mean(low)) - recorded_gain)
        upper.append(float(np.mean(high)) - recorded_gain)
    return {"scenes": len(recorded), "seeds": len(comparisons), "missing_scene_seeds": missing,
            "finite_cohort_minimum_m": float(np.mean(lower)), "finite_cohort_maximum_m": float(np.mean(upper))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("comparisons", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    comparisons = [json.loads(path.read_text(encoding="utf-8")) for path in args.comparisons]
    write_json(args.output, bound(source, comparisons))
