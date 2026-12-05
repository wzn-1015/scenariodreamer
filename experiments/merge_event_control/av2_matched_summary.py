"""Summarize same-scene real and simulated forecast errors."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from forecast_audit import METHODS


def summarize(comparison):
    rows = [row for row in comparison["rows"] if "sim_errors_m" in row]
    excluded = Counter(row["excluded"] for row in comparison["rows"] if "excluded" in row)
    report = {"eligible": comparison["eligible"], "observed": len(rows), "excluded": dict(excluded),
              "observed_by_city": dict(sorted(Counter(row["city"] for row in rows).items()))}
    if not rows:
        return report
    real = np.array([row["real_errors_m"] for row in rows])
    simulated = np.array([row["sim_errors_m"] for row in rows])
    real_gain = real[:, 0] - real[:, 1]
    simulated_gain = simulated[:, 0] - simulated[:, 1]
    difference = simulated_gain - real_gain
    cities = np.asarray([row["city"] for row in rows])
    draws = np.random.default_rng(47).integers(len(rows), size=(10000, len(rows)))
    interval = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
    report.update({"real_error_m": dict(zip(METHODS, real.mean(axis=0).tolist())),
                   "sim_error_m": dict(zip(METHODS, simulated.mean(axis=0).tolist())),
                   "real_centerline_gain_m": float(real_gain.mean()),
                   "sim_centerline_gain_m": float(simulated_gain.mean()),
                   "sim_gain_minus_real_gain_m": float(difference.mean()),
                   "median_gain_difference_m": float(np.median(difference)),
                   "scene_ci95_m": interval.tolist(),
                   "gain_difference_by_city_m": {
                       city: float(difference[cities == city].mean()) for city in report["observed_by_city"]
                   },
                   "gain_difference_without_city_m": {
                       city: float(difference[cities != city].mean()) for city in report["observed_by_city"]
                       if (cities != city).any()
                   },
                   "higher_gain_in_simulation": int((difference > 0).sum())})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.comparison.read_text(encoding="utf-8")))
    write_json(args.output, result)
