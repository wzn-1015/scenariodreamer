"""Compare causal per-time and per-distance heading predictions on recorded motions."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair


WINDOW = 5


def samples(track):
    distance = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1)
    heading = (np.diff(track[:, 4]) + np.pi) % (2 * np.pi) - np.pi
    speed = np.linalg.norm(track[:, 2:4], axis=1)
    for t in range(WINDOW, len(track) - 1):
        prior_distance = distance[t - WINDOW:t]
        if np.any(prior_distance < .1) or speed[t] < 1.:
            continue
        prior_heading = heading[t - WINDOW:t]
        curvature = float(np.median(prior_heading / prior_distance))
        predicted = {
            "previous_time_step": prior_heading[-1],
            "historical_median_time": float(np.median(prior_heading)),
            "historical_curvature_current_speed": curvature * speed[t] * DT,
            "historical_curvature_observed_next_distance": curvature * distance[t],
        }
        yield {"turning": abs(heading[t]) / DT >= .1, "changing_speed": abs(speed[t] - speed[t - WINDOW]) >= 1.,
               "error": {arm: float(abs(value - heading[t]) / DT) for arm, value in predicted.items()}}


def audit(cohort):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    records = {case["source"]: list(samples(contiguous(observed_pair(case, None, frames=25)[1])))
               for case in cases}
    groups = {"all": lambda row: True, "turning": lambda row: row["turning"],
              "changing_speed": lambda row: row["changing_speed"]}
    summary = {}
    for name, select in groups.items():
        selected = [[row["error"] for row in rows if select(row)] for rows in records.values()]
        selected = [rows for rows in selected if rows]
        arm_statistics = {}
        if selected:
            for arm in selected[0][0]:
                values = [np.array([row[arm] for row in rows]) for rows in selected]
                arm_statistics[arm] = {"median_recording_mae_rad_s": float(np.median([v.mean() for v in values])),
                                       "pooled_p95_abs_error_rad_s": float(np.quantile(np.concatenate(values), .95))}
        summary[name] = {"recordings": len(selected), "transitions": sum(map(len, selected)),
                         "models": arm_statistics}
    return {"summary": summary,
            "scope": "The current-speed distance forecast is causal. Actual next distance is used only in "
                     "the separately labelled conditional diagnostic. Simulated outcomes are unused."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort)
    write_json(args.output, report)
    print(json.dumps(report["summary"]))
