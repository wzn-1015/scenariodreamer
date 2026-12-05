"""Measure kinematic sensitivity to timestamps and speed channels on real trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_motion_fidelity import METRICS, motion
from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import observed_pair


def yaw_quantile(headings, steps):
    change = headings[steps:] - headings[:-steps]
    wrapped = (change + np.pi) % (2 * np.pi) - np.pi
    return float(np.quantile(np.abs(wrapped) / (DT * steps), .95))


def audit(cohort, interaction_source=None):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    rows = []
    for case in cases:
        pair = observed_pair(case, interaction_source, frames=25)
        items = {}
        for label, states in zip(("ego", "target"), pair, strict=True):
            if not np.isfinite(states).all():
                continue
            speed_channel = motion(states)
            position_channel = motion(states, position_speed=True)
            difference = np.abs(position_channel - speed_channel).tolist()
            # Separate the angular-rate sampling effect from the speed channel.
            difference[-1] = abs(yaw_quantile(states[:, 4], 1) - yaw_quantile(states[:, 4], 2))
            items[label] = difference
        rows.append({"recording": case["source"], "site": case["site"], "absolute_convention_difference": items})
    quantiles = {}
    for label in ("ego", "target"):
        differences = [row["absolute_convention_difference"][label] for row in rows
                       if label in row["absolute_convention_difference"]]
        if differences:
            data = np.quantile(differences, [.5, .9, .95], axis=0).T.tolist()
            quantiles[label] = {"recordings": len(differences), "q50_q90_q95": dict(zip(METRICS, data))}
    return {"scope": "Recorded first 2.4 s per scene. Linear metrics compare stored velocity versus positional secants. Yaw rate compares 100 and 200 ms differences. These are convention discrepancies, not measurement error or noninferiority margins.",
            "summary": quantiles, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.interaction_source)
    write_json(args.output, result)
    print(json.dumps(result["summary"]), flush=True)
