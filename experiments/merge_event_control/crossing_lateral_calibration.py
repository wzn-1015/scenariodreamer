"""Calibrate a one-step lateral footprint proxy from recorded AV2 motion."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import observed_pair


def calibrate(cohort):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    rows = []
    for case in cases:
        _, target = observed_pair(case, None, frames=25)
        actor = case["candidate_vehicles"][0]["actor_index"]
        data = pickle.loads((cohort / "maps" / case["scene"]).read_bytes())
        length = data["agents"][actor, 0, 5]
        heading = target[:, 4]
        lateral = np.column_stack((-np.sin(heading), np.cos(heading)))
        dyaw = (np.diff(heading) + np.pi) % (2 * np.pi) - np.pi
        dlat = (np.diff(target[:, 2:4], axis=0) * lateral[:-1]).sum(axis=1)
        position_velocity = np.diff(target[:, :2], axis=0) / DT
        position_dlat = (np.diff(position_velocity, axis=0) * lateral[1:-1]).sum(axis=1)
        rotation = length * .5 * np.abs(np.sin(dyaw)) / DT
        values = (np.abs(dlat), np.abs(dyaw) / DT, np.abs(dlat) + rotation,
                  np.abs(position_dlat) + rotation[1:])
        rows.append({"scene": case["scene"], "fixed_vehicle_length_m": float(length),
                     "channels": [value[np.isfinite(value)].tolist() for value in values]})
    keys = ("center_lateral_step_velocity_delta_m_s", "yaw_rate_rad_s",
            "corner_proxy_velocity_field_m_s", "corner_proxy_position_diff_m_s")
    summary = {}
    for index, key in enumerate(keys):
        sample = np.concatenate([row["channels"][index] for row in rows])
        summary[key] = {f"p{q}": float(np.percentile(sample, q)) for q in (50, 75, 90, 95, 99)}
        summary[key]["windows"] = len(sample)
    scope = (f"{len(rows)} previously used AV2 development recordings, first 2.4 s of recorded target motion and "
             "fixed simulation box length. The corner proxy sums lateral speed variation and half-length times "
             "yaw change per step. Calibration uses no simulated collision outcomes.")
    return {"scope": scope, "recordings": len(rows), "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = calibrate(args.cohort)
    write_json(args.output, report)
    print(json.dumps(report["summary"]))
