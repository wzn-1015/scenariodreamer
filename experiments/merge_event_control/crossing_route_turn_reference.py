"""Test whether centerline curvature predicts recorded target heading changes."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from geometry import CORRIDOR, make_merge
from motion_compare import observed_prefix, trajectory_directory


def wrapped(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def route_heading(route, station, chord):
    direction = route.position(station + chord / 2) - route.position(station - chord / 2)
    return np.arctan2(direction[:, 1], direction[:, 0])


def matched_turn_scale(cohort, round_dir, arm, cases):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    if arm not in plan["arms"]:
        raise ValueError("The reference arm must belong to the frozen rollout plan")
    trajectory = trajectory_directory(cohort, plan)
    measured, simulated = [], []
    pairs = 0
    for case in cases:
        actor = case["candidate_vehicles"][0]["actor_index"]
        scene = Path(case["scene"]).stem
        real = contiguous(observed_pair(case, None, frames=25)[1])
        for seed in plan["seeds"]:
            with np.load(trajectory / f"{scene}_{seed}_{arm}.npz") as record:
                rollout = observed_prefix(record, actor)
            frames = min(len(real), len(rollout))
            if frames < 3:
                continue
            pairs += 1
            for track, out in ((real, measured), (rollout, simulated)):
                turn = wrapped(np.diff(track[:frames, 4])) / DT
                out.append(np.abs(np.diff(turn)))
    if not pairs:
        raise ValueError("No matched contact-free windows for turn-scale comparison")
    return {"arm": arm, "pairs": pairs, "transitions": sum(map(len, measured)),
            "abs_change_in_yaw_rate_rad_s": {
                group: {str(q): float(np.quantile(np.concatenate(values), q / 100))
                        for q in (50, 75, 90, 95)}
                for group, values in (("measured", measured), ("simulated", simulated))
            }}


def audit(cohort, round_dir=None, arm=None):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    rows = []
    for case in cases:
        _, target = observed_pair(case, None, frames=25)
        track = contiguous(target)
        if len(track) < 3:
            continue
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            path = make_merge(pickle.load(handle), case).actor_path
        station, offset, alignment = path.project(track)
        speed = np.linalg.norm(track[:, 2:4], axis=1)
        delta = wrapped(np.diff(track[:, 4]))
        # Only the prior transition is used for the history-based prediction.
        previous_turn = np.r_[0.0, delta[:-1]]
        next_station = station[:-1] + DT * speed[:-1] * np.maximum(alignment[:-1], 0.0)
        valid = (speed[:-1] >= 1.0) & (offset[:-1] <= CORRIDOR) & (alignment[:-1] >= .68)
        valid[0] = False
        measured = delta[valid] / DT
        predictions = {"constant_heading": np.zeros(len(measured)),
                       "previous_yaw_rate": previous_turn[valid] / DT}
        for chord in (2.0, 4.0, 6.0):
            heading = route_heading(path, station[:-1], chord)
            moving = route_heading(path, next_station, chord)
            predictions[f"centerline_{chord:g}m"] = wrapped(moving - heading)[valid] / DT
        if len(measured):
            errors = {arm: np.abs(prediction - measured).tolist()
                      for arm, prediction in predictions.items()}
            rows.append({"recording": case["source"], "yaw_rate_rad_s": measured.tolist(), "errors": errors})
    if not rows:
        raise ValueError("No recorded target motion has usable route projections")

    def summary(turning_only):
        windows = []
        for row in rows:
            yaw = np.asarray(row["yaw_rate_rad_s"])
            mask = np.abs(yaw) >= .1 if turning_only else np.ones(len(yaw), dtype=bool)
            if mask.any():
                windows.append({key: np.asarray(value)[mask] for key, value in row["errors"].items()})
        if not windows:
            return {"recordings": 0, "transitions": 0}
        by_model = {}
        for model in windows[0]:
            errors = [window[model] for window in windows]
            by_model[model] = {"median_of_scene_mae_rad_s": float(np.median([np.mean(x) for x in errors])),
                               "pooled_p95_absolute_error_rad_s": float(np.quantile(np.concatenate(errors), .95))}
        return {"recordings": len(windows), "transitions": sum(len(x["constant_heading"]) for x in windows),
                "models": by_model}

    report = {"scope": "Recorded target motion in the first 2.4 s of development recordings; "
                       "next heading is unknown when constructing predictors. The turning stratum "
                       "uses the measured next heading change only for evaluation.",
              "all_frames": summary(False), "turning_frames_at_least_0_1_rad_s": summary(True), "rows": rows}
    if round_dir is not None:
        report["precontact_observed_and_simulated_turn_scale"] = matched_turn_scale(cohort, round_dir, arm, cases)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.round) != bool(args.arm):
        parser.error("--round and --arm are required together")
    result = audit(args.cohort, args.round, args.arm)
    write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))
