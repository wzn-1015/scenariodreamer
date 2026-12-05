"""Measure fixed-time motion agreement with explicit bounds for censored replays."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from crossing_round_report import eligible
from motion_compare import observed_prefix, trajectory_directory


FEATURES = ("speed_m_s", "abs_acceleration_m_s2", "abs_yaw_rate_rad_s")
ANGULAR_ACCELERATION = "abs_angular_acceleration_rad_s2"
STEPS = (5, 10, 15, 24)


def window_motion(states, endpoint, *, position_speed=False, angular_acceleration=False):
    """Use a fixed trailing half-second to limit sensitivity to frame noise."""
    if len(states) <= endpoint:
        return None
    window = states[endpoint - 5:endpoint + 1, :5]
    if position_speed:
        speed = np.linalg.norm(np.diff(window[:, :2], axis=0), axis=1) / DT
    else:
        speed = np.linalg.norm(window[:, 2:4], axis=1)
    heading_delta = np.diff(window[:, 4])
    yaw = (heading_delta + np.pi) % (2 * np.pi) - np.pi
    metrics = [speed.mean(), abs(speed[-1] - speed[0]) / ((len(speed) - 1) * DT),
               np.abs(yaw).sum() / (5 * DT)]
    if angular_acceleration:
        yaw_rate = yaw / DT
        metrics.append(np.abs(np.diff(yaw_rate)).mean() / DT)
    return np.asarray(metrics)


def motion_comparison(rows, step, features=FEATURES):
    measured = [row["error_delta"][str(step)] for row in rows if row["error_delta"][str(step)] is not None]
    differences = np.asarray(measured).reshape(-1, len(features))
    missing = len(rows) - len(differences)
    available = [row["availability"][str(step)] for row in rows]
    out = {"pairs": len(rows), "matched": len(differences), "missing": missing,
           "reference_only": sum(obs and ref and not cand for obs, ref, cand in available),
           "candidate_only": sum(obs and cand and not ref for obs, ref, cand in available)}
    if not rows:
        return out
    for name, values in zip(features, differences.T, strict=True):
        improvement = int((values < -1e-6).sum())
        deterioration = int((values > 1e-6).sum())
        net = improvement - deterioration
        out[name] = {"improved": improvement, "worsened": deterioration,
                     "tied": len(values) - improvement - deterioration,
                     "matched_median_error_change": float(np.median(values)) if len(values) else None,
                     "net_improvement_bounds_pp": [100 * (net - missing) / len(rows),
                                                   100 * (net + missing) / len(rows)]}
    return out


def audit(cohort, round_dir, source, candidate, reference, *, position_speed=False, ego=False,
          angular_acceleration=False):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    if reference == candidate or {reference, candidate} - set(plan["arms"]):
        raise ValueError("Two distinct frozen arms are required")
    trajectory = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    outcomes = {(Path(row["scene"]).stem, row["seed"], row["arm"]): eligible(row, 8.0, 0.5)
                for row in outcomes}
    features = (*FEATURES, ANGULAR_ACCELERATION) if angular_acceleration else FEATURES
    rows = []
    for case in cases:
        scene = Path(case["scene"]).stem
        actor = case["candidate_vehicles"][0]["actor_index"]
        real = contiguous(observed_pair(case, source, max(STEPS) + 1)[0 if ego else 1])
        for seed in plan["seeds"]:
            histories = {}
            for arm in (reference, candidate):
                with np.load(trajectory / f"{scene}_{seed}_{arm}.npz") as record:
                    available = observed_prefix(record, actor)
                    track = record["ego"] if ego else record["actors"][:, actor]
                    np.testing.assert_allclose(track[0, :4], real[0, :4], atol=1e-4, rtol=0)
                    histories[arm] = track[:len(available)]
            row = {"recording": case["source"], "scene": scene, "seed": seed,
                   "qualified_in_either_arm": any(outcomes[scene, seed, arm] for arm in histories),
                   "error_delta": {}, "signed_speed_error_m_s": {}, "availability": {}}
            for step in STEPS:
                observed, baseline, method = (
                    window_motion(states, step, position_speed=position_speed,
                                  angular_acceleration=angular_acceleration)
                    for states in (real, histories[reference], histories[candidate]))
                row["availability"][str(step)] = [window is not None for window in (observed, baseline, method)]
                if any(x is None for x in (observed, baseline, method)):
                    row["error_delta"][str(step)] = None
                    row["signed_speed_error_m_s"][str(step)] = None
                    continue
                row["error_delta"][str(step)] = (np.abs(method - observed) - np.abs(baseline - observed)).tolist()
                row["signed_speed_error_m_s"][str(step)] = [float(baseline[0] - observed[0]),
                                                          float(method[0] - observed[0])]
            rows.append(row)
    return {"reference": reference, "candidate": candidate, "features": features, "rows": rows,
            "role": "ego" if ego else "target",
            "speed_source": "position differences" if position_speed else "velocity field",
            "window": "Trailing 0.5 s of contiguous observed motion strictly before first simulated contact or disappearance.",
            "endpoints": {str(step): {
                "seconds": step * DT, "all_pairs": motion_comparison(rows, step, features),
                "event_pairs": motion_comparison([row for row in rows if row["qualified_in_either_arm"]],
                                                 step, features),
            } for step in STEPS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--position-speed", action="store_true")
    parser.add_argument("--ego", action="store_true")
    parser.add_argument("--angular-acceleration", action="store_true")
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.interaction_source, args.candidate, args.reference,
                   position_speed=args.position_speed, ego=args.ego, angular_acceleration=args.angular_acceleration)
    suffix = "_position" if args.position_speed else ""
    if args.ego:
        suffix += "_ego"
    if args.angular_acceleration:
        suffix += "_angular"
    name = f"motion_censoring_{args.reference}_vs_{args.candidate}{suffix}.json"
    write_json(args.round / name, result)
    print(json.dumps({
        key: [value["all_pairs"]["matched"], value["event_pairs"]["matched"]]
        for key, value in result["endpoints"].items()}), flush=True)
