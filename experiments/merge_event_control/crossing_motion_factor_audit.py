"""Separate motion-score and corridor comparisons on the same visible prefix."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_matched_motion_evaluation import observed_target
from av2_motion_fidelity import METRICS, motion
from collision_evaluation import write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from motion_compare import observed_prefix, trajectory_directory
from reference_motion_audit import shard_ci


def audit(cohort, plan, data, arms, position_speed=False, horizon_steps=24, ego=False):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    plan = json.loads(plan.read_text(encoding="utf-8-sig"))
    seeds = plan["seeds"]
    trajectories = trajectory_directory(cohort, plan)
    rows = []
    for case in manifest["scenes"]:
        scene = Path(case["scene"]).stem
        actor = case["candidate_vehicles"][0]["actor_index"]
        if horizon_steps == 24 and not ego:
            real = observed_target(case, scene, data)
        else:
            real = contiguous(observed_pair(case, data, frames=horizon_steps + 1)[0 if ego else 1])
        for seed in seeds:
            simulated = []
            for arm in arms:
                with np.load(trajectories / f"{scene}_{seed}_{arm}.npz") as record:
                    precontact_target = observed_prefix(record, actor)
                    states = record["ego"][:len(precontact_target)] if ego else precontact_target
                    initial = record["ego"][0] if ego else record["actors"][0, actor]
                    np.testing.assert_allclose(initial[:4], real[0, :4], atol=1e-4, rtol=0)
                    np.testing.assert_allclose(np.cos(initial[4] - real[0, 4]), 1, atol=1e-8, rtol=0)
                    simulated.append(states)
            count = min(map(len, [real, *simulated]))
            if count < (12 if position_speed else 11):
                continue
            observed = motion(real[:count], position_speed=position_speed)
            errors = np.abs(np.stack([motion(track[:count], position_speed=position_speed)
                                      for track in simulated]) - observed)
            center = np.asarray(case["crossing_xy"], dtype=float)
            near = bool((np.linalg.norm(real[:count, :2] - center, axis=1) <= 2.5).any())
            rows.append({"scene": scene, "source": case["source"], "seed": seed, "frames": count,
                         f"recorded_{'ego' if ego else 'target'}_near_crossing": near,
                         "errors": dict(zip(arms, errors.tolist()))})
    if not rows:
        raise ValueError("No common visible prefixes long enough for jerk evaluation")
    effects = []
    for i, candidate in enumerate(arms):
        for reference in arms[:i]:
            errors = np.asarray([row["errors"][candidate] for row in rows])
            delta = errors - np.asarray([row["errors"][reference] for row in rows])
            bounds = shard_ci(delta, [row["source"] for row in rows], statistic=np.median)
            effects.append({"candidate": candidate, "reference": reference,
                            "median_delta": dict(zip(METRICS, np.median(delta, axis=0).tolist())),
                            "ci95": dict(zip(METRICS, bounds)),
                            "median_error": dict(zip(METRICS, np.median(errors, axis=0).tolist()))})
    near_key = f"recorded_{'ego' if ego else 'target'}_near_crossing"
    return {"metrics": METRICS, "speed_source": "position" if position_speed else "velocity",
            "horizon_s": horizon_steps / 10, "arms": arms, "pairs": len(rows),
            "median_common_duration_s": float(np.median([row["frames"] - 1 for row in rows]) / 10),
            f"pairs_with_{near_key}": sum(row[near_key] for row in rows),
            "effects": effects, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--position-speed", action="store_true")
    parser.add_argument("--ego", action="store_true", help="Compare recorded and simulated ego motion")
    parser.add_argument("--horizon-steps", type=int, default=24)
    args = parser.parse_args()
    if args.horizon_steps < 11:
        parser.error("horizon should allow at least one jerk estimate from position-derived speed")
    result = audit(args.cohort, args.round / "plan.json", args.interaction_source, args.arms,
                   args.position_speed, args.horizon_steps, args.ego)
    suffix = "_ego" if args.ego else ""
    if args.position_speed:
        suffix += "_position"
    if args.horizon_steps != 24:
        suffix += f"_{args.horizon_steps}steps"
    write_json(args.round / f"common_prefix_motion_factors{suffix}.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
