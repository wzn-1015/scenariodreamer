"""Trace recorded and simulated speed on the same pre-contact windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from crossing_round_report import eligible
from motion_compare import observed_prefix, trajectory_directory


def audit(cohort, round_dir, source, reference, candidate):
    cases = {Path(row["scene"]).stem: row for row in json.loads(
        (cohort / "cohort_testing.json").read_bytes())["scenes"]}
    plan = json.loads((round_dir / "plan.json").read_bytes())
    if candidate == reference or {candidate, reference} - set(plan["arms"]):
        raise ValueError("Choose two distinct arms in the frozen replay grid")
    store = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_bytes())
    events = {(Path(row["scene"]).stem, row["seed"], row["arm"]): eligible(row, 8.0, 0.5) for row in outcomes}
    results = []
    for scene, case in cases.items():
        real = contiguous(observed_pair(case, source, frames=25)[1])
        actor = case["candidate_vehicles"][0]["actor_index"]
        for seed in plan["seeds"]:
            replay_states = []
            for arm in (reference, candidate):
                with np.load(store / f"{scene}_{seed}_{arm}.npz") as record:
                    replay_states.append(observed_prefix(record, actor))
            frames = min(map(len, (real, *replay_states)))
            speeds = [np.linalg.norm(states[:frames, 2:4], axis=1) for states in (real, *replay_states)]
            actual, baseline, variant = speeds
            delta = variant - baseline
            different = np.flatnonzero(np.abs(delta) > 1e-4)
            first = int(different[0]) if len(different) else None
            one_second = [float(np.mean(speed[5:11] - actual[5:11])) for speed in speeds[1:]] if frames > 10 else None
            results.append({"scene": scene, "seed": seed, "recording": case["source"],
                            "qualified": [events[scene, seed, arm] for arm in (reference, candidate)],
                            "frames": frames, "first_speed_difference_s": None if first is None else first * DT,
                            "first_speed_difference_m_s": None if first is None else float(delta[first]),
                            "signed_speed_error_at_1s_m_s": one_second,
                            "recorded_speed_m_s": actual.tolist(), "reference_speed_m_s": baseline.tolist(),
                            "candidate_speed_m_s": variant.tolist()})
    return {"reference": reference, "candidate": candidate, "dt_s": DT, "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.interaction_source, args.reference, args.candidate)
    out = args.round / f"speed_divergence_{args.reference}_vs_{args.candidate}.json"
    write_json(out, result)
    print(f"{len(result['rows'])} pairs traced in {out}", flush=True)
