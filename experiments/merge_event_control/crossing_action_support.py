"""Measure how much feasible action tokens can change each target-risk score."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from collision_guidance import collision_cost
from geometry import CORRIDOR, make_merge
from motion_compare import observed_prefix, trajectory_directory
from utils.k_disks_helpers import forward_k_disks


def feasible_actions(route, ego, actor, vocabulary):
    ego_s, ego_d, _ = (float(x[0]) for x in route.ego_path.project(ego))
    actor_s, offset, cosine = (float(x[0]) for x in route.actor_path.project(actor))
    if actor_s > 3 or ego_s < -48 or ego_d > 3:
        return ego_s, None, None
    tokens = np.arange(len(vocabulary))
    candidate = forward_k_disks(np.repeat(actor[None], len(tokens), axis=0), tokens,
                               vocabulary, DT, np.ones(len(tokens)))
    s, d, alignment = route.actor_path.project(candidate)
    speed = np.linalg.norm(candidate[:, 2:4], axis=1)
    baseline_speed = np.linalg.norm(actor[2:4])
    turn = np.abs((candidate[:, 4] - actor[4] + np.pi) % (2 * np.pi) - np.pi)
    safe = ((s >= actor_s - 0.15) & (d <= max(CORRIDOR, offset + 0.05)) &
            (alignment >= min(0.68, cosine - 0.01)) & (turn <= 0.14) &
            (speed <= 24) & (np.abs(speed - baseline_speed) <= 1.5))
    projected = candidate.copy()
    projected[:, :2] += projected[:, 2:4] * 0.4
    stays = route.actor_path.project(projected)[1] <= CORRIDOR
    if (safe & stays).any():
        safe &= stays
    return ego_s, candidate[safe], s[safe]


def audit(cohort, round_dir, *, include_swept=False):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    with (Path(__file__).resolve().parents[2] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl").open("rb") as handle:
        vocabulary = np.asarray(pickle.load(handle)["V"])
    where = trajectory_directory(cohort, plan)
    modes = {"planar": (False, None), "dense": (False, "dense"), "continuous": (False, "continuous"),
             "eta": (True, "eta")}
    if include_swept:
        modes["swept"] = (False, "swept")
    rows = []
    for case in cases:
        scene = Path(case["scene"]).stem
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            route = make_merge(pickle.load(handle), case)
        for seed in plan["seeds"]:
            with np.load(where / f"{scene}_{seed}_original.npz") as replay:
                prefix = observed_prefix(replay, route.actor)
                ego = replay["ego"]
                for frame in range(0, min(len(prefix), 25), 4):
                    ego_s, actions, stations = feasible_actions(route, ego[frame], prefix[frame], vocabulary)
                    if actions is None or not len(actions):
                        continue
                    output = {}
                    for mode, (road, score) in modes.items():
                        values = collision_cost(route, ego[frame], ego_s, actions, stations, np.empty((0, 8)),
                                                DT, road, score)
                        spread = np.diff(np.quantile(values, [0.1, 0.9]))[0]
                        output[mode] = {"interdecile_score_spread": float(spread),
                                        "flat": bool(np.ptp(values) <= 1e-9),
                                        "all_zero_cost": bool((values == 0).all()),
                                        "all_max_cost": bool((values == 6).all())}
                    rows.append({"recording": case["source"], "frame": frame, "feasible_tokens": len(actions),
                                 "scores": output})
    if not rows:
        raise ValueError("No geometrically feasible scored frames")
    return {
        "support": "All geometrically feasible vocabulary tokens; model logits and third-party filters are excluded.",
        "windows": len(rows), "recordings": len({row["recording"] for row in rows}),
        "median_feasible_tokens": float(np.median([row["feasible_tokens"] for row in rows])),
        "scores": {mode: {
            "flat_frames": sum(row["scores"][mode]["flat"] for row in rows),
            "all_zero_cost_frames": sum(row["scores"][mode]["all_zero_cost"] for row in rows),
            "all_max_cost_frames": sum(row["scores"][mode]["all_max_cost"] for row in rows),
            "median_interdecile_spread": float(np.median([row["scores"][mode]["interdecile_score_spread"] for row in rows])),
        } for mode in modes},
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--include-swept", action="store_true")
    args = parser.parse_args()
    report = audit(args.cohort, args.round, include_swept=args.include_swept)
    filename = "crossing_swept_action_support.json" if args.include_swept else "crossing_action_support.json"
    write_json(args.round / filename, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
