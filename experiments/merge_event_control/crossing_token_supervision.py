"""Audit recorded-motion supervision on CtRL-Sim's closed-loop states."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json


ARM = "risk_distance_corridor_lookahead"
STEPS = 12


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare(cohort, output, limit):
    from crossing_recorded_route_audit import contiguous, observed_pair

    cases = read_json(cohort / "cohort_testing.json")["scenes"]
    cases = sorted(cases, key=lambda case: hashlib.sha256(case["scene"].encode()).digest())[:limit]
    tracks = {case["scene"]: contiguous(observed_pair(case, None, STEPS + 1)[1]).tolist() for case in cases}
    write_json(output / "recorded_supervision.json", tracks)


def pose_error(states, recorded):
    position = np.linalg.norm(states[..., :2] - recorded[:2], axis=-1)
    heading_delta = states[..., 4] - recorded[4]
    yaw = np.abs(np.arctan2(np.sin(heading_delta), np.cos(heading_delta)))
    return position + states[..., 5] * 0.5 * yaw, position, yaw


def inspect_tokens(state, logits, native, vocabulary, recorded, route, *, training=False):
    from geometry import CORRIDOR
    from utils.k_disks_helpers import forward_k_disks

    tokens = np.argsort(-logits, kind="stable")
    proposals = forward_k_disks(np.repeat(state[None], len(tokens), axis=0), tokens,
                                vocabulary, DT, np.ones(len(tokens)))
    station, offset, alignment = route.project(proposals)
    feasible = (offset <= CORRIDOR) & (alignment >= 0.68)
    cost, position_error, yaw_error = pose_error(proposals, recorded)

    def result(rank):
        return {"token": int(tokens[rank]), "rank": int(rank + 1), "cost_m": float(cost[rank]),
                "position_error_m": float(position_error[rank]), "yaw_error_rad": float(yaw_error[rank]),
                "route_feasible": bool(feasible[rank])}

    def best(limit):
        allowed = np.flatnonzero(feasible[:limit])
        return result(allowed[np.argmin(cost[allowed])]) if len(allowed) else None

    scores = {"native": result(np.flatnonzero(tokens == native)[0]), "top32": best(32), "full": best(len(tokens))}
    if training:
        current_station, current_offset, current_alignment = (values[0] for values in route.project(state))
        trans = vocabulary[tokens]
        current = np.broadcast_to([current_station, current_offset, current_alignment, np.linalg.norm(state[2:4])],
                                  (len(tokens), 4))
        features = np.column_stack((logits[tokens] - logits[tokens[0]], trans, station - current_station,
                                    offset, alignment, current))
        scores["training"] = {"tokens": tokens, "features": features.astype(np.float32),
                              "feasible": feasible, "cost": cost.astype(np.float32)}
    return scores


def run(cohort, output, seed, *, export_training=False):
    from controller import steer
    from geometry import make_merge
    from motion_compare import observed_prefix
    from rollout import Simulator, VectorizedIDM, reproduce, simulate

    observed = read_json(output / "recorded_supervision.json")
    cases = {case["scene"]: case for case in read_json(cohort / "cohort_testing.json")["scenes"]}
    maps = cohort / "maps"
    reproduce.setup_torch()
    cfg = reproduce.config(["sim.policy=idm", "sim.verbose=False", "sim.steps=120",
                            f"sim.dataset_path={maps.resolve().as_posix()}"])
    env = Simulator(cfg)
    env.test_files = sorted(path.resolve().as_posix() for path in maps.glob("*.pkl"))
    indices = {Path(path).name: index for index, path in enumerate(env.test_files)}
    planner = VectorizedIDM(cfg, env)
    rows = []
    replays = []
    metrics = ("cost_m", "position_error_m", "yaw_error_rad")
    for name, track in observed.items():
        case = cases[name]
        destination = output / "training" / f"{Path(name).stem}.npz"
        if export_training and destination.is_file():
            continue
        with (maps / name).open("rb") as stream:
            merge = make_merge(pickle.load(stream), case)
        frame_rows = []

        def capture(step, actor, logits, action):
            # Simulator increments t before sampling the transition from t-1 to t.
            if 0 < step < len(track):
                frame_rows.append({"scene": name, "step": step, "actor_before": actor,
                                   **inspect_tokens(actor, logits, action, env.ctrl_sim_dset.V,
                                                    np.asarray(track[step]), merge.actor_path,
                                                    training=export_training)})

        replay = simulate(env, planner, indices[name], case.get("seed_scene", name), seed,
                          steer(env, case, seed, ARM, observe_proposals=capture))
        stop = len(observed_prefix(replay, merge.actor))
        prefix = [row for row in frame_rows if row["step"] < stop]
        for row in prefix:
            step = row["step"]
            actor_states = replay["actors"][:, merge.actor]
            np.testing.assert_array_equal(row.pop("actor_before"), actor_states[step - 1])
            row["executed"] = dict(zip(metrics, map(float, pose_error(actor_states[step], np.asarray(track[step])))))
        frozen = cohort / "trajectories" / f"{Path(name).stem}_{seed}_{ARM}.npz"
        with np.load(frozen) as previous:
            exact = all(np.array_equal(replay[key], previous[key]) for key in ("ego", "actors", "visible"))
        if export_training:
            if not exact:
                raise RuntimeError(f"Training replay differs from the frozen trajectory for {name}")
            destination.parent.mkdir(exist_ok=True)
            batches = [row.pop("training") for row in prefix]
            arrays = {key: np.stack([batch[key] for batch in batches]) for key in batches[0]} if batches else {}
            pending = destination.with_suffix(".tmp.npz")
            np.savez_compressed(pending, site=case["site"], source=case["source"],
                                steps=np.asarray([row["step"] for row in prefix]), **arrays)
            pending.replace(destination)
        replays.append({"scene": name, "exact_frozen_replay": exact, "captured_before_contact": len(prefix)})
        rows.extend(prefix)
        print(json.dumps(replays[-1]), flush=True)
    if export_training:
        count = len(list((output / "training").glob("*.npz")))
        if count != len(observed):
            raise RuntimeError(f"Expected {len(observed)} training replays, found {count}")
        print(json.dumps({"frozen_training_replays": count}), flush=True)
        return
    paired = [row for row in rows if row["top32"] is not None]
    if not paired:
        raise ValueError("No common observed and simulated approach steps admit a top-32 token")
    summary = {method: {metric: float(np.mean([row[method][metric] for row in paired])) for metric in metrics}
               for method in ("native", "executed", "top32", "full")}
    summary["steps_top32_reaches_full"] = sum(row["top32"]["token"] == row["full"]["token"] for row in paired)
    summary["steps_top32_improves_native_yaw"] = sum(row["top32"]["yaw_error_rad"] < row["native"]["yaw_error_rad"] for row in paired)
    summary["comparable_steps"] = len(paired)
    write_json(output / "token_supervision_audit.json", {"arm": ARM, "seed": seed, "replays": replays,
                                                          "summary": summary, "rows": rows})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--export-training", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        prepare(args.cohort, args.output, args.limit)
    else:
        run(args.cohort, args.output, args.seed, export_training=args.export_training)
