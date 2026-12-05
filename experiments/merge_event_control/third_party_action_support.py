"""Audit alternative-token availability at saved third-party forecast alarms."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import BOX, DT, HERE, write_json
from geometry import make_merge
from motion_compare import trajectory_directory
from third_party_guard import clear_of_third_parties
from utils.collision_helpers import batched_collision_checker
from utils.k_disks_helpers import forward_k_disks


def count_clear(actor, ego, obstacles, vocabulary):
    tokens = np.arange(len(vocabulary))
    states = forward_k_disks(np.repeat(actor[None], len(tokens), axis=0), tokens, vocabulary, DT, np.ones(len(tokens)))
    turn = np.abs((states[:, 4] - actor[4] + np.pi) % (2 * np.pi) - np.pi)
    speed = np.linalg.norm(states[:, 2:4], axis=1)
    heading = np.array([np.cos(actor[4]), np.sin(actor[4])])
    forward = (states[:, :2] - actor[:2]) @ heading >= -.15
    feasible = forward & (turn <= .14) & (speed <= 24) & (np.abs(speed - np.linalg.norm(actor[2:4])) <= 1.5)
    occupied = np.vstack((ego, obstacles))[:, None, BOX]
    for index in np.flatnonzero(feasible):
        feasible[index] = not batched_collision_checker(states[index, BOX][None, None], occupied).any()
    clear = clear_of_third_parties(states, obstacles)
    return int(feasible.sum()), int((feasible & clear).sum())


def audit(cohort, round_dir, reference, seed):
    cases = {case["scene"]: case for case in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]}
    inputs = json.loads((round_dir / "third_party_guard_audit.json").read_bytes())
    plan = json.loads((round_dir / "plan.json").read_bytes())
    path = HERE.parents[1] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl"
    vocabulary = np.asarray(pickle.loads(path.read_bytes())["V"])
    storage = trajectory_directory(cohort, plan)
    rows = []
    for recorded in inputs["rows"]:
        scene = recorded["scene"]
        route = make_merge(pickle.loads((cohort / "maps" / scene).read_bytes()), cases[scene])
        with np.load(storage / f"{Path(scene).stem}_{seed}_{reference}.npz") as replay:
            traffic, ego, visible = replay["actors"], replay["ego"], replay["visible"]
            third_party = np.arange(traffic.shape[1]) != route.actor
            for alarm in recorded["alarms"]:
                frame = round(alarm["time_s"] / DT)
                other = third_party & visible[frame - 1] & visible[frame]
                n, clear = count_clear(traffic[frame - 1, route.actor], ego[frame], traffic[frame, other], vocabulary)
                rows.append({"scene": scene, "time_s": alarm["time_s"],
                             "in_original_context": alarm["would_be_in_guidance_context"],
                             "feasible": n, "feasible_and_clear": clear})
    return {"scope": "Full vocabulary without CtRL-Sim proposal ranking, using recorded next states of other vehicles in the saved rollout. A clear option here is an optimistic bound and does not prove model top-32 support.",
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.reference, args.seed)
    write_json(args.round / "third_party_feasible_action_scan.json", result)
    print(f"{len(result['rows'])} reference alarm states audited", flush=True)
