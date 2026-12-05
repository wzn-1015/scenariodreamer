"""Evaluate a fixed vehicle pair from recorded traffic, independently of control."""

import argparse
import json
import pickle

import numpy as np

from geometry import CORRIDOR, GATE_OFFSET, make_merge, passage, verify
from rollout import DT, cohort_paths
from utils.collision_helpers import batched_collision_checker


def initial_conditions(data, merge):
    def approach(path, state):
        s, offset, cosine = (float(x[0]) for x in path.project(state))
        return s, offset, cosine, float(np.linalg.norm(state[2:4]))

    ego = approach(merge.ego_path, data["agents"][-1, 0])
    actor = approach(merge.actor_path, data["agents"][merge.actor, 0])
    distinct_branches = (merge.ego_nodes[0] != merge.node and merge.actor_nodes[0] != merge.node and
                         merge.ego_nodes[merge.ego_nodes.index(merge.node) - 1] !=
                         merge.actor_nodes[merge.actor_nodes.index(merge.node) - 1])
    upstream = all(s <= -GATE_OFFSET + 0.5 and o <= CORRIDOR and c >= 0.68
                   for s, o, c, _ in (ego, actor))
    return {"ego_initial": ego, "actor_initial": actor,
            "two_upstream_branches": bool(distinct_branches and upstream),
            "simple_routes": len(set(merge.ego_nodes)) == len(merge.ego_nodes) and
                             len(set(merge.actor_nodes)) == len(merge.actor_nodes)}


def measure(merge, record):
    actors, masks, ego = record["actors"], record["visible"], record["ego"]
    actor = actors[:, merge.actor]
    ego_t, ego_out = passage(merge.ego_path, ego, np.ones(len(ego), dtype=bool), DT)
    actor_t, actor_out = passage(merge.actor_path, actor, masks[:, merge.actor], DT)
    gap = round(actor_t - ego_t, 6) if ego_t is not None and actor_t is not None else None
    fields = [0, 1, 4, 5, 6]
    others = np.arange(actors.shape[1]) != merge.actor
    collision = batched_collision_checker(actor[None, :, fields],
                                          actors[:, others][:, :, fields].transpose(1, 0, 2)).T
    # An actor marked as removed at this step may still have collided at its last pose.
    recent = masks | np.concatenate([masks[:1], masks[:-1]])
    non_pair_collision = bool(np.any(collision & recent[:, merge.actor, None] & recent[:, others]))
    ego_pair_overlap = batched_collision_checker(ego[:, fields][None], actor[:, fields][None])[0].astype(bool)
    ego_pair_collision = bool(np.any(ego_pair_overlap & recent[:, merge.actor]))
    _, offset, cosine = merge.actor_path.project(actor)
    corridor = (offset <= CORRIDOR) & (cosine >= 0.68)
    stop = int(np.ceil(actor_t / DT)) + 1 if actor_t is not None else len(actor)
    corridor_loss = bool(np.any(masks[:stop, merge.actor] & ~corridor[:stop]))
    outcome = json.loads(record["outcomes"].item())
    completed = ego_out and actor_out
    valid = completed and not (non_pair_collision or ego_pair_collision or outcome["collision"] or
                               outcome["off_route"] or corridor_loss)
    behind = bool(valid and gap is not None and 0.8 <= gap <= 2.8)
    ahead = bool(valid and gap is not None and -2.8 <= gap <= -0.8)
    right_censored = bool(outcome["completed"] and ego_t is not None and not actor_out and
                          (len(ego) - 1) * DT < ego_t + 2.8)
    actor_active = masks[:, merge.actor]
    consecutive = actor_active[1:] & actor_active[:-1]
    accel = np.abs(np.diff(np.linalg.norm(actor[:, 2:4], axis=1))[consecutive]) / DT
    return {"ego_pass_s": ego_t, "actor_pass_s": actor_t, "signed_gap_s": gap,
            "both_clear": completed, "valid_pair": valid, "target_behind": behind, "target_ahead": ahead,
            "short_route_censoring": right_censored,
            "ego_target_collision": ego_pair_collision, "target_background_collision": non_pair_collision,
            "target_abs_accel_p95": float(np.quantile(accel, 0.95)) if len(accel) else None,
            "target_corridor_loss": corridor_loss, **outcome}


def main(waymo, prospective=False):
    verify()
    audit, maps, destination = cohort_paths(waymo, prospective)
    cases = [s for s in json.loads(audit.read_text(encoding="utf-8"))["scenes"] if s["candidate_vehicles"]]
    rows = []
    for case in cases:
        scene = case["scene"]
        with (maps / scene).open("rb") as handle:
            data = pickle.load(handle)
        merge = make_merge(data, case)
        initial = initial_conditions(data, merge)
        for file in sorted((destination / "trajectories").glob(f"{scene[:-4]}_*.npz")):
            if file.stem.endswith(".tmp"):
                continue
            seed, arm = file.stem[len(scene[:-4]) + 1:].split("_", 1)
            with np.load(file) as record:
                rows.append({"scene": scene, "seed": int(seed), "arm": arm, **initial, **measure(merge, record)})
        print(scene, list(merge.ego_nodes), list(merge.actor_nodes), initial)
    (destination / "outcomes.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    for row in rows:
        print(*(row[key] for key in ("scene", "seed", "arm", "two_upstream_branches", "ego_pass_s", "actor_pass_s",
                                    "valid_pair", "collision", "target_corridor_loss")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--waymo", action="store_true")
    parser.add_argument("--prospective", action="store_true")
    args = parser.parse_args()
    main(args.waymo, args.prospective)
