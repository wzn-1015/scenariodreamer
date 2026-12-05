"""Compare center-distance and oriented-footprint forecasts on saved development rollouts."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from collision_evaluation import BOX, HERE, overlap_series, write_json
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from interaction_exposure import corners, points_to_edges
from utils.collision_helpers import batched_collision_checker


HORIZON = 24
DT = 0.1
ARMS = ("original", "risk_distance", "risk_route")


def footprint_distance(ego, target):
    ego_box, target_box = corners(ego), corners(target)
    gap = np.minimum(points_to_edges(ego_box, target_box), points_to_edges(target_box, ego_box))
    possible = np.linalg.norm(ego[:, :2] - target[:, :2], axis=1) <= (
        np.linalg.norm(ego[:, 5:7], axis=1) + np.linalg.norm(target[:, 5:7], axis=1)) / 2 + 1e-6
    if possible.any():
        contact = batched_collision_checker(ego[possible][:, BOX][None],
                                            target[possible][:, BOX][None])[0].astype(bool)
        gap[np.flatnonzero(possible)[contact]] = 0.0
    return gap


def road_states(path, start, station, steps):
    speed = np.linalg.norm(start[:, 2:4], axis=1)
    future_station = station[:, None] + speed[:, None] * DT * steps
    future = np.broadcast_to(start[:, None], (*future_station.shape, start.shape[-1])).copy()
    future[:, :, :2] = path.position(future_station)
    tangent = path.position(future_station + 0.25) - path.position(future_station - 0.25)
    heading = np.arctan2(tangent[:, :, 1], tangent[:, :, 0])
    future[:, :, 4] = np.where(np.linalg.norm(tangent, axis=-1) > 0, heading, start[:, None, 4])
    return future_station, future


def merge_zone(ego_s, target_s):
    return ((ego_s + GATE_OFFSET >= -10) & (ego_s + GATE_OFFSET <= 15)
            & (target_s + GATE_OFFSET >= -10) & (target_s + GATE_OFFSET <= 15))


def scene_rows(record, merge):
    ego, actors, visible = record["ego"], record["actors"], record["visible"]
    target, target_visible = actors[:, merge.actor], visible[:, merge.actor]
    ego_s, ego_d, ego_heading = merge.ego_path.project(ego)
    target_s, target_d, target_heading = merge.actor_path.project(target)
    steps = np.arange(2, HORIZON + 1, 2)
    frames = np.arange(0, len(ego) - 1, 4)
    in_corridor = (ego_d <= CORRIDOR) & (target_d <= CORRIDOR) & (ego_heading >= 0.68) & (target_heading >= 0.68)
    visible_prior = target_visible | np.r_[target_visible[0], target_visible[:-1]]
    contact = overlap_series(ego, target[:, None], visible_prior[:, None])
    others = np.arange(actors.shape[1]) != merge.actor
    recent = visible | np.vstack((visible[:1], visible[:-1]))
    other_contact = overlap_series(ego, actors[:, others], recent[:, others])
    other_contact |= overlap_series(target, actors[:, others], recent[:, others] & visible_prior[:, None])
    frames = frames[in_corridor[frames] & target_visible[frames]
                    & ~np.logical_or.accumulate(contact | other_contact)[frames]]
    if not len(frames):
        return []
    futures = frames[:, None] + np.arange(1, HORIZON + 1)
    observed = futures < len(ego)
    clipped = np.minimum(futures, len(ego) - 1)
    observed &= ~np.logical_or.accumulate(other_contact)[clipped]
    complete = (observed & target_visible[clipped]).all(axis=1)
    actual_zone = merge_zone(ego_s[clipped], target_s[clipped]) & in_corridor[clipped]
    actual_clearance = footprint_distance(ego, target)[clipped]
    actual_valid = observed & target_visible[clipped] & actual_zone
    actual = np.where(actual_valid, actual_clearance, np.inf).min(axis=1)
    # Contact can end a rollout early. Its coarsened label is known even when the horizon is censored.
    actual = np.where((observed & actual_zone & contact[clipped]).any(axis=1), 0.0, actual)
    eligible = complete | (actual <= 1.0)
    es, ef = road_states(merge.ego_path, ego[frames], ego_s[frames], steps)
    ts, tf = road_states(merge.actor_path, target[frames], target_s[frames], steps)
    zone = merge_zone(es, ts)
    center = np.linalg.norm(ef[:, :, :2] - tf[:, :, :2], axis=-1)
    oriented = footprint_distance(ef.reshape(-1, ef.shape[-1]), tf.reshape(-1, tf.shape[-1])).reshape(zone.shape)
    # Use the same baseline cap for candidates that do not enter the zone together.
    center = np.where(zone, center, 12.0).min(axis=1).clip(max=12)
    oriented = np.where(zone, oriented, 12.0).min(axis=1).clip(max=12)
    return [{"frame": int(frame), "near": bool(distance <= 1), "center_m": float(c), "footprint_m": float(o)}
            for frame, distance, c, o in zip(frames[eligible], actual[eligible], center[eligible], oriented[eligible])]


def average_precision(labels, score):
    order = np.argsort(-score, kind="stable")
    sorted_score, sorted_labels = score[order], labels[order]
    ends = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])
    positives = np.cumsum(sorted_labels)[ends]
    return float(np.sum(np.diff(positives, prepend=0) * positives / (ends + 1)) / labels.sum())


def corridor_rows(record, merge):
    target = record["actors"][:, merge.actor]
    visible = record["visible"][:, merge.actor]
    _, offset, heading = merge.actor_path.project(target)
    outside = (offset > CORRIDOR) | (heading < 0.68)
    steps = 4
    frames = np.arange(0, len(target) - steps, steps)
    windows = frames[:, None] + np.arange(steps + 1)
    eligible = visible[windows].all(axis=1) & ~outside[frames]
    frames, windows = frames[eligible], windows[eligible]
    if not len(frames):
        return []
    predicted = target[frames].copy()
    predicted[:, :2] += predicted[:, 2:4] * steps * DT
    _, next_offset, next_heading = merge.actor_path.project(predicted)
    actual = outside[windows[:, 1:]].any(axis=1)
    return [{"frame": int(frame), "exited": bool(event), "current_offset_m": float(a),
             "next_offset_m": float(b), "next_alignment": float(c)}
            for frame, event, a, b, c in zip(frames, actual, offset[frames], next_offset, next_heading)]


def run(cohort, output, seeds):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    rows = []
    corridor = []
    for case in cases:
        if not case["candidate_vehicles"]:
            continue
        scene = case["scene"]
        with (cohort / "maps" / scene).open("rb") as handle:
            merge = make_merge(pickle.load(handle), case)
        for seed in seeds:
            for arm in ARMS:
                with np.load(cohort / "trajectories" / f"{Path(scene).stem}_{seed}_{arm}.npz") as record:
                    rows.extend({"scene": scene, "seed": seed, "arm": arm, **row} for row in scene_rows(record, merge))
                    corridor.extend({"scene": scene, "seed": seed, "arm": arm, **row}
                                    for row in corridor_rows(record, merge))
    grouped = {}
    for name, subset in [(arm, [row for row in rows if row["arm"] == arm]) for arm in ARMS] + [("all", rows)]:
        labels = np.array([row["near"] for row in subset])
        grouped[name] = {
            "windows": len(subset), "positive": int(labels.sum()),
            "positive_scenes": len({row["scene"] for row in subset if row["near"]}),
            **{key: average_precision(labels, -np.array([row[key] for row in subset])) if labels.any() else None
               for key in ("center_m", "footprint_m")},
        }
    corridor_groups = {}
    for name in (*ARMS, "all"):
        subset = [row for row in corridor if name == "all" or row["arm"] == name]
        labels = np.array([row["exited"] for row in subset])
        corridor_groups[name] = {
            "windows": len(subset), "positive": int(labels.sum()),
            "positive_scenes": len({row["scene"] for row in subset if row["exited"]}),
            **{key: average_precision(labels, np.array([row[key] for row in subset]) * sign) if labels.any() else None
               for key, sign in (("current_offset_m", 1), ("next_offset_m", 1), ("next_alignment", -1))},
        }
    report = {"seeds": seeds, "horizon_s": HORIZON * DT, "by_arm": grouped, "rows": rows,
              "corridor_horizon_s": 0.4, "corridor_by_arm": corridor_groups, "corridor_rows": corridor}
    write_json(output, report)
    print(json.dumps({"contact_proxy": grouped, "corridor_proxy": corridor_groups}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=HERE / "waymo_prospective")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    run(args.cohort, args.output, args.seeds)
