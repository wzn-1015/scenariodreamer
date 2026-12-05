"""Measure equal-budget token search for offline reconstruction of real motion."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, DT, ORIGIN, OUTPUT, SOURCE, STATE_COLUMNS, motion
from collision_evaluation import HERE, write_json
from utils.k_disks_helpers import (forward_k_disks, get_local_state_transition,
                                    transform_box_corners_from_local_state, transform_box_corners_from_vocab)


BEAM = 8
CORNERS = np.array([[[-2.25, -.9], [-2.25, .9], [2.25, .9], [2.25, -.9]]])


def compose(candidates, vocabulary, token_boxes, observed, motion_aware):
    reference_v = np.linalg.norm(np.diff(observed[:, :2], axis=0), axis=1) / DT
    reference_yaw = (np.diff(observed[:, 4]) + np.pi) % (2 * np.pi) - np.pi
    token_v = np.linalg.norm(vocabulary[:, :2], axis=1) / DT
    token_yaw = vocabulary[:, 2]
    for time, next_pose in enumerate(observed[1:], 1):
        successors = []
        for score, trace in candidates:
            previous = trace[-1]
            relative = get_local_state_transition(previous[None, [0, 1, 4]], next_pose[None, [0, 1, 4]])
            expected = transform_box_corners_from_local_state(CORNERS, relative)[0]
            pose_error = np.linalg.norm(token_boxes - expected, axis=-1).mean(axis=-1)
            costs = pose_error.copy()
            if motion_aware:
                costs += .04 * np.abs(token_v - reference_v[time - 1])
                heading_error = (token_yaw - reference_yaw[time - 1] + np.pi) % (2 * np.pi) - np.pi
                costs += .5 * np.abs(heading_error)
                if time > 5:
                    anchor = np.linalg.norm(trace[-5][2:4])
                    delta = token_v - anchor
                    target_delta = reference_v[time - 1] - reference_v[time - 6]
                    costs += .02 * np.abs(delta - target_delta)
                if time > 10:
                    previous_delta = np.linalg.norm(trace[-5][2:4]) - np.linalg.norm(trace[-10][2:4])
                    target_delta -= reference_v[time - 6] - reference_v[time - 11]
                    costs += .02 * np.abs(delta - previous_delta - target_delta)
            top = np.argsort(costs, kind="stable")[:BEAM]
            new_states = forward_k_disks(np.broadcast_to(previous, (len(top), len(previous))),
                                         top, vocabulary, DT, np.ones(len(top)))
            successors.extend((score + costs[token], [*trace, state]) for token, state in zip(top, new_states))
        candidates = sorted(successors, key=lambda item: item[0])[:BEAM]
    return np.stack(candidates[0][1])


def forecast_from_history(history, steps):
    current = history[-1]
    angle_delta = (current[4] - history[0, 4] + np.pi) % (2 * np.pi) - np.pi
    turn = angle_delta / (DT * (len(history) - 1))
    angles = turn * DT * np.arange(steps + 1)
    u, v = current[2:4]
    speed_x = u * np.cos(angles) - v * np.sin(angles)
    speed_y = u * np.sin(angles) + v * np.cos(angles)
    velocity = np.column_stack((speed_x, speed_y))
    displacement = (velocity[:-1] + velocity[1:]) * (DT / 2)
    position = current[:2] + np.vstack((np.zeros(2), displacement.cumsum(axis=0)))
    heading = (current[4] + angles + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack((position, velocity, heading, np.tile([4.5, 1.8, 1], (steps + 1, 1))))


def run(dataset, external_catalog=None, forecast_only=False):
    if dataset == "expansion":
        catalog = external_catalog
    else:
        base = SOURCE if dataset == "confirmation" else SOURCE.parent
        catalog = base / f"av2_{dataset}.json"
    source = json.loads(catalog.read_text(encoding="utf-8"))
    cache = CACHE.with_name(f"forecast_{dataset}")
    with (HERE.parents[1] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl").open("rb") as handle:
        vocab = np.asarray(pickle.load(handle)["V"])
    token_boxes = transform_box_corners_from_vocab(CORNERS, vocab)[0]
    rows = []
    for record in source["rows"]:
        if record["results"].get("24") is None:
            continue
        scene = record["scene"]
        tracks = pd.read_parquet(cache / scene / f"scenario_{scene}.parquet")
        track = tracks.loc[tracks["track_id"].eq(record["pair"]["track_b"])].set_index("timestep")
        real = track.loc[np.arange(ORIGIN, ORIGIN + 25), STATE_COLUMNS].to_numpy()
        observed = np.column_stack((real, np.tile([4.5, 1.8, 1], (len(real), 1))))
        desired = observed
        if forecast_only:
            past = track.reindex(np.arange(ORIGIN - 5, ORIGIN + 1))
            history = past[STATE_COLUMNS].to_numpy(dtype=float)
            if not past["observed"].eq(True).all() or not np.isfinite(history).all():
                continue
            desired = forecast_from_history(history, len(real) - 1)
        traces = [compose([(0., [desired[0]])], vocab, token_boxes, desired, aware) for aware in (False, True)]
        rows.append({"scene": scene, "city": record["city"], "measures": [
            [*motion(trace[1:])[1:], np.linalg.norm(trace[1:, :2] - observed[1:, :2], axis=1).mean(),
             np.linalg.norm(trace[-1, :2] - observed[-1, :2]),
             np.linalg.norm(trace[1:, :2] - desired[1:, :2], axis=1).mean()] for trace in traces
        ]})
    data = np.array([row["measures"] for row in rows])
    delta = data[:, 1] - data[:, 0]
    draws = np.random.default_rng(47).integers(0, len(data), (10_000, len(data)))
    keys = ("accel_p95_m_s2", "jerk_p95_m_s3", "yaw_p95_rad_s", "mean_position_m", "endpoint_m",
            "error_to_desired_m")
    stats = {}
    for index, key in enumerate(keys):
        stats[key] = {"pose_beam": float(np.median(data[:, 0, index])),
                      "motion_beam": float(np.median(data[:, 1, index])),
                      "paired_median_delta": float(np.median(delta[:, index])),
                      "ci95": np.quantile(np.median(delta[draws, index], axis=1), [.025, .975]).tolist()}
    result = {"dataset": dataset, "n": len(rows), "beam": BEAM, "forecast_only": forecast_only,
              "stats": stats, "rows": rows}
    suffix = "_past_only" if forecast_only else ""
    write_json(OUTPUT / f"av2_motion_beam_{dataset}{suffix}.json", result)
    print(json.dumps({key: result[key] for key in ("dataset", "n", "stats")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("validation", "confirmation", "expansion"), default="validation")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--forecast-only", action="store_true")
    args = parser.parse_args()
    if args.dataset == "expansion" and args.catalog is None:
        parser.error("--catalog is required for expansion")
    run(args.dataset, args.catalog, args.forecast_only)
