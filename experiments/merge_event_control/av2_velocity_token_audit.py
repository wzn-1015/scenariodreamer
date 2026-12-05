"""Test whether pose-equivalent tokens can encode smoother logged motion."""

import argparse
import json
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import DT, ORIGIN, OUTPUT, SOURCE, STATE_COLUMNS, motion
from av2_tokenization_audit import replay
from collision_evaluation import HERE, write_json
from utils.k_disks_helpers import (forward_k_disks, get_local_state_transition,
                                    transform_box_corners_from_local_state, transform_box_corners_from_vocab)


MAX_EXTRA_CORNER_ERROR_M = 0.03
MAX_EXTRA_HEADING_ERROR_RAD = 0.003


def encode_with_velocity(observed, vocab, heading_guard):
    corners = np.array([[[-2.25, -.9], [-2.25, .9], [2.25, .9], [2.25, -.9]]])
    token_boxes = transform_box_corners_from_vocab(corners, vocab)[0]
    token_speed = np.linalg.norm(vocab[:, :2], axis=1) / DT
    trace = [observed[0]]
    opportunities = 0
    for recorded_current, recorded_next in zip(observed[:-1], observed[1:]):
        current = trace[-1]
        local = get_local_state_transition(current[None, [0, 1, 4]], recorded_next[None, [0, 1, 4]])
        target = transform_box_corners_from_local_state(corners, local)[0]
        corner_error = np.linalg.norm(token_boxes - target, axis=-1).mean(axis=-1)
        choices = np.flatnonzero(corner_error <= corner_error.min() + MAX_EXTRA_CORNER_ERROR_M)
        if heading_guard:
            angle = np.abs((vocab[:, 2] - local[0, 2] + np.pi) % (2 * np.pi) - np.pi)
            cap = angle[np.argmin(corner_error)] + MAX_EXTRA_HEADING_ERROR_RAD
            choices = choices[angle[choices] <= cap]
        actual_speed = np.linalg.norm(recorded_next[:2] - recorded_current[:2]) / DT
        token = choices[np.argmin(np.abs(token_speed[choices] - actual_speed))]
        opportunities += int(len(choices) > 1)
        trace.append(forward_k_disks(current[None], np.array([token]), vocab, DT, np.ones(1))[0])
    return np.stack(trace), opportunities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heading-guard", action="store_true")
    args = parser.parse_args()
    dataset = "confirmation" if args.heading_guard else "validation"
    source = SOURCE / "av2_confirmation.json" if args.heading_guard else SOURCE.parent / "av2_validation.json"
    cache = HERE.parents[1] / f"datasets/argoverse2/forecast_{dataset}"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    with (HERE.parents[1] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl").open("rb") as handle:
        vocab = np.asarray(pickle.load(handle)["V"])
    rows = []
    for case in manifest["rows"]:
        if case["results"].get("24") is None:
            continue
        scene = case["scene"]
        tracks = pd.read_parquet(cache / scene / f"scenario_{scene}.parquet")
        target = tracks.loc[tracks["track_id"].eq(case["pair"]["track_b"])].set_index("timestep")
        raw = target.loc[np.arange(ORIGIN, ORIGIN + 25), STATE_COLUMNS].to_numpy(dtype=float)
        state = np.column_stack((raw, np.repeat([[4.5, 1.8, 1]], len(raw), axis=0)))
        _, baseline = replay(state, vocab)
        treatment, pool = encode_with_velocity(state, vocab, args.heading_guard)
        rows.append({"scene": scene, "city": case["city"], "nontrivial_candidate_steps": pool,
                     "values": [
                         [*motion(trace[1:])[1:],
                          np.linalg.norm(trace[1:, :2] - state[1:, :2], axis=1).mean(),
                          np.linalg.norm(trace[-1, :2] - state[-1, :2])]
                         for trace in (baseline, treatment)
                     ]})
    values = np.asarray([row["values"] for row in rows])
    delta = values[:, 1] - values[:, 0]
    picks = np.random.default_rng(47).integers(0, len(rows), (10_000, len(rows)))
    stats = {}
    for i, name in enumerate(("accel_p95_m_s2", "jerk_p95_m_s3", "yaw_p95_rad_s",
                              "mean_trajectory_error_m", "endpoint_error_m")):
        stats[name] = {
            "pose_only": float(np.median(values[:, 0, i])),
            "velocity_tiebreak": float(np.median(values[:, 1, i])),
            "paired_median_delta": float(np.median(delta[:, i])),
            "ci95": np.quantile(np.median(delta[picks, i], axis=1), [.025, .975]).tolist(),
        }
    data = {"scenes": len(rows), "dataset": dataset, "maximum_extra_corner_error_m": MAX_EXTRA_CORNER_ERROR_M,
            "maximum_extra_heading_error_rad": MAX_EXTRA_HEADING_ERROR_RAD if args.heading_guard else None,
            "stats": stats, "rows": rows}
    name = "av2_heading_guard_ablation.json" if args.heading_guard else "av2_velocity_token_ablation.json"
    write_json(OUTPUT / name, data)
    print(json.dumps({key: data[key] for key in ("scenes", "stats")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
