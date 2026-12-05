"""Estimate the motion error due to the official token vocabulary on real clips."""

import json
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, DT, ORIGIN, OUTPUT, SOURCE, STATE_COLUMNS, motion
from collision_evaluation import HERE, write_json
from utils.k_disks_helpers import forward_k_disks, inverse_k_disks


def replay(observed, vocabulary):
    """Use the real next pose as the target at each step, with or without reset."""
    teacher, recursive = [observed[0]], [observed[0]]
    for now, nxt in zip(observed[:-1], observed[1:]):
        for history, current in ((teacher, now), (recursive, recursive[-1])):
            token = inverse_k_disks(current, nxt, vocabulary)
            decoded = forward_k_disks(current[None], token, vocabulary, DT, np.ones(1))[0]
            history.append(decoded)
    return np.stack(teacher), np.stack(recursive)


def main():
    vocab_file = HERE.parents[1] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl"
    with vocab_file.open("rb") as handle:
        vocab = np.asarray(pickle.load(handle)["V"])
    # The distributed file is the same array consumed by the simulator.
    assert vocab.shape == (384, 3)
    real_report = json.loads((SOURCE / "av2_confirmation.json").read_text(encoding="utf-8"))
    pairs = {row["scene"]: row["pair"] for row in real_report["rows"] if row["pair"]}
    audit = json.loads((OUTPUT / "av2_motion.json").read_text(encoding="utf-8"))
    rows = []
    for row in audit["scenes"]:
        sims = row["position_windows"]["24"]
        if any(item is None for item in sims):
            continue
        scene = row["scene"]
        tracks = pd.read_parquet(CACHE / scene / f"scenario_{scene}.parquet")
        raw = tracks.loc[tracks["track_id"].eq(pairs[scene]["track_b"])].set_index("timestep")
        data = raw.loc[np.arange(ORIGIN, ORIGIN + 25), STATE_COLUMNS].to_numpy(dtype=float)
        state = np.column_stack((data, np.repeat([[4.5, 1.8, 1]], len(data), axis=0)))
        teacher, recursive = replay(state, vocab)
        teacher_error = np.linalg.norm(teacher[1:, :2] - state[1:, :2], axis=1)
        position_speed = state.copy()
        position_speed[1:, 2:4] = np.diff(state[:, :2], axis=0) / DT
        # Discard t=0 for each stream. Quantized velocities are displacements
        # during the same intervals as the finite-difference real velocities.
        values = [motion(stream[1:]).tolist() for stream in (position_speed, teacher, recursive)]
        values.append(np.mean(sims[1:], axis=0).tolist())
        rows.append({"scene": scene, "city": row["city"], "metrics": values,
                     "teacher_position_error_m": np.median(teacher_error).item(),
                     "recursive_endpoint_error_m": np.linalg.norm(recursive[-1, :2] - state[-1, :2]).item()})
    data = np.array([row["metrics"] for row in rows])
    methods = ("real_position_difference", "teacher_forced_tokens", "recursive_oracle_tokens", "original_simulator")
    keys = ("speed_mean_m_s", "accel_p95_m_s2", "jerk_p95_m_s3", "yaw_p95_rad_s")
    index = np.random.default_rng(47).integers(0, len(rows), (10_000, len(rows)))
    summary = {}
    for i, method in enumerate(methods):
        differences = data[:, i] - data[:, 0]
        ci = np.quantile(np.median(differences[index], axis=1), [.025, .975], axis=0).T
        summary[method] = {"medians": dict(zip(keys, np.median(data[:, i], axis=0).tolist())),
                           "difference_ci95": dict(zip(keys, ci.tolist()))}
    report = {"scenes": len(rows), "summary": summary, "rows": rows}
    write_json(OUTPUT / "av2_tokenization.json", report)
    print(json.dumps({key: report[key] for key in ("scenes", "summary")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
