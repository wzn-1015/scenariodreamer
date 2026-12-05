"""Compare observed driving and unmodified simulation from the same AV2 state."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_forecast_audit import ORIGIN, STATE_COLUMNS
from collision_evaluation import DT, HERE, write_json
from motion_compare import observed_prefix


SOURCE = HERE / "waymo_collision_holdout/rounds/forecast_audit/confirmation"
OUTPUT = HERE / "waymo_collision_holdout/rounds/reference_motion_audit"
CACHE = HERE.parents[1] / "datasets/argoverse2/forecast_confirmation"
HORIZONS = (10, 15, 24)
METRICS = ("speed_mean_m_s", "abs_accel_p95_m_s2", "abs_jerk_p95_m_s3", "abs_yaw_rate_p95_rad_s")


def motion(states, position_speed=False):
    if position_speed:
        speed = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1) / DT
    else:
        speed = np.linalg.norm(states[:, 2:4], axis=1)
    heading = np.diff(states[:, 4])
    yaw = np.abs((heading + np.pi) % (2 * np.pi) - np.pi) / DT
    stride = 5
    period = stride * DT
    accel = (speed[stride:] - speed[:-stride]) / period
    jerk = (accel[stride:] - accel[:-stride]) / period
    return np.array([speed.mean(), np.quantile(abs(accel), .95),
                     np.quantile(abs(jerk), .95), np.quantile(yaw, .95)])


def matched_rows():
    label = json.loads((SOURCE / "av2_confirmation.json").read_text(encoding="utf-8"))
    labels = {row["scene"]: row for row in label["rows"] if row["pair"]}
    cohort = SOURCE / "matched_sim"
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    results = []
    for case in cases:
        scene = case["source"]
        row = labels[scene]
        target = row["pair"]["track_b"]
        actor = case["candidate_vehicles"][0]["actor_index"]
        raw = pd.read_parquet(CACHE / scene / f"scenario_{scene}.parquet")
        track = raw.loc[raw["track_id"].eq(target)].set_index("timestep")
        prefix = [
            track.reindex(np.arange(ORIGIN, ORIGIN + max(HORIZONS) + 1))[STATE_COLUMNS].to_numpy(dtype=float),
        ]
        for seed in (0, 1):
            with np.load(cohort / "trajectories" / f"{scene}_{seed}_original.npz") as recording:
                np.testing.assert_allclose(recording["actors"][0, actor, :5], prefix[0][0], rtol=0, atol=1e-4)
                prefix.append(observed_prefix(recording, actor)[:, :5])
        results.append({"scene": scene, "city": row["city"],
                        "windows": {str(n): [motion(states[:n + 1]).tolist()
                                             if len(states) >= n + 1 and np.isfinite(states[:n + 1]).all()
                                             else None for states in prefix] for n in HORIZONS},
                        "position_windows": {
                            str(n): [motion(states[:n + 1], position_speed=True).tolist()
                                     if len(states) >= n + 1 and np.isfinite(states[:n + 1]).all()
                                     else None for states in prefix]
                            for n in HORIZONS if n > 10
                        }})
    return results


def summarize(rows, steps, key="windows"):
    selected = [row for row in rows if all(v is not None for v in row[key][str(steps)])]
    values = np.asarray([row[key][str(steps)] for row in selected])
    observed = values[:, 0]
    simulated = values[:, 1:].mean(axis=1)
    delta = simulated - observed
    rng = np.random.default_rng(47 + steps)
    indices = rng.integers(0, len(values), (10_000, len(values)))
    limits = np.quantile(np.median(delta[indices], axis=1), [.025, .975], axis=0).T
    cities = np.array([row["city"] for row in selected])
    leave_one_out = np.array([np.median(delta[cities != city], axis=0) for city in np.unique(cities)])
    return {
        "seconds": steps * DT, "scenes": len(values), "all_scenes": len(rows),
        "cities": dict(Counter(cities)),
        "available_per_stream": [sum(row[key][str(steps)][i] is not None for row in rows)
                                 for i in range(3)],
        "metrics": {
            name: {"real_median": float(a), "sim_median": float(b),
                   "paired_median_delta": float(c), "paired_median_delta_ci95": ci.tolist()}
            for name, a, b, c, ci in zip(METRICS, np.median(observed, axis=0),
                                         np.median(simulated, axis=0), np.median(delta, axis=0), limits)
        },
        "leave_one_city_out_range": dict(zip(METRICS, np.stack((leave_one_out.min(axis=0),
                                                               leave_one_out.max(axis=0)), axis=1).tolist())),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = matched_rows()
    summary = [summarize(rows, steps) for steps in HORIZONS]
    sensitivity = [summarize(rows, steps, "position_windows") for steps in HORIZONS if steps > 10]
    write_json(OUTPUT / "av2_motion.json", {"seeds": [0, 1], "scenes": rows, "summary": summary,
                                            "position_difference_sensitivity": sensitivity})
    for window in summary:
        print(json.dumps(window), flush=True)


if __name__ == "__main__":
    main()
