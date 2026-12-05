"""Check whether preserving lane-relative motion improves real pair forecasts."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, ORIGIN, STATE_COLUMNS
from collision_evaluation import write_json
from geometry import make_merge


HORIZONS = (4, 10, 24)


def forecasts(path, initial, time):
    speed = np.linalg.norm(initial[2:4])
    station = path.project(initial)[0][0]
    start = path.position(station)
    tangent = path.position(station + 0.25) - path.position(station - 0.25)
    tangent /= max(np.linalg.norm(tangent), 1e-6)
    future = path.position(station + speed * time)
    offset = initial[:2] - start
    velocity = initial[2:4] - speed * tangent
    tau = 0.5
    residual = np.exp(-time / tau) * (offset + (velocity + offset / tau) * time)
    return np.stack((initial[:2] + initial[2:4] * time, future, future + residual))


def observed(case, logs, interaction_source):
    if interaction_source is not None:
        key = (case["site"], case["recording"])
        if key not in logs:
            raw = pd.read_csv(interaction_source / "recorded_trackfiles" / key[0] / key[1])
            logs[key] = {str(track): group.set_index("timestamp_ms") for track, group in raw.groupby("track_id")}
        columns = ["x", "y", "vx", "vy", "psi_rad"]
        ticks = case["timestamp_ms"] + 100 * np.r_[0, HORIZONS]
        return [logs[key][str(track)].reindex(ticks)[columns].to_numpy(dtype=float) for track in case["observed_track_ids"]]
    scene = Path(case["scene"]).stem
    table = pd.read_parquet(CACHE.with_name(f"forecast_{case['dataset']}") / scene / f"scenario_{scene}.parquet")
    ticks = case.get("origin", ORIGIN) + np.r_[0, HORIZONS]
    return [table.loc[table["track_id"].eq(track)].set_index("timestep").reindex(ticks)[STATE_COLUMNS].to_numpy(dtype=float)
            for track in case["observed_track_ids"]]


def run(cohort, output, interaction_source):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    rows, cached = [], {}
    for case in manifest["scenes"]:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            merge = make_merge(pickle.load(handle), case)
        ego, target = observed(case, cached, interaction_source)
        if not np.isfinite(ego).all() or not np.isfinite(target).all():
            continue
        values = {}
        for index, steps in enumerate(HORIZONS, start=1):
            time = steps * 0.1
            a, b = forecasts(merge.ego_path, ego[0], time), forecasts(merge.actor_path, target[0], time)
            relative = np.linalg.norm((a - b) - (ego[index, :2] - target[index, :2]), axis=1)
            values[str(steps)] = relative.tolist()
        rows.append({"scene": case["scene"], "source": case["source"], "relative_error_m": values})
    stats = {}
    for horizon in HORIZONS:
        by_source = {source: np.mean([row["relative_error_m"][str(horizon)] for row in rows if row["source"] == source],
                                    axis=0) for source in sorted({row["source"] for row in rows})}
        values = np.stack(list(by_source.values()))
        draws = np.random.default_rng(47).integers(0, len(values), (10_000, len(values)))
        delta = values[:, 2] - values[:, 1]
        stats[str(horizon)] = {"scenes": len(rows), "source_groups": len(values),
                               "mean_relative_error_m": dict(zip(("planar", "road", "road_with_transition"),
                                                                 np.mean(values, axis=0).tolist())),
                               "transition_minus_road_ci95_m": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
    write_json(output, {"results": stats, "rows": rows})
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    args = parser.parse_args()
    run(args.cohort, args.output, args.interaction_source)
