"""Measure relative position forecast errors on unmodified traffic rollouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, overlap_series, write_json
from geometry import CORRIDOR, make_merge


METHODS = ("planar_cv", "centerline_cv", "offset_cv")
HORIZONS = (6, 12, 24)


def tangent_at(route, station):
    index = np.clip(np.searchsorted(route.s_start, station, side="right") - 1,
                    0, len(route.length) - 1)
    return route.tangent[index]


def route_forecasts(route, xy, start, end):
    current_tangent = tangent_at(route, start)
    future_tangent = tangent_at(route, end)
    current_normal = current_tangent[:, ::-1] * [-1, 1]
    future_normal = future_tangent[:, ::-1] * [-1, 1]
    residual = xy - route.position(start)
    along = (residual * current_tangent).sum(axis=1)
    lateral = (residual * current_normal).sum(axis=1)
    center = route.position(end)
    transported = center + along[:, None] * future_tangent + lateral[:, None] * future_normal
    return center, transported


def errors(merge, ego, actor, visible, steps):
    paths = (merge.ego_path, merge.actor_path)
    states = (ego, actor)
    stations = []
    matched = visible.copy()
    for route, vehicle in zip(paths, states):
        station, offset, heading = route.project(vehicle)
        stations.append(station)
        matched &= (offset <= CORRIDOR) & (heading >= 0.68) & (station >= -45) & (station < 3)
    contacts = np.flatnonzero(overlap_series(ego, actor[:, None], visible[:, None]))
    stop = int(contacts[0]) if len(contacts) else len(ego)
    frames = np.arange(0, max(0, stop - steps), 5)
    missing = np.r_[0, np.cumsum(~visible)]
    frames = frames[matched[frames] & (missing[frames + steps + 1] == missing[frames])]

    duration = steps * DT
    ends = [station[frames] + duration * np.linalg.norm(vehicle[frames, 2:4], axis=1)
            for station, vehicle in zip(stations, states)]
    supported = (ends[0] <= paths[0].s_end) & (ends[1] <= paths[1].s_end)
    frames = frames[supported]
    forecasts = []
    for route, station, vehicle, end in zip(paths, stations, states, ends):
        xy = vehicle[frames, :2]
        planar = xy + duration * vehicle[frames, 2:4]
        forecasts.append(np.stack((planar, *route_forecasts(route, xy, station[frames], end[supported]))))
    truth = ego[frames + steps, :2] - actor[frames + steps, :2]
    return np.linalg.norm(forecasts[0] - forecasts[1] - truth, axis=2).T


def summarize(rows):
    scene_means = np.asarray([row["means_m"] for row in rows])
    by_shard = defaultdict(list)
    for row, means in zip(rows, scene_means):
        by_shard[row["shard"]].append(means)
    totals = np.asarray([np.sum(values, axis=0) for values in by_shard.values()])
    sizes = np.asarray([len(values) for values in by_shard.values()])
    draws = np.random.default_rng(47).integers(len(sizes), size=(10000, len(sizes)))
    samples = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1, keepdims=True)
    comparisons = {}
    for left, right in ((1, 0), (2, 1), (2, 0)):
        difference = scene_means[:, left] - scene_means[:, right]
        interval = np.quantile(samples[:, left] - samples[:, right], [0.025, 0.975])
        comparisons[f"{METHODS[left]}_minus_{METHODS[right]}"] = {
            "delta_m": float(difference.mean()), "shard_ci95_m": interval.tolist(),
            "scenes_improved": int((difference < 0).sum()),
        }
    return {"scenes": len(rows), "shards": len(sizes), "windows": sum(row["windows"] for row in rows),
            "mean_errors_m": dict(zip(METHODS, scene_means.mean(axis=0).tolist())), "comparisons": comparisons}


def run(cohort, seed, policy, output):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    trajectories = cohort / ("trajectories_rl" if policy == "rl" else "trajectories")
    by_horizon = {steps: [] for steps in HORIZONS}
    for case in manifest["scenes"]:
        scene = case["scene"]
        with (cohort / "maps" / scene).open("rb") as handle:
            merge = make_merge(pickle.load(handle), case)
        with np.load(trajectories / f"{Path(scene).stem}_{seed}_original.npz") as record:
            ego, actor = record["ego"], record["actors"][:, merge.actor]
            visible = record["visible"][:, merge.actor]
            for steps in HORIZONS:
                scores = errors(merge, ego, actor, visible, steps)
                row = {"scene": scene, "shard": case["source"].split("_")[0], "windows": len(scores),
                       "means_m": scores.mean(axis=0).tolist() if len(scores) else None}
                by_horizon[steps].append(row)
    summary = []
    for steps, rows in by_horizon.items():
        observed = [row for row in rows if row["windows"]]
        summary.append({"horizon_s": round(DT * steps, 1), "total_scenes": len(rows), "rows": rows,
                        "summary": summarize(observed) if observed else None})
    write_json(output, {"cohort": cohort.name, "seed": seed, "policy": policy, "results": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policy", choices=("idm", "rl"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.seed, args.policy, args.output)
