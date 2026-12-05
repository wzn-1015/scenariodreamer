"""Replay three relative position forecasts against Argoverse 2 validation tracks."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_audit import HORIZONS, route_forecasts, summarize
from geometry import CORRIDOR, GATE_OFFSET, Path as RoadPath
from collision_evaluation import DT, write_json


ORIGIN = 49
STATE_COLUMNS = ["position_x", "position_y", "velocity_x", "velocity_y", "heading"]


def assign_lanes(states, centerlines):
    lane_ids, starts, directions, lengths, remaining = [], [], [], [], []
    for lane, points in centerlines.items():
        displacement = np.diff(points, axis=0)
        length = np.linalg.norm(displacement, axis=1)
        valid = length > 1e-7
        lane_ids.extend([lane] * int(valid.sum()))
        starts.extend(points[:-1][valid])
        directions.extend(displacement[valid] / length[valid, None])
        lengths.extend(length[valid])
        remaining.extend(np.cumsum(length[::-1])[::-1][valid])
    if not starts:
        return {}
    tangents = np.asarray(directions)
    delta = states[STATE_COLUMNS[:2]].to_numpy()[:, None, :] - np.asarray(starts)
    along = np.clip(np.einsum("npi,pi->np", delta, tangents), 0.0, lengths)
    distance = np.linalg.norm(delta - along[..., None] * tangents, axis=2)
    heading = states["heading"].to_numpy()
    cosine = np.column_stack((np.cos(heading), np.sin(heading))) @ tangents.T
    cost = distance + 2.5 * (1.0 - cosine)
    cost[(distance > CORRIDOR) | (cosine < 0.68)] = np.inf
    matches = cost.argmin(axis=1)
    return {track: (lane_ids[j], remaining[j] - along[i, j])
            for i, (track, j) in enumerate(zip(states.index, matches)) if np.isfinite(cost[i, j])}


def choose_pair(tracks, lanes):
    centerlines = {lane["id"]: np.array([(p["x"], p["y"]) for p in lane["centerline"]])
                   for lane in lanes.values() if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    outgoing = {lane["id"]: set(lane["successors"]) & centerlines.keys() for lane in lanes.values()}
    present = tracks[(tracks["timestep"] == ORIGIN) & tracks["observed"] & (tracks["object_type"] == "vehicle")]
    speed = np.linalg.norm(present[STATE_COLUMNS[2:4]], axis=1)
    present = present[(speed >= 3.0) & (speed <= 20.0)].set_index("track_id")
    matches = assign_lanes(present, centerlines)
    candidates = []
    for left, right in combinations(sorted(matches), 2):
        lane_l, distance_l = matches[left]
        lane_r, distance_r = matches[right]
        if lane_l == lane_r or max(distance_l, distance_r) > 45.0:
            continue
        for shared in sorted((outgoing[lane_l] & outgoing[lane_r]) - {lane_l, lane_r}):
            try:
                roads = [RoadPath([centerlines[lane]], [centerlines[shared]]) for lane in (lane_l, lane_r)]
            except ValueError:
                continue
            candidates.append(((max(distance_l, distance_r), lane_l, lane_r, shared, left, right), roads))
    return min(candidates, key=lambda item: item[0]) if candidates else None


def paired_errors(tracks, tracks_and_lanes, roads, steps):
    duration = DT * steps
    window = np.arange(ORIGIN, ORIGIN + steps + 1)
    forecasts, futures = [], []
    for track, road in zip(tracks_and_lanes[-2:], roads):
        states = tracks.loc[tracks["track_id"].eq(track)].set_index("timestep")
        if not np.isin(window, states.index).all():
            return None, "incomplete_track"
        current, future = states.loc[[window[0], window[-1]], STATE_COLUMNS].to_numpy()
        if not np.isfinite([current, future]).all():
            return None, "nonfinite_state"
        station, distance, heading = road.project(current)
        end = station + duration * np.linalg.norm(current[2:4])
        if distance[0] > CORRIDOR or heading[0] < 0.68:
            return None, "route_match"
        if end[0] > road.s_end:
            return None, "route_end"
        xy = current[None, :2]
        planar = xy + duration * current[None, 2:4]
        forecasts.append(np.concatenate((planar, *route_forecasts(road, xy, station, end)), axis=0))
        futures.append(future[:2])
    relative = forecasts[0] - forecasts[1]
    return {
        "errors_m": np.linalg.norm(relative - (futures[0] - futures[1]), axis=1).tolist(),
        "geometry_disagreement_m": float(np.linalg.norm(relative[1] - relative[0])),
    }, None


def validation_summary(rows):
    summary = summarize(rows)
    cities = sorted({row["city"] for row in rows})
    summary["scenes_by_city"] = {city: sum(row["city"] == city for row in rows) for city in cities}
    improvements = np.asarray([row["means_m"][0] - row["means_m"][1] for row in rows])
    groups = np.asarray([row["city"] for row in rows])
    summary["centerline_improvement_without_city_m"] = {
        city: float(improvements[groups != city].mean()) for city in cities if (groups != city).any()
    }
    disagreement = np.asarray([row["geometry_disagreement_m"] for row in rows])
    median = float(np.median(disagreement))
    low = disagreement < median
    summary["geometry_disagreement_median"] = median
    summary["centerline_improvement_by_disagreement"] = {
        label: {"scenes": int(group.sum()), "mean_m": float(improvements[group].mean())}
        for label, group in (("low", low), ("high", ~low)) if group.any()
    }
    if low.any() and (~low).any():
        rng = np.random.default_rng(47)
        resamples = [rng.choice(improvements[group], (10000, int(group.sum()))).mean(axis=1)
                     for group in (low, ~low)]
        summary["disagreement_high_minus_low_ci95_m"] = np.quantile(resamples[1] - resamples[0],
                                                                  [0.025, 0.975]).tolist()
    return summary


def run(cache, manifest, output):
    ids = json.loads(manifest.read_text(encoding="utf-8"))
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected distinct AV2 scene IDs")
    rows = []
    for scene in ids:
        folder = cache / scene
        tracks = pd.read_parquet(folder / f"scenario_{scene}.parquet")
        lanes = json.loads((folder / f"log_map_archive_{scene}.json").read_text(encoding="utf-8"))["lane_segments"]
        chosen = choose_pair(tracks, lanes)
        row = {"scene": scene, "shard": scene, "city": str(tracks["city"].iat[0]), "pair": None,
               "results": {}, "excluded": {}}
        if chosen:
            meta, roads = chosen
            row["pair"] = dict(zip(("approach_m", "lane_a", "lane_b", "shared_lane", "track_a", "track_b"), meta))
            for steps in HORIZONS:
                errors, excluded = paired_errors(tracks, meta, roads, steps)
                row["results"][str(steps)] = errors
                if excluded:
                    row["excluded"][str(steps)] = excluded
        rows.append(row)
    metrics = {}
    for steps in HORIZONS:
        eligible = []
        for row in rows:
            result = row["results"].get(str(steps))
            if result is not None:
                eligible.append({**row, "windows": 1, "means_m": result["errors_m"],
                                 "geometry_disagreement_m": result["geometry_disagreement_m"]})
        metrics[str(round(DT * steps, 1))] = validation_summary(eligible) if eligible else None
    write_json(output, {"scanned": len(ids), "paired": sum(row["pair"] is not None for row in rows),
                        "metrics": metrics, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.manifest, args.output)
