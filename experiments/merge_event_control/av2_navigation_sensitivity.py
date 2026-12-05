"""Build a paired replay with only the simulator ego navigation route changed."""

import argparse
import json
from pathlib import Path
import pickle
from shutil import copy2

import numpy as np

from av2_forecast_audit import CORRIDOR, DT, ORIGIN, RoadPath, STATE_COLUMNS, write_json
from av2_matched_sim import STEPS, load_scene, resample_polyline_every


def candidates(graph, start):
    layer = [(start,)]
    for _ in range(4):
        layer = [route + (lane,) for route in layer for lane in graph.successors(route[-1]) if lane not in route]
        yield from layer


def route_score(centerlines, route, states, require_support=True):
    try:
        road = RoadPath([centerlines[route[0]]], [centerlines[idx] for idx in route[1:]])
    except ValueError:
        return None
    station, lateral, heading = road.project(states)
    if require_support and station[0] + np.linalg.norm(states[0, 2:4]) * STEPS * DT > road.s_end:
        return None
    return float(np.mean(lateral[1:] + 2.5 * (1 - heading[1:])))


def matching_starts(lanes, state):
    start = lanes[:, :-1]
    delta = lanes[:, 1:] - start
    length = np.linalg.norm(delta, axis=-1)
    tangent = delta / np.maximum(length[..., None], 1e-8)
    relative = state[:2] - start
    position = np.clip((relative * tangent).sum(axis=-1), 0.0, length)
    lateral = np.linalg.norm(relative - position[..., None] * tangent, axis=-1)
    direction = tangent @ np.array([np.cos(state[4]), np.sin(state[4])])
    eligible = (lateral <= CORRIDOR) & (direction >= 0.68) & (length > 1e-7)
    return np.flatnonzero(eligible.any(axis=1)).tolist()


def choose(environment, future, allow_alternate_start=False):
    lanes = environment["lanes"]
    original = tuple(environment["route_lane_indices"])
    score = route_score(lanes, original, future, require_support=False)
    if score is None:
        return original, None, None
    best_score, best_route = score, original
    starts = matching_starts(lanes, future[0]) if allow_alternate_start else [original[0]]
    for start in starts:
        for route in candidates(environment["lane_graph"], start):
            cost = route_score(lanes, route, future)
            if cost is not None and (cost, route) < (best_score, best_route):
                best_score, best_route = cost, route
    return (best_route, score, best_score) if score - best_score >= 1.0 else (original, score, score)


def observed_states(cache, scene, track):
    tracks, _ = load_scene(cache, scene)
    frames = ORIGIN + np.arange(0, STEPS + 1, 6)
    values = tracks.loc[tracks["track_id"].eq(track)].set_index("timestep")
    return values.loc[frames, STATE_COLUMNS].to_numpy(dtype=float)


def prepare(cache, source, original, output, allow_alternate_start):
    cohort = json.loads((original / "cohort_testing.json").read_text(encoding="utf-8"))
    real = json.loads(source.read_text(encoding="utf-8"))
    pairs = {row["scene"]: row["pair"] for row in real["rows"] if row["results"].get(str(STEPS)) is not None}
    maps = output / "maps"
    trajectories = output / "trajectories"
    maps.mkdir(parents=True, exist_ok=True)
    trajectories.mkdir(exist_ok=True)
    changes = []
    for case in cohort["scenes"]:
        scene, name = case["source"], case["scene"]
        old_map = original / "maps" / name
        data = pickle.loads(old_map.read_bytes())
        states = observed_states(cache, scene, pairs[scene]["track_a"])
        previous = tuple(data["route_lane_indices"])
        next_route, before, after = choose(data, states, allow_alternate_start)
        modified = next_route != previous
        candidate = maps / name
        if modified:
            lanes = data["lanes"]
            route = resample_polyline_every(np.concatenate(lanes[list(next_route)]), every=1)
            origin = np.argmin(np.linalg.norm(route - states[0, :2], axis=1))
            data.update({"route": route[origin:], "route_lane_indices": list(next_route)})
            payload = pickle.dumps(data)
        else:
            payload = old_map.read_bytes()
            filename = f"{scene}_0_original.npz"
            if not (trajectories / filename).exists():
                copy2(original / "trajectories" / filename, trajectories / filename)
        if candidate.exists() and candidate.read_bytes() != payload:
            raise ValueError(f"Frozen sensitivity map changed for {scene}")
        if not candidate.exists():
            candidate.write_bytes(payload)
        changes.append({"scene": scene, "changed": modified, "score_before": before, "score_after": after})
    write_json(output / "cohort_testing.json", cohort)
    write_json(output / "navigation_changes.json", changes)
    print(f"{sum(row['changed'] for row in changes)}/{len(changes)} routes changed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "source", "original", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--allow-alternate-start", action="store_true")
    args = parser.parse_args()
    prepare(args.cache, args.source, args.original, args.output, args.allow_alternate_start)
