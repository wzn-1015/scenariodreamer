"""Check whether observable lane ambiguity can guide the choice of forecaster."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from av2_forecast_audit import CORRIDOR, DT, ORIGIN, STATE_COLUMNS, choose_pair, summarize, write_json
from av2_matched_sim import load_scene


HORIZON = 24 * DT


def lane_stations(centerlines, state):
    matches = []
    heading = np.array([np.cos(state[4]), np.sin(state[4])])
    for lane, points in centerlines.items():
        vector = np.diff(points, axis=0)
        length = np.linalg.norm(vector, axis=1)
        tangent = vector / np.maximum(length[:, None], 1e-8)
        displacement = state[:2] - points[:-1]
        progress = np.clip((tangent * displacement).sum(axis=1), 0, length)
        signed = tangent @ heading
        distance = np.linalg.norm(displacement - progress[:, None] * tangent, axis=1)
        included = (length > 1e-7) & (signed >= 0.68) & (distance <= CORRIDOR)
        if included.any():
            score = np.where(included, distance + 2.5 * (1 - signed), np.inf)
            index = int(np.argmin(score))
            matches.append((lane, float(length[:index].sum() + progress[index])))
    return matches


def endpoints(raw_lanes, lines, state):
    speed = np.linalg.norm(state[2:4])
    stations = {lane: np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
                for lane, points in lines.items()}
    open_routes = [((lane,), distance + speed * HORIZON) for lane, distance in lane_stations(lines, state)]
    results = []
    while open_routes:
        route, distance = open_routes.pop()
        lane = route[-1]
        points = lines[lane]
        station = stations[lane]
        if distance <= station[-1]:
            results.append([np.interp(distance, station, points[:, dim]) for dim in (0, 1)])
            continue
        if len(route) > 4:
            continue
        remaining = distance - station[-1]
        for successor in raw_lanes[lane]["successors"]:
            if successor in route or successor not in lines:
                continue
            first = lines[successor][0]
            gap = np.linalg.norm(first - points[-1])
            if gap > 3.0:
                continue
            if remaining <= gap:
                results.append(points[-1] + (first - points[-1]) * remaining / gap)
            else:
                open_routes.append((route + (successor,), remaining - gap))
    return np.asarray(results, dtype=float)


def gate(cache, scene):
    tracks, lanes = load_scene(cache, scene)
    pair, roads = choose_pair(tracks, lanes)
    raw = {lane["id"]: lane for lane in lanes.values()}
    lines = {index: np.array([(point["x"], point["y"]) for point in lane["centerline"]])
             for index, lane in raw.items() if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    present = tracks.loc[tracks["timestep"].eq(ORIGIN)].set_index("track_id")
    maximum = 0.0
    for track, road in zip(pair[-2:], roads):
        state = present.loc[track, STATE_COLUMNS].to_numpy(dtype=float)
        station = road.project(state)[0][0]
        center = road.position(np.array([station + np.linalg.norm(state[2:4]) * HORIZON]))[0]
        options = endpoints(raw, lines, state)
        if not len(options):
            return "turn_rate", None
        maximum = max(maximum, float(np.linalg.norm(options - center, axis=1).max()))
    return ("turn_rate" if maximum > CORRIDOR else "centerline"), maximum


def run(cache, source, output):
    real = json.loads(source.read_text(encoding="utf-8"))
    rows = []
    for row in real["rows"]:
        decision, ambiguity = gate(cache, row["scene"])
        _, center, turn = row["means_m"]
        rows.append({**row, "means_m": [turn, center, turn if decision == "turn_rate" else center],
                     "selected": decision, "endpoint_ambiguity_m": ambiguity})
    result = summarize(rows) if rows else None
    if result:
        labels = {"planar_cv": "turn_rate_cv", "centerline_cv": "centerline_cv", "offset_cv": "route_gate"}
        result["mean_errors_m"] = {labels[name]: value for name, value in result["mean_errors_m"].items()}
        comparisons = {}
        for label, data in result["comparisons"].items():
            left, right = label.split("_minus_")
            comparisons[f"{labels[left]}_minus_{labels[right]}"] = data
        result["comparisons"] = comparisons
    write_json(output, {"source_eligible": real["primary_eligible"], "choices": dict(Counter(r["selected"] for r in rows)),
                        "result": result, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "source", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.cache, args.source, args.output)
