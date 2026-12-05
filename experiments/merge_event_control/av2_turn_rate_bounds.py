"""Bound matched gain against constant turn rate when simulation endpoints are missing."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_censor_bounds import bound, write_json
from av2_forecast_audit import DT, ORIGIN, STATE_COLUMNS, choose_pair
from av2_matched_sim import STEPS, load_scene
from av2_turn_rate_baseline import HISTORY_STEPS, turn_position


def separation(cache, scene):
    tracks, lanes = load_scene(cache, scene)
    pair, roads = choose_pair(tracks, lanes)
    duration = DT * STEPS
    turn, center = [], []
    for track, road in zip(pair[-2:], roads):
        selected = tracks.loc[tracks["track_id"].eq(track)].set_index("timestep")
        current = selected.loc[ORIGIN, STATE_COLUMNS].to_numpy(dtype=float)
        previous = selected.loc[ORIGIN - HISTORY_STEPS, "heading"]
        turn.append(turn_position(current, previous, duration))
        end_station = road.project(current)[0] + duration * np.linalg.norm(current[2:4])
        center.append(road.position(end_station)[0])
    return float(np.linalg.norm((turn[0] - turn[1]) - (center[0] - center[1])))


def run(cache, recorded_baseline, comparisons, output):
    rows = json.loads(recorded_baseline.read_text(encoding="utf-8"))["rows"]
    scenes = {row["scene"] for row in rows}
    source = []
    for row in rows:
        scene = row["scene"]
        _, center, turn = row["means_m"]
        distance = separation(cache, scene)
        if abs(turn - center) > distance + 1e-4:
            raise ValueError(f"Recorded predictions contradict the endpoint separation for {scene}")
        source.append({"scene": scene, "results": {"24": {"errors_m": [turn, center],
                                                           "geometry_disagreement_m": distance}}})
    sim = []
    for path in comparisons:
        result = json.loads(path.read_text(encoding="utf-8"))
        sim.append({"rows": [row for row in result["rows"] if row["scene"] in scenes]})
    write_json(output, bound({"rows": source}, sim))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("recorded_baseline", type=Path)
    parser.add_argument("comparisons", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.recorded_baseline, args.comparisons, args.output)
