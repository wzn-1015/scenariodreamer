"""Compare causal heading extrapolations with the measured turn on known routes."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import observed_pair
from geometry import CORRIDOR, make_merge
from reference_motion_audit import shard_ci


HORIZONS = (1, 4)
TANGENT_HALF_SPAN_M = 1.5


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def tangent_heading(route, stations):
    forward = route.position(stations + TANGENT_HALF_SPAN_M)
    rear = route.position(stations - TANGENT_HALF_SPAN_M)
    delta = forward - rear
    return np.arctan2(delta[:, 1], delta[:, 0])


def audit(cohort, source):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    rows = []
    for case in cases:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            path = make_merge(pickle.load(handle), case).actor_path
        target = observed_pair(case, source, frames=33)[1]
        for frame in range(5, 29, 4):
            track = target[frame - 5:frame + 5]
            if not np.isfinite(track).all():
                continue
            station, lateral, alignment = path.project(track)
            if lateral[5] > CORRIDOR or alignment[5] < 0.68:
                continue
            speed = np.linalg.norm(track[5, 2:4])
            times = np.asarray(HORIZONS)
            advanced = station[5] + speed * times * DT
            if max(advanced) > path.s_end:
                continue
            heading = tangent_heading(path, np.r_[station[5], advanced])
            measured = wrap(track[5 + times, 4] - track[5, 4])
            past_turn = np.median(wrap(np.diff(track[:6, 4])))
            forecast = {"constant_heading": np.zeros(len(times)), "prior_turn": past_turn * times,
                        "map_turn": wrap(heading[1:] - heading[0])}
            rows.append({"scene": case["scene"], "source": case["source"], "frame": frame,
                         "absolute_error_rad": {key: np.abs(wrap(value - measured)).tolist()
                                                for key, value in forecast.items()}})
    by_recording = {}
    for row in rows:
        by_recording.setdefault(row["source"], []).append(row)
    if not by_recording:
        raise ValueError("No observed heading forecasts")
    methods = ("constant_heading", "prior_turn", "map_turn")
    by_method = {method: np.asarray([np.mean([r["absolute_error_rad"][method] for r in group], axis=0)
                                     for group in by_recording.values()]) for method in methods}
    comparisons = {}
    for base in methods[:-1]:
        delta = by_method["map_turn"] - by_method[base]
        comparisons[base] = {"mean_delta_rad": delta.mean(axis=0).tolist(),
                             "ci95_rad": shard_ci(delta, list(by_recording), statistic=np.mean)}
    return {"windows": len(rows), "recordings": len(by_recording), "horizons_s": [step * DT for step in HORIZONS],
            "mean_absolute_error_rad": {method: values.mean(axis=0).tolist() for method, values in by_method.items()},
            "map_turn_comparisons": comparisons, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.interaction_source)
    write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}), flush=True)
