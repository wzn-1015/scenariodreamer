"""Measure whether causal short-horizon forecasts predict crossing-route exits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from av2_matched_motion_evaluation import observed_target
from collision_evaluation import write_json
from geometry import CORRIDOR, make_merge
from motion_compare import observed_prefix


def forecasts(track, path):
    # Use the present pose and the preceding yaw increment only.
    current = track[1:-4]
    previous = track[:-5]
    actual = track[5:]
    straight = current.copy()
    straight[:, :2] += current[:, 2:4] * .4
    turned = current.copy()
    angle = 4 * ((current[:, 4] - previous[:, 4] + np.pi) % (2 * np.pi) - np.pi)
    half_turn = angle / 2
    velocity = current[:, 2:4]
    sideways = np.column_stack((-velocity[:, 1], velocity[:, 0]))
    turned[:, :2] += .4 * np.sinc(half_turn[:, None] / np.pi) * (
        np.cos(half_turn[:, None]) * velocity + np.sin(half_turn[:, None]) * sideways)
    turned[:, 4] += angle
    _, offset, heading = path.project(actual)
    _, current_offset, current_heading = path.project(current)
    _, straight_offset, _ = path.project(straight)
    _, turned_offset, turned_heading = path.project(turned)
    at_risk = (current_offset <= CORRIDOR) & (current_heading >= .68)
    return (offset[at_risk] > CORRIDOR) | (heading[at_risk] < .68), {
        "linear_offset": (straight_offset > CORRIDOR)[at_risk],
        "constant_turn_offset": (turned_offset > CORRIDOR)[at_risk],
        "constant_turn_offset_and_heading": ((turned_offset > CORRIDOR) | (turned_heading < .68))[at_risk],
    }


def audit(cohort, round_dir, data, arms):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    seeds = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))["seeds"]
    rows = []
    for case in manifest["scenes"]:
        scene = Path(case["scene"]).stem
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            crossing = make_merge(pickle.load(handle), case)
        real = observed_target(case, scene, data)
        for seed in seeds:
            tracks = {"recorded": real}
            for arm in arms:
                with np.load(cohort / "trajectories" / f"{scene}_{seed}_{arm}.npz") as record:
                    tracks[arm] = observed_prefix(record, crossing.actor)
            count = min(map(len, tracks.values()))
            if count < 6:
                continue
            for arm, track in tracks.items():
                actual, predictions = forecasts(track[:count], crossing.actor_path)
                for forecast, predicted in predictions.items():
                    counts = [int(np.sum(actual & predicted)), int(np.sum(~actual & predicted)),
                              int(np.sum(actual & ~predicted)), int(np.sum(~actual & ~predicted))]
                    rows.append({"scene": scene, "source": case["source"], "seed": seed,
                                 "arm": arm, "forecast": forecast, "counts": counts})
    totals = defaultdict(lambda: defaultdict(lambda: np.zeros(4, dtype=int)))
    for row in rows:
        totals[row["arm"]][row["forecast"]] += row["counts"]
    summary = {arm: {forecast: value.tolist() for forecast, value in group.items()} for arm, group in totals.items()}
    return {"count_order": ["true_positive", "false_positive", "false_negative", "true_negative"],
            "matched_recordings_seeds": len({(row["scene"], row["seed"]) for row in rows}),
            "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.interaction_source, args.arms)
    write_json(args.round / "crossing_exit_prediction_audit.json", result)
    print(json.dumps(result["summary"], indent=2))
