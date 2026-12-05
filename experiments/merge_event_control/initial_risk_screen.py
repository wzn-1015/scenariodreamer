"""Check whether initial map geometry can prioritize simulator runs at a fixed budget."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.stats import hypergeom

from collision_evaluation import write_json
from geometry import GATE_OFFSET, make_merge


def score_initial(case, snapshot):
    merge = make_merge(snapshot, case)
    states = snapshot["agents"][:, 0][[case["source_ego_index"], merge.actor]]
    speed = np.linalg.norm(states[:, 2:4], axis=1)
    routes = merge.ego_path, merge.actor_path
    start = np.array([path.project(state)[0][0] for state, path in zip(states, routes)])
    times = np.arange(1, 31) * 0.2
    stations = start[:, None] + speed[:, None] * times
    at_zone = ((stations + GATE_OFFSET >= -10) & (stations + GATE_OFFSET <= 15)).all(axis=0)
    for index, path in enumerate(routes):
        at_zone &= stations[index] <= path.s_end
    planar = states[:, None, :2] + states[:, None, 2:4] * times[None, :, None]
    mapped = [path.position(s) for path, s in zip(routes, stations)]
    return {
        "gate_eta_gap_s": float(abs(np.diff(-start / np.maximum(speed, 0.01))[0])),
        "planar_distance_m": float(np.where(at_zone, np.linalg.norm(planar[0] - planar[1], axis=1), 12).min()),
        "road_distance_m": float(np.where(at_zone, np.linalg.norm(mapped[0] - mapped[1], axis=1), 12).min()),
    }


def prepare(cohort, output):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    scores = []
    for case in cases:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            scores.append({"scene": case["scene"], "city": case["city"], **score_initial(case, pickle.load(handle))})
    budget = len(scores) // 2
    methods = ("gate_eta_gap_s", "planar_distance_m", "road_distance_m")
    subsets = {method: [row["scene"] for row in sorted(scores, key=lambda row: (row[method], row["scene"]))[:budget]]
               for method in methods}
    report = {"scenes": len(scores), "budget": budget, "ranking": "ascending; stable scene-name tie break",
              "primary_arm": "risk_route", "primary_method": "road_distance_m",
              "primary_outcome": "qualified_merge_collision", "seed": 9, "scores": scores, "subsets": subsets}
    if output.exists() and json.loads(output.read_text(encoding="utf-8")) != report:
        raise ValueError("Frozen prioritization changed")
    write_json(output, report)


def evaluate(screen, collision_rows, output):
    protocol = json.loads(screen.read_text(encoding="utf-8"))
    rows = json.loads(collision_rows.read_text(encoding="utf-8"))
    rank = {row["scene"]: row for row in protocol["scores"]}
    by_arm = {}
    for arm in sorted({row["arm"] for row in rows}):
        indexed = {row["scene"]: row for row in rows if row["arm"] == arm and row["seed"] == protocol["seed"]}
        if indexed.keys() != rank.keys():
            raise ValueError(f"Cohort mismatch for {arm}")
        counts = {}
        n, budget = len(indexed), protocol["budget"]
        all_events = sum(row[protocol["primary_outcome"]] for row in indexed.values())
        for method, subset in protocol["subsets"].items():
            events = sum(indexed[scene][protocol["primary_outcome"]] for scene in subset)
            counts[method] = {
                "events": events,
                "unrelated_collision": sum(indexed[scene]["unrelated_collision"] for scene in subset),
                "cities": dict(Counter(rank[scene]["city"] for scene in subset)),
                "random_at_least_as_many": float(hypergeom.sf(events - 1, n, all_events, budget)),
            }
        by_arm[arm] = {"total_eligible_events": all_events, "random_expected_events": budget * all_events / n,
                       "fixed_budget": budget, "selection": counts}
    write_json(output, by_arm)
    print(json.dumps(by_arm, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--collision-rows", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.collision_rows is None:
        prepare(args.cohort, args.screen)
    else:
        evaluate(args.screen, args.collision_rows, args.output)
