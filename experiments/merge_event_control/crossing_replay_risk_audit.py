"""Compare target scores at identical states and executed actions in saved replays."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from sklearn.metrics import average_precision_score

from collision_evaluation import DT, write_json
from collision_guidance import collision_cost
from crossing_round_report import eligible
from geometry import make_merge
from motion_compare import observed_prefix, trajectory_directory


SCORES = {"planar": None, "continuous_center": "continuous", "swept_footprint": "swept"}


def bootstrapped_differences(rows, *, samples=2500):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["recording"], []).append(index)
    if not groups:
        return None
    groups = list(groups.values())
    labels = np.asarray([row["qualified_within_horizon"] for row in rows])
    scores = {mode: np.asarray([-row["cost"][mode] for row in rows]) for mode in SCORES}
    rng = np.random.default_rng(2806)
    changes = []
    for group in rng.integers(0, len(groups), size=(samples, len(groups))):
        sample = np.concatenate([groups[index] for index in group])
        y = labels[sample]
        if not y.any() or y.all():
            continue
        reference = average_precision_score(y, scores["planar"][sample])
        changes.append([average_precision_score(y, scores[mode][sample]) - reference
                        for mode in ("continuous_center", "swept_footprint")])
    intervals = (dict(zip(("continuous_center", "swept_footprint"),
                          np.quantile(changes, [.025, .975], axis=0).T.tolist())) if changes else None)
    return {"draws": samples, "valid_draws": len(changes), "cluster": "recording", "intervals": intervals}


def audit(cohort, round_dir, arm):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    plan = json.loads((round_dir / "plan.json").read_bytes())
    if arm not in plan["arms"]:
        raise ValueError(f"Missing reference arm {arm}")
    where = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_bytes())
    events = {(Path(row["scene"]).stem, row["seed"]): row for row in outcomes if row["arm"] == arm}
    empty = np.empty((0, 8))
    rows = []
    for case in cases:
        name = Path(case["scene"]).stem
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            route = make_merge(pickle.load(handle), case)
        for seed in plan["seeds"]:
            event = events[(name, seed)]
            first = event["first_collision_s"] if eligible(event, 8., .5) else np.inf
            with np.load(where / f"{name}_{seed}_{arm}.npz") as replay:
                observed = observed_prefix(replay, route.actor)
                for frame in range(0, len(observed) - 1, 4):
                    ego = replay["ego"][frame]
                    ego_s, ego_d, _ = (float(v[0]) for v in route.ego_path.project(ego))
                    actor_station = route.actor_path.project(observed[frame])[0][0]
                    if (actor_station > 3 or ego_s < -48 or ego_d > 3
                            or first - frame * DT < 0.3 - 1e-9):
                        continue
                    candidate = observed[frame + 1:frame + 2]
                    stations = route.actor_path.project(candidate)[0]
                    scores = {label: float(collision_cost(route, ego, ego_s, candidate, stations, empty,
                                                          DT, False, mode)[0]) for label, mode in SCORES.items()}
                    rows.append({"recording": case["source"], "seed": seed, "frame": frame,
                                 "qualified_within_horizon": first <= frame * DT + 2.7 + 1e-9, "cost": scores})
    labels = np.asarray([row["qualified_within_horizon"] for row in rows])
    aps = {mode: float(average_precision_score(labels, [-row["cost"][mode] for row in rows]))
           for mode in SCORES} if labels.any() and not labels.all() else None
    return {"arm": arm, "windows": len(rows), "positive_windows": int(labels.sum()),
            "recordings": len({row["recording"] for row in rows}),
            "positive_recordings": len({row["recording"] for row in rows if row["qualified_within_horizon"]}),
            "average_precision": aps, "delta_ap_vs_planar_ci95": bootstrapped_differences(rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.arm)
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)
