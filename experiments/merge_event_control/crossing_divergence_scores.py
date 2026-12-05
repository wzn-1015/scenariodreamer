"""Re-score the first differing target motion in discordant crossing replays."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from collision_guidance import collision_cost
from crossing_filter_effect_audit import first_change
from crossing_round_report import eligible
from geometry import make_merge
from motion_compare import trajectory_directory


def audit(cohort, round_dir, baseline, candidate):
    cases = {row["scene"]: row for row in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]}
    plan = json.loads((round_dir / "plan.json").read_bytes())
    if baseline == candidate or {baseline, candidate} - set(plan["arms"]):
        raise ValueError("Choose two distinct arms from the frozen plan")
    store = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_bytes())
    events = {(row["scene"], row["seed"], row["arm"]): eligible(row, 8., .5) for row in outcomes}
    rows = []
    for scene, case in cases.items():
        for seed in plan["seeds"]:
            qualified = [events[scene, seed, arm] for arm in (baseline, candidate)]
            if qualified[0] == qualified[1]:
                continue
            route = make_merge(pickle.loads((cohort / "maps" / scene).read_bytes()), case)
            logs = []
            for arm in (baseline, candidate):
                with np.load(store / f"{Path(scene).stem}_{seed}_{arm}.npz") as record:
                    logs.append((record["ego"], record["actors"][:, route.actor], record["visible"][:, route.actor]))
            frame = first_change(logs[0][1], logs[1][1], logs[0][2], logs[1][2])
            row = {"scene": scene, "seed": seed, "qualified": qualified,
                   "time_s": frame * DT if frame is not None else None}
            if frame and all(replay[2][frame] for replay in logs):
                # Simulator.step advances the ego before predicting background actions.
                ego = logs[0][0][frame]
                row["same_ego_at_decision"] = bool(np.array_equal(ego, logs[1][0][frame]))
                if row["same_ego_at_decision"]:
                    candidates = np.stack([replay[1][frame] for replay in logs])
                    ego_station = route.ego_path.project(ego)[0][0]
                    station = route.actor_path.project(candidates)[0]
                    row["scores"] = {name: collision_cost(route, ego, ego_station, candidates, station,
                                                           np.empty((0, 8)), DT, False, mode).tolist()
                                     for name, mode in (("planar", None), ("continuous", "continuous"), ("swept", "swept"))}
            rows.append(row)
    return {"scope": "Target-only scores of two saved next poses at the first distinct motion, using the shared updated ego state. These scores exclude third-party, candidate sampling and trajectory costs.",
            "reference": baseline, "candidate": candidate, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.reference, args.candidate)
    write_json(args.round / "first_divergence_scores.json", result)
    print(json.dumps(result), flush=True)
