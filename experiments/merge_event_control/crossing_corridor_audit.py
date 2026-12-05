"""Locate corridor departures without giving longer rollouts extra exposure."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import write_json
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from motion_compare import observed_prefix, trajectory_directory
from reference_motion_audit import shard_ci


def first_exit(path, track):
    station, lateral, direction = path.project(track)
    indices = np.flatnonzero((lateral > CORRIDOR) | (direction < 0.68))
    if not len(indices):
        return None
    frame = int(indices[0])
    return {"frame": frame, "time_s": frame * 0.1, "distance_along_path_m": float(station[frame] + GATE_OFFSET),
            "offset_m": float(lateral[frame]), "alignment": float(direction[frame])}


def run(cohort, round_dir):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    methods = plan["arms"]
    trajectories = trajectory_directory(cohort, plan)
    treatment = methods[-1]
    rows = []
    for case in manifest["scenes"]:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            crossing = make_merge(pickle.load(handle), case)
        for seed in plan["seeds"]:
            observed = {}
            for method in methods:
                file = f"{Path(case['scene']).stem}_{seed}_{method}.npz"
                with np.load(trajectories / file) as recording:
                    observed[method] = observed_prefix(recording, crossing.actor)
            own = {method: first_exit(crossing.actor_path, track) for method, track in observed.items()}
            shared = {}
            for method in methods[:-1]:
                n = min(len(observed[method]), len(observed[treatment]))
                shared[method] = {"common_steps": n, "reference": first_exit(crossing.actor_path, observed[method][:n]),
                                  "treatment": first_exit(crossing.actor_path, observed[treatment][:n])}
            rows.append({"scene": case["scene"], "source": case["source"], "seed": seed, "events": own,
                         "matched_events": shared})
    stats = {}
    for method in methods[:-1]:
        values = [r["matched_events"][method] for r in rows]
        differences = np.array([[int(row["treatment"] is not None) - int(row["reference"] is not None)]
                                for row in values]) * 100
        stats[method] = {
            "reference_departures": sum(row["reference"] is not None for row in values),
            "treatment_departures": sum(row["treatment"] is not None for row in values),
            "effect_pp": float(np.mean(differences)),
            "ci95_pp": shard_ci(differences, [row["source"] for row in rows], statistic=np.mean)[0],
        }
    write_json(round_dir / "crossing_corridor_audit.json", {"candidate": treatment, "matched_prefix": stats, "rows": rows})
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.round)
