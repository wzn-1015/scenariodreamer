"""Audit available target actions in the saved approach to new third-party contacts."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, HERE, write_json
from geometry import make_merge
from motion_compare import trajectory_directory
from third_party_action_support import count_clear
from third_party_guard import clear_of_third_parties
from third_party_warning_horizon import warns


def audit(cohort, round_dir):
    cases = {row["scene"]: row for row in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]}
    events = json.loads((round_dir / "new_third_party_intervention_window.json").read_bytes())["rows"]
    plan = json.loads((round_dir / "plan.json").read_bytes())
    seed, = plan["seeds"]
    directory = trajectory_directory(cohort, plan)
    vocab_path = HERE.parents[1] / "metadata/k_disks_vocab_384_10Hz_seed42.pkl"
    vocabulary = np.asarray(pickle.loads(vocab_path.read_bytes())["V"])
    rows = []
    for event in events:
        scene = event["scene"]
        merge = make_merge(pickle.loads((cohort / "maps" / scene).read_bytes()), cases[scene])
        with np.load(directory / f"{Path(scene).stem}_{seed}_{event['arm']}.npz") as trace:
            ego, traffic, visible = trace["ego"], trace["actors"], trace["visible"]
        target = traffic[:, merge.actor]
        other = np.arange(traffic.shape[1]) != merge.actor
        first = round(event["first_unrelated_contact_s"] / DT)
        choice = None if event["first_target_change_s"] is None else round(event["first_target_change_s"] / DT)
        for frame in range(max(1, first - 12), first):
            if not visible[frame, merge.actor]:
                continue
            obstacles = traffic[frame, other & visible[frame] & visible[frame - 1]]
            feasible, clear = count_clear(target[frame - 1], ego[frame], obstacles, vocabulary)
            station = float(merge.actor_path.project(target[frame])[0][0])
            rows.append({
                "scene": scene,
                "time_s": frame * DT,
                "lead_s": (first - frame) * DT,
                "at_first_target_action_change": frame == choice,
                "past_spatial_cutoff": station > 3,
                "target_station_m": station,
                "target_sampled_warning_0_6": not bool(clear_of_third_parties(target[frame:frame + 1], obstacles)[0]),
                "target_continuous_warning_0_6": warns(target[frame], obstacles, .6),
                "target_continuous_warning_1_2": warns(target[frame], obstacles, 1.2),
                "ego_continuous_warning_0_6": warns(ego[frame], obstacles, .6),
                "feasible_count": feasible,
                "feasible_clear_count": clear,
            })
    return {"scope": "Full 384-token vocabulary with realized other vehicles' next states. Feasible options do not establish model top-32 support. The target's action cannot directly change ego-to-third-party contacts on the same timestamp.",
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    evidence = audit(args.cohort, args.round)
    write_json(args.round / "new_third_party_action_support.json", evidence)
    print(f"Audited {len(evidence['rows'])} saved states")
