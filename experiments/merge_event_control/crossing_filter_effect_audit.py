"""Locate the first trajectory change after adding the corridor filter."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_round_report import eligible
from geometry import GATE_OFFSET, make_merge
from motion_compare import trajectory_directory


def first_change(before, after, before_visible=None, after_visible=None):
    frames = min(len(before), len(after))
    changed = (before[:frames] != after[:frames]).any(axis=1)
    if before_visible is not None:
        changed |= before_visible[:frames] != after_visible[:frames]
    steps = np.flatnonzero(changed)
    return int(steps[0]) if len(steps) else None


def audit(cohort, round_dir):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    trajectories = trajectory_directory(cohort, plan)
    budget = json.loads((round_dir / "crossing_budget_audit.json").read_text(encoding="utf-8"))
    corridor = json.loads((round_dir / "crossing_corridor_audit.json").read_text(encoding="utf-8"))
    collisions = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    reference, candidate = budget["reference"], budget["candidate"]
    scene_lookup = {Path(case["scene"]).stem: case for case in cases}
    records = {(Path(row["scene"]).stem, row["seed"], row["arm"]): row for row in collisions}
    departures = {(Path(row["scene"]).stem, row["seed"]): row["events"][reference] for row in corridor["rows"]}
    rows = []
    for pair in budget["rows"]:
        scene, seed = pair["scene"], pair["seed"]
        case = scene_lookup[scene]
        actor = case["candidate_vehicles"][0]["actor_index"]
        before, after = [records[scene, seed, arm] for arm in (reference, candidate)]
        departure = departures[scene, seed]
        frames = []
        for arm in (reference, candidate):
            with np.load(trajectories / f"{scene}_{seed}_{arm}.npz", allow_pickle=False) as replay:
                frames.append((replay["ego"], replay["actors"][:, actor], replay["visible"][:, actor]))
        target_change = first_change(frames[0][1], frames[1][1], frames[0][2], frames[1][2])
        ego_change = first_change(frames[0][0], frames[1][0])
        station = None
        if target_change is not None:
            if target_change == 0 or not pair["filtered_steps"]:
                raise ValueError(f"Unexpected target change without a preceding shared initial state and filter: {scene}")
            with (cohort / "maps" / case["scene"]).open("rb") as handle:
                route = make_merge(pickle.load(handle), case)
            station = float(route.actor_path.project(frames[0][1][target_change - 1:target_change])[0][0] + GATE_OFFSET)
        results = [eligible(row, 8.0, 0.5) for row in (before, after)]
        contacts = [row["target_collision"] for row in (before, after)]
        rows.append({"scene": scene, "site": case["site"], "seed": seed, "filter_steps": pair["filtered_steps"],
                     "identical_trajectory": pair["trajectories_identical"], "first_target_difference_frame": target_change,
                     "first_ego_difference_frame": ego_change, "last_shared_target_station_m": station,
                     "baseline_departure_frame": departure["frame"] if departure is not None else None,
                     "first_contact_s_reference_candidate": [before["first_collision_s"], after["first_collision_s"]],
                     "raw_reference_candidate": contacts, "qualified_reference_candidate": results})
    categories = Counter()
    for row in rows:
        before, after = row["qualified_reference_candidate"]
        raw_before, raw_after = row["raw_reference_candidate"]
        if after and not before:
            categories["added_qualification_with_contact_in_both" if raw_before else "added_qualification_with_new_contact"] += 1
        elif before and not after:
            categories["lost_qualification_with_contact_in_both" if raw_after else "lost_qualification_with_lost_contact"] += 1
        elif not before and not after and raw_before != raw_after:
            categories["added_raw_contact_without_qualification" if raw_after else "lost_raw_contact_without_qualification"] += 1
    change_times = [row["first_target_difference_frame"] * DT for row in rows
                    if row["first_target_difference_frame"] is not None]
    return {"reference": reference, "candidate": candidate, "pairs": len(rows),
            "recordings": len({row["scene"] for row in rows}),
            "filter_triggered_pairs": sum(row["filter_steps"] > 0 for row in rows),
            "pairs_changed_trajectory": sum(not row["identical_trajectory"] for row in rows),
            "pairs_changed_target_on_shared_frames": len(change_times),
            "pairs_changed_ego_on_shared_frames": sum(row["first_ego_difference_frame"] is not None for row in rows),
            "median_first_target_difference_s": float(np.median(change_times)) if change_times else None,
            "target_changed_before_baseline_departure": sum(
                row["first_target_difference_frame"] is not None
                and row["baseline_departure_frame"] is not None
                and row["first_target_difference_frame"] < row["baseline_departure_frame"] for row in rows),
            "contact_changes": dict(categories), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round)
    write_json(args.round / "crossing_filter_effect.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))
