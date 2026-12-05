"""Diagnose saved crossing replays without changing the frozen outcome."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, overlap_series, write_json
from crossing_round_report import eligible
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from merge_proxy_audit import footprint_distance
from motion_compare import trajectory_directory


def diagnose(route, record, scored):
    ego = record["ego"]
    actors = record["actors"]
    visible = record["visible"]
    target = actors[:, route.actor]
    present = visible[:, route.actor]
    other = np.arange(actors.shape[1]) != route.actor
    recent = visible | np.concatenate([visible[:1], visible[:-1]])
    ego_other = overlap_series(ego, actors[:, other], recent[:, other])
    target_other = overlap_series(target, actors[:, other], recent[:, route.actor, None] & recent[:, other])
    unrelated = ego_other | target_other
    s_ego, offset_ego, heading_ego = route.ego_path.project(ego)
    s_target, offset_target, heading_target = route.actor_path.project(target)
    ego_ok = (offset_ego <= CORRIDOR) & (heading_ego >= 0.68)
    target_ok = (offset_target <= CORRIDOR) & (heading_target >= 0.68)
    in_window = (np.abs(s_ego + GATE_OFFSET) <= 8) & (np.abs(s_target + GATE_OFFSET) <= 8)
    reasons = []
    if scored["target_collision"]:
        frame = round(scored["first_collision_s"] / DT)
        conditions = {"early_contact": frame * DT < 0.5, "outside_window": not in_window[frame],
                      "ego_route_departure": not ego_ok[:frame].all(),
                      "target_route_departure": not target_ok[:frame].all(),
                      "target_visibility_gap": not present[:frame].all(),
                      "third_party_at_or_before_contact": unrelated[:frame + 1].any()}
        reasons = [name for name, failed in conditions.items() if failed]
        if bool(reasons) == eligible(scored, 8.0, 0.5):
            raise ValueError("Contact diagnosis disagrees with frozen qualification")
    else:
        reasons.append("no_pair_contact")

    # Apply the route and visibility conditions to frames strictly before a
    # possible contact. A contemporaneous third-party incident still disqualifies.
    valid_past = np.r_[True, np.logical_and.accumulate((ego_ok & target_ok & present)[:-1])]
    clean = in_window & present & valid_past & ~np.logical_or.accumulate(unrelated)
    clean[:5] = False
    if scored["target_collision"]:
        clean[frame + 1:] = False
    minimum_gap = float(footprint_distance(ego[clean], target[clean]).min()) if clean.any() else None
    return {"failed_conditions": reasons, "clean_window_frames": int(clean.sum()), "clean_min_footprint_gap_m": minimum_gap}


def audit(cohort, round_dir):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    trajectories = trajectory_directory(cohort, plan)
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    scored_rows = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    scores = {(row["scene"], row["seed"], row["arm"]): row for row in scored_rows}
    rows = []
    for case in cases:
        scene = case["scene"]
        if not case.get("candidate_vehicles"):
            continue
        with (cohort / "maps" / scene).open("rb") as handle:
            route = make_merge(pickle.load(handle), case)
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                trajectory = trajectories / f"{Path(scene).stem}_{seed}_{arm}.npz"
                with np.load(trajectory, allow_pickle=False) as record:
                    row = diagnose(route, record, scores[scene, seed, arm])
                rows.append({"scene": scene, "seed": seed, "arm": arm, **row})
    summaries = {}
    for arm in plan["arms"]:
        group = [row for row in rows if row["arm"] == arm]
        gaps = [row["clean_min_footprint_gap_m"] for row in group if row["clean_min_footprint_gap_m"] is not None]
        summaries[arm] = {"pairs": len(group), "nonexclusive_failed_conditions": dict(Counter(
            reason for row in group for reason in row["failed_conditions"])),
            "with_clean_window": len(gaps), "clean_gap_at_most_1m": sum(gap <= 1.0 for gap in gaps),
            "clean_gap_median_m": float(np.median(gaps)) if gaps else None}
    return {"summary": summaries, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--round", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "crossing_failure_audit.json", report)
    print(json.dumps(report["summary"]))
