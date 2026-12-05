"""Describe the approach speeds of qualified contacts on saved paired replays."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from crossing_round_report import eligible
from geometry import GATE_OFFSET, make_merge
from motion_compare import trajectory_directory


def angle_separation(first, second):
    return float(np.degrees(abs((first - second + np.pi) % (2 * np.pi) - np.pi)))


def route_angle(merge):
    station = np.array([-GATE_OFFSET - .5, -GATE_OFFSET + .5])
    heading = []
    for path in (merge.ego_path, merge.actor_path):
        x, y = np.diff(path.position(station), axis=0)[0]
        if np.hypot(x, y) < 1e-8:
            raise ValueError("The crossing route has no centerline direction at the intersection")
        heading.append(np.arctan2(y, x))
    return angle_separation(*heading)


def nearby_recorded_heading(state, history):
    distances = np.linalg.norm(history[:, :2] - state[:2], axis=1)
    if len(distances):
        closest = int(distances.argmin())
        if distances[closest] <= 2.5:
            return history[closest, 4]
    return None


def approach(ego, target, event_time, map_angle, observed):
    contact = round(event_time / DT)
    if not 0 < contact < len(ego) or len(ego) != len(target) or not np.isclose(contact * DT, event_time):
        raise ValueError("The evaluated contact time is absent from the recorded trajectory")
    frame = contact - 1
    ego_velocity = ego[frame, 2:4]
    target_velocity = target[frame, 2:4]
    separation = angle_separation(ego[frame, 4], target[frame, 4])
    headings = [nearby_recorded_heading(state, history)
                for state, history in zip((ego[frame], target[frame]), observed, strict=True)]
    recorded_angle = angle_separation(*headings) if all(angle is not None for angle in headings) else None
    if not np.isfinite([*ego_velocity, *target_velocity, separation]).all():
        raise ValueError("The precontact approach state is nonfinite")
    return {"ego_speed_m_s": float(np.linalg.norm(ego_velocity)),
            "target_speed_m_s": float(np.linalg.norm(target_velocity)),
            "relative_speed_m_s": float(np.linalg.norm(ego_velocity - target_velocity)),
            "heading_separation_deg": separation, "crossing_centerline_separation_deg": map_angle,
            "heading_separation_error_deg": abs(separation - map_angle),
            "recorded_local_heading_separation_deg": recorded_angle,
            "recorded_local_heading_separation_error_deg": abs(separation - recorded_angle)
            if recorded_angle is not None else None}


def summarize(values):
    summary = {"contacts": len(values)}
    if values:
        summary["quantiles_25_50_75"] = {}
        for metric in values[0]:
            measured = [row[metric] for row in values if row[metric] is not None]
            if measured:
                summary["quantiles_25_50_75"][metric] = np.quantile(measured, [.25, .50, .75]).tolist()
        summary["contacts_with_nearby_recorded_headings"] = sum(
            row["recorded_local_heading_separation_deg"] is not None for row in values)
        summary["body_angles_between_25_and_155_deg"] = sum(
            25 <= row["heading_separation_deg"] <= 155 for row in values)
    return summary


def audit(cohort, round_dir, reference):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    candidate = plan["arms"][-1]
    if reference not in plan["arms"][:-1]:
        raise ValueError("Select a distinct reference from the frozen arms")
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    cases = {case["scene"]: case for case in cases if case.get("candidate_vehicles")}
    events = json.loads((round_dir / "collision_rows.json").read_bytes())
    table = {(event["scene"], event["seed"], event["arm"]): event for event in events}
    expected = {(scene, seed, arm) for scene in cases for seed in plan["seeds"] for arm in plan["arms"]}
    if not expected or len(events) != len(table) or set(table) != expected:
        raise ValueError("Expected exactly one outcome for every frozen scene, seed, and arm")
    trajectory = trajectory_directory(cohort, plan)
    rows = []
    for scene, case in cases.items():
        actor = case["candidate_vehicles"][0]["actor_index"]
        for seed in plan["seeds"]:
            stats = {}
            for arm in (reference, candidate):
                event = table[scene, seed, arm]
                if eligible(event, 8.0, .5):
                    if not stats:
                        with (cohort / "maps" / scene).open("rb") as handle:
                            map_angle = route_angle(make_merge(pickle.load(handle), case))
                        observed = list(map(contiguous, observed_pair(case, None, frames=81)))
                    with np.load(trajectory / f"{Path(scene).stem}_{seed}_{arm}.npz") as record:
                        stats[arm] = approach(record["ego"], record["actors"][:, actor],
                                              event["first_collision_s"], map_angle, observed)
            if stats:
                rows.append({"scene": scene, "seed": seed, "qualified_contact_approach": stats})
    values = [row["qualified_contact_approach"] for row in rows]
    result = {
        "shared_contacts": {
            arm: summarize([data[arm] for data in values if len(data) == 2])
            for arm in (reference, candidate)
        },
        "reference_only_contacts": summarize([data[reference] for data in values if set(data) == {reference}]),
        "candidate_only_contacts": summarize([data[candidate] for data in values if set(data) == {candidate}]),
    }
    return {"candidate": candidate, "reference": reference, "pairs": len(cases) * len(plan["seeds"]),
            "scope": "Velocity and heading at the final frame before qualified first contact. Relative speed is "
                     "the norm of the velocity difference. Centerline headings use a one-metre chord around "
                     "the mapped intersection. Recorded local headings are matched separately by vehicle "
                     "within 2.5 m, without requiring simultaneous observation. The body-angle category "
                     "is descriptive.",
            **result, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.reference)
    write_json(args.round / f"impact_kinematics_vs_{args.reference}.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))
