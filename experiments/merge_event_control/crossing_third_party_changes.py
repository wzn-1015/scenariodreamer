"""Locate paired third-party changes and their first implicated vehicle."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, overlap_series, write_json
from crossing_round_integrity import first_divergence
from crossing_round_report import eligible
from geometry import GATE_OFFSET, make_merge
from motion_compare import trajectory_directory
from third_party_warning_horizon import warns


def inspect_contact(replay, route):
    ego, traffic, visible = (replay[name] for name in ("ego", "actors", "visible"))
    target = traffic[:, route.actor]
    third = np.arange(traffic.shape[1]) != route.actor
    recent = visible | np.concatenate((visible[:1], visible[:-1]))
    hits = {"ego": overlap_series(ego, traffic[:, third], recent[:, third]),
            "target": overlap_series(target, traffic[:, third], recent[:, route.actor, None] & recent[:, third])}
    active = np.flatnonzero(hits["ego"] | hits["target"])
    if not len(active):
        raise ValueError("A changed third-party label has no contact in the saved trajectory")
    first = int(active[0])
    roles = [role for role in hits if hits[role][first]]
    station = route.actor_path.project(target[:first + 1])[0]
    warnings = {}
    for role in roles:
        states = ego if role == "ego" else target
        windows = range(max(0, first - 12), first)
        warnings[role] = {}
        for horizon in (.6, 1.2):
            earliest = next((frame for frame in windows if warns(
                states[frame], traffic[frame, third & visible[frame]], horizon)), None)
            warnings[role][str(horizon)] = None if earliest is None else (first - earliest) * DT
    return {"first_contact_frame": first, "first_contact_s": first * DT, "roles": roles,
            "target_signed_station_m": float(station[-1] + GATE_OFFSET),
            "target_past_intervention_region": bool(station[-1] > 3), "first_warning_lead_s": warnings}


def audit(cohort, round_dir, reference):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    candidate = plan["arms"][-1]
    if reference not in plan["arms"][:-1]:
        raise ValueError("Reference must be a distinct arm in the frozen plan")
    entries = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    cases = {case["scene"]: case for case in entries if case.get("candidate_vehicles")}
    store = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_bytes())
    table = {(row["scene"], row["seed"], row["arm"]): row for row in outcomes}
    expected = {(scene, seed, arm) for scene in cases for seed in plan["seeds"] for arm in plan["arms"]}
    if not expected or len(table) != len(outcomes) or set(table) != expected:
        raise ValueError("The collision file does not cover the complete replay grid")
    rows = []
    for scene, case in cases.items():
        for seed in plan["seeds"]:
            before, after = [table[scene, seed, arm] for arm in (reference, candidate)]
            if before["unrelated_collision"] == after["unrelated_collision"]:
                continue
            direction = "added" if after["unrelated_collision"] else "removed"
            with (cohort / "maps" / scene).open("rb") as file:
                route = make_merge(pickle.load(file), case)
            stem = f"{Path(scene).stem}_{seed}"
            with (np.load(store / f"{stem}_{reference}.npz") as baseline,
                  np.load(store / f"{stem}_{candidate}.npz") as method):
                incident = inspect_contact(method if direction == "added" else baseline, route)
                divergence = first_divergence(baseline, method)
            rows.append({"scene": scene, "seed": seed, "direction": direction,
                         "first_pair_divergence_frame": divergence,
                         "qualified_before_after": [eligible(row, 8, .5) for row in (before, after)],
                         **incident})
    return {"reference": reference, "candidate": candidate, "pairs": len(cases) * len(plan["seeds"]),
            "changed_counts": dict(Counter(row["direction"] for row in rows)),
            "scope": "Same visibility rule as the primary evaluator. Forecast alerts use saved states "
                     "for the twelve steps before first contact and do not demonstrate causality.",
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.reference)
    write_json(args.round / f"third_party_changes_vs_{args.reference}.json", report)
    print(json.dumps(report["changed_counts"]))
