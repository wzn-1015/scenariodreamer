"""Measure the first target-action differences from shared simulator states."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from collision_guidance import swept_first_overlap, swept_footprint_cost
from crossing_filter_effect_audit import first_change
from crossing_round_report import eligible
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from motion_compare import trajectory_directory
from motion_prior import STRIDE, heading_deviation


def forecast_windows(route, ego, targets, *, centered=False):
    ego_station = route.ego_path.project(ego)[0][0]
    target_stations = route.actor_path.project(targets)[0]
    windows = {"current": (-15, 10), "qualified_contact": (-GATE_OFFSET - 8, -GATE_OFFSET + 8)}
    if centered:
        windows["central_contact"] = (-GATE_OFFSET - 6, -GATE_OFFSET + 6)
    return {name: swept_footprint_cost(route, ego, ego_station, targets, target_stations, DT,
                                      lower, upper, .2, 1.6).tolist()
            for name, (lower, upper) in windows.items()}


def forecast_route(route, ego, targets):
    ego_station = route.ego_path.project(ego)[0][0]
    target_stations = route.actor_path.project(targets)[0]
    contacts = swept_first_overlap(route, ego, ego_station, targets, target_stations,
                                   DT, -15., 10., .2, 1.6)
    paths = (route.ego_path, route.actor_path)
    scores = []
    for target, time in zip(targets, contacts, strict=True):
        if not np.isfinite(time):
            scores.append(None)
            continue
        times = DT * np.arange(0, int(np.ceil(time / DT)))
        errors = {}
        for name, path, state, elapsed in zip(("ego", "target"), paths, (ego, target),
                                               (times + DT, times), strict=True):
            predicted = np.repeat(state[None], len(times), axis=0)
            predicted[:, :2] += elapsed[:, None] * predicted[:, 2:4]
            _, offset, alignment = path.project(predicted)
            errors[name] = {"max_offset_m": float(offset.max()),
                            "leaves_corridor": bool(((offset > CORRIDOR) | (alignment < .68)).any())}
        scores.append({"time_from_proposed_action_s": float(time), **errors})
    return scores


def audit(cohort, round_dir, reference, *, contact_windows=False, forecast_routes=False, turn_support=False,
          centered=False):
    contact_windows = contact_windows or forecast_routes or centered
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    candidate = plan["arms"][-1]
    if reference not in plan["arms"][:-1]:
        raise ValueError("The reference must be a different registered arm")
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    store = trajectory_directory(cohort, plan)
    outcomes = {(row["scene"], row["seed"], row["arm"]): row for row in
                json.loads((round_dir / "collision_rows.json").read_bytes())}
    rows = []
    for case in cases:
        if not case["candidate_vehicles"]:
            continue
        scene = case["scene"]
        stem = Path(scene).stem
        actor = case["candidate_vehicles"][0]["actor_index"]
        for seed in plan["seeds"]:
            with (np.load(store / f"{stem}_{seed}_{reference}.npz") as before,
                  np.load(store / f"{stem}_{seed}_{candidate}.npz") as after):
                left = before["actors"][:, actor]
                right = after["actors"][:, actor]
                first = first_change(left, right)
                if first is None:
                    continue
                if first == 0:
                    raise ValueError(f"Initial target states differ for {scene}")
                shared = all(np.array_equal(before[key][:first], after[key][:first])
                             for key in ("actors", "ego", "visible"))
                heading = left[first - 1, 4]
                tangent = np.array([np.cos(heading), np.sin(heading)])
                normal = np.array([-tangent[1], tangent[0]])
                velocity_delta = right[first, 2:4] - left[first, 2:4]
                yaw_delta = (right[first, 4] - left[first, 4] + np.pi) % (2 * np.pi) - np.pi
                gaps = None
                route_scores = None
                turn_residuals = None
                if turn_support and shared and first > STRIDE:
                    history = left[first - STRIDE - 1:first]
                    if before["visible"][first - STRIDE - 1:first, actor].all():
                        proposed = np.array([left[first, 4], right[first, 4]])
                        turn_residuals = (0.3 * heading_deviation(proposed, history, DT)).tolist()
                if contact_windows and shared:
                    with (cohort / "maps" / scene).open("rb") as handle:
                        route = make_merge(pickle.load(handle), case)
                    initial_ego = before["ego"][first - 1]
                    next_targets = np.stack((left[first], right[first]))
                    gaps = forecast_windows(route, initial_ego, next_targets, centered=centered)
                    if forecast_routes:
                        route_scores = forecast_route(route, initial_ego, next_targets)
            base = outcomes[scene, seed, reference]
            guided = outcomes[scene, seed, candidate]
            rows.append({
                "scene": scene,
                "seed": seed,
                "first_target_change_s": first * DT,
                "shared_simulator_prefix": shared,
                "speed_difference_m_s": float(np.linalg.norm(right[first, 2:4]) - np.linalg.norm(left[first, 2:4])),
                "forward_velocity_difference_m_s": float(velocity_delta @ tangent),
                "lateral_velocity_difference_m_s": float(velocity_delta @ normal),
                "yaw_difference_rad": float(yaw_delta),
                "qualified_delta": int(eligible(guided, 8, .5)) - int(eligible(base, 8, .5)),
                "third_party_delta": int(guided["unrelated_collision"]) - int(base["unrelated_collision"]),
            })
            if contact_windows:
                rows[-1]["forecast_gap_m_reference_candidate"] = gaps
            if forecast_routes:
                rows[-1]["forecast_route_reference_candidate"] = route_scores
            if turn_support:
                rows[-1]["causal_heading_residual_rad_s_reference_candidate"] = turn_residuals
    shared_rows = [row for row in rows if row["shared_simulator_prefix"]]
    metrics = ("speed_difference_m_s", "forward_velocity_difference_m_s",
               "lateral_velocity_difference_m_s", "yaw_difference_rad")
    grouped = {}
    for label, selected in (("qualified_gain", [row for row in shared_rows if row["qualified_delta"] == 1]),
                            ("qualified_loss", [row for row in shared_rows if row["qualified_delta"] == -1]),
                            ("no_qualified_change", [row for row in shared_rows if row["qualified_delta"] == 0])):
        grouped[label] = {"count": len(selected), "median_abs": {
            name: float(np.median([abs(row[name]) for row in selected])) for name in metrics} if selected else {}}
        if contact_windows:
            forecasts = [row["forecast_gap_m_reference_candidate"] for row in selected]
            broad_only = [f for f in forecasts if f["current"][0] > 0 and f["current"][1] == 0]
            grouped[label]["broad_novel_contacts"] = len(broad_only)
            grouped[label]["novel_contacts_retained_in_qualified_window"] = sum(
                f["qualified_contact"][0] > 0 and f["qualified_contact"][1] == 0 for f in broad_only)
            if centered:
                grouped[label]["novel_contacts_retained_in_central_window"] = sum(
                    f["central_contact"][0] > 0 and f["central_contact"][1] == 0 for f in broad_only)
        if forecast_routes:
            viable = [row["forecast_route_reference_candidate"][1] for row in selected
                      if row["forecast_route_reference_candidate"][1] is not None]
            grouped[label]["candidate_action_predicted_contact"] = len(viable)
            grouped[label]["predicted_contact_before_departure"] = sum(
                not f["target"]["leaves_corridor"] and not f["ego"]["leaves_corridor"] for f in viable)
        if turn_support:
            residuals = [row["causal_heading_residual_rad_s_reference_candidate"] for row in selected
                         if row["causal_heading_residual_rad_s_reference_candidate"] is not None]
            grouped[label]["comparable_heading_histories"] = len(residuals)
            grouped[label]["candidate_within_excess_heading_residual_rad_s"] = {
                str(tolerance): sum(after <= before + tolerance for before, after in residuals)
                for tolerance in (.0, .15, .3, .6)
            }
    return {"reference": reference, "candidate": candidate, "changed_pairs": len(rows),
            "shared_prefix_pairs": len(shared_rows), "groups": grouped,
            "shared_third_party_changes": dict(Counter(str(row["third_party_delta"]) for row in shared_rows)),
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", default="risk_distance_corridor_lookahead")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--contact-windows", action="store_true")
    mode.add_argument("--forecast-routes", action="store_true")
    mode.add_argument("--turn-support", action="store_true")
    mode.add_argument("--centered-opportunity", action="store_true")
    args = parser.parse_args()
    contact_windows = args.contact_windows or args.forecast_routes or args.centered_opportunity
    report = audit(args.cohort, args.round, args.reference, contact_windows=contact_windows,
                   forecast_routes=args.forecast_routes, turn_support=args.turn_support,
                   centered=args.centered_opportunity)
    name = "first_action_motion.json"
    if args.turn_support:
        name = "first_action_turn_support.json"
        report["scope"] = ("Causal heading forecast from the last five shared visible transitions. "
                           "Retention is evaluated only on executed first actions, without considering replacements.")
    if contact_windows:
        name = "first_action_forecast_route.json" if args.forecast_routes else "first_action_contact_windows.json"
        if args.centered_opportunity:
            name = "first_action_centered_opportunities.json"
        report["forecast_scope"] = ("Computed on the realized first differing actions from a common state. "
                                    "It excludes later divergences and unevaluated alternatives.")
    write_json(args.round / name, report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))
