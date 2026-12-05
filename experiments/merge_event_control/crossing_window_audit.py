"""Check which recorded approaches are affected by aligning the scoring window."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import write_json
from collision_guidance import collision_cost
from crossing_recorded_route_audit import observed_pair
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from merge_proxy_audit import average_precision, footprint_distance


def observed_av2(cohort):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    if manifest["fixture"] != "AV2 transverse crossing":
        raise ValueError("The AV2 input must provide default-size snapshots and recorded tracks")
    for case in manifest["scenes"]:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            snapshot = pickle.load(handle)
        crossing = make_merge(snapshot, case)
        initial = snapshot["agents"][[case["source_ego_index"], crossing.actor], 0]
        tracks = observed_pair(case, None, frames=81)
        np.testing.assert_allclose(np.stack(tracks)[:, 0, :5], initial[:, :5], atol=1e-4, rtol=0)
        tracks = [np.column_stack((track, np.broadcast_to(size, (len(track), 2))))
                  for track, size in zip(tracks, initial[:, 5:7], strict=True)]
        for offset in range(0, 57, 4):
            ego, actor = [track[offset:offset + 25] for track in tracks]
            if not np.isfinite([ego, actor]).all():
                continue
            ego_s, ego_d, ego_heading = crossing.ego_path.project(ego)
            actor_s, actor_d, actor_heading = crossing.actor_path.project(actor)
            route = ((ego_d <= CORRIDOR) & (actor_d <= CORRIDOR) &
                     (ego_heading >= 0.68) & (actor_heading >= 0.68))
            if not route[0] or max(ego_s[0], actor_s[0]) >= -GATE_OFFSET:
                continue
            inside = route & (np.abs(ego_s + GATE_OFFSET) <= 8) & (np.abs(actor_s + GATE_OFFSET) <= 8)
            clearance = float(footprint_distance(ego[inside], actor[inside]).min()) if inside.any() else None
            yield {
                "scene": case["scene"], "source": case["source"], "offset_ms": 100 * offset, "clearance_m": clearance,
                "forecast_cost": {
                    name: float(collision_cost(crossing, ego[0], ego_s[0], actor[:1], actor_s[:1],
                                               np.empty((0, 8)), 0, False, score)[0])
                    for name, score in (("planar", None), ("planar_crossing_window", "window"))
                },
            }


def summarize(rows):
    if not rows:
        raise ValueError("No finite pre-crossing windows")
    groups = defaultdict(list)
    categories = Counter()
    affected = Counter()
    changed_rows = []
    for index, row in enumerate(rows):
        groups[row["source"]].append(index)
        clearance = row["clearance_m"]
        category = ("no_shared_route_window" if clearance is None else
                    "near_contact" if clearance <= 1.0 else "clearance_over_1m")
        categories[category] += 1
        score = row["forecast_cost"]
        change = score["planar_crossing_window"] - score["planar"]
        if change < -1e-9:
            raise ValueError("A strict subset of the forecast window decreased its minimum distance")
        if change > 1e-9:
            affected[category] += 1
            changed_rows.append({**row, "observed_category": category, "cost_increase": change})
    labels = np.asarray([row["clearance_m"] is not None and row["clearance_m"] <= 1 for row in rows])
    costs = {key: -np.asarray([row["forecast_cost"][key] for row in rows])
             for key in ("planar", "planar_crossing_window")}
    summary = {"windows": len(rows), "recordings": len(groups), "observed_categories": dict(categories),
               "changed_categories": dict(affected), "changed_rows": changed_rows,
               "recordings_with_changed_score": len({row["source"] for row in changed_rows})}
    if labels.any() and not labels.all():
        summary["average_precision"] = {key: average_precision(labels, score) for key, score in costs.items()}
        shared = np.asarray([row["clearance_m"] is not None for row in rows])
        if labels[shared].any() and not labels[shared].all():
            summary["average_precision_with_shared_recorded_window"] = {
                key: average_precision(labels[shared], score[shared]) for key, score in costs.items()
            }
        groups = list(groups.values())
        rng = np.random.default_rng(47)
        differences = []
        for draw in rng.integers(0, len(groups), size=(2500, len(groups))):
            selected = np.concatenate([groups[i] for i in draw])
            actual = labels[selected]
            if actual.any() and not actual.all():
                estimates = [average_precision(actual, score[selected]) for score in costs.values()]
                differences.append(estimates[1] - estimates[0])
        if differences:
            summary["paired_recording_bootstrap_ap_delta_ci95"] = np.quantile(differences, [.025, .975]).tolist()
        summary["paired_recording_bootstrap_valid_draws"] = len(differences)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--forecasts", type=Path, help="Existing measured-track score report")
    source.add_argument("--av2-cohort", type=Path, help="Previously analyzed AV2 recording cohort")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = (list(observed_av2(args.av2_cohort)) if args.av2_cohort else
            json.loads(args.forecasts.read_text(encoding="utf-8"))["rows"])
    report = summarize(rows)
    write_json(args.output, report)
    print(json.dumps({key: val for key, val in report.items() if key != "changed_rows"}))
