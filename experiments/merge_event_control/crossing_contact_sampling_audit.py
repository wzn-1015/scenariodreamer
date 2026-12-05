"""Check whether interpolation between saved states changes contact detection."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, measure, overlap_series, write_json
from crossing_round_report import eligible
from geometry import make_merge
from motion_compare import trajectory_directory


def interpolation(states, factor):
    start = states[:-1, None].copy()
    change = (states[1:] - states[:-1])[:, None]
    change[..., 4] = (change[..., 4] + np.pi) % (2 * np.pi) - np.pi
    fractions = (np.arange(factor) / factor).reshape((1, factor) + (1,) * (states.ndim - 1))
    frames = start + change * fractions
    return np.concatenate((frames.reshape((-1,) + states.shape[1:]), states[-1:]))


def interpolate_visible(visible, factor):
    shape = (1,) + visible.shape[1:]
    refined = np.concatenate((np.repeat(visible[:-1] & visible[1:], factor, axis=0), np.zeros(shape, dtype=bool)))
    refined[::factor] = visible
    return refined


def interpolated_qualification(route, record, factor):
    signals = {key: interpolation(record[key], factor) for key in ("ego", "actors")}
    signals["visible"] = interpolate_visible(record["visible"], factor)
    outcome = measure(route, signals)
    # Contact eligibility needs the refined clock. The original per-frame
    # kinematic summaries are deliberately not used in this sensitivity test.
    if outcome["first_collision_s"] is not None:
        outcome["first_collision_s"] /= factor
    return bool(eligible(outcome, 8., .5)), outcome["first_collision_s"]


def first_overlap(ego, target, visible, factor):
    if factor == 1:
        observed = visible | np.r_[visible[0], visible[:-1]]
        result = overlap_series(ego, target[:, None], observed[:, None])
    else:
        observed = np.repeat(visible[:-1] & visible[1:], factor)
        observed = np.r_[observed, False]
        observed[::factor] = visible | np.r_[visible[0], visible[:-1]]
        result = overlap_series(interpolation(ego, factor), interpolation(target, factor)[:, None], observed[:, None])
    hits = np.flatnonzero(result)
    return float(hits[0] * DT / factor) if len(hits) else None


def audit(cohort, round_dir, *, check_qualification=False):
    plan = json.loads((round_dir / "plan.json").read_bytes())
    cases = {row["scene"]: row for row in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]}
    directory = trajectory_directory(cohort, plan)
    outcomes = json.loads((round_dir / "collision_rows.json").read_bytes())
    rows = []
    routes = {}
    for row in outcomes:
        scene, arm, seed = row["scene"], row["arm"], row["seed"]
        target = cases[scene]["candidate_vehicles"][0]["actor_index"]
        with np.load(directory / f"{Path(scene).stem}_{seed}_{arm}.npz") as record:
            signals = record["ego"], record["actors"][:, target], record["visible"][:, target]
            base, interpolated20, interpolated10 = (first_overlap(*signals, factor) for factor in (1, 5, 10))
            refined_eligible, refined_first = False, None
            if check_qualification and interpolated10 is not None:
                if scene not in routes:
                    with (cohort / "maps" / scene).open("rb") as handle:
                        routes[scene] = make_merge(pickle.load(handle), cases[scene])
                refined_eligible, refined_first = interpolated_qualification(routes[scene], record, 10)
        expected = row["first_collision_s"]
        if (base is None) != (expected is None) or (base is not None and not np.isclose(base, expected)):
            raise ValueError(f"Frame-level contact differs from frozen outcome: {scene}, {seed}, {arm}")
        rows.append({"scene": scene, "seed": seed, "arm": arm, "frame_contact_s": base,
                     "interpolated_20ms_s": interpolated20, "interpolated_10ms_s": interpolated10,
                     "frame_qualified": bool(eligible(row, 8., .5)),
                     "refined_qualified": refined_eligible, "refined_first_s": refined_first})
    summary = {}
    for arm in plan["arms"]:
        arm_rows = [row for row in rows if row["arm"] == arm]
        earlier = [row["frame_contact_s"] - row["interpolated_10ms_s"] for row in arm_rows
                   if row["frame_contact_s"] is not None and row["interpolated_10ms_s"] is not None]
        summary[arm] = {"pairs": len(arm_rows),
                        "frame_contacts": sum(row["frame_contact_s"] is not None for row in arm_rows),
                        "new_contacts_20ms": sum(row["frame_contact_s"] is None and row["interpolated_20ms_s"] is not None
                                                 for row in arm_rows),
                        "new_contacts_10ms": sum(row["frame_contact_s"] is None and row["interpolated_10ms_s"] is not None
                                                 for row in arm_rows),
                        "earlier_contacts_10ms": sum(delta > 1e-9 for delta in earlier),
                        "max_advance_s": max(earlier, default=0.)}
        if check_qualification:
            summary[arm].update({"frame_qualified": sum(row["frame_qualified"] for row in arm_rows),
                                 "interpolated_qualified": sum(row["refined_qualified"] for row in arm_rows),
                                 "qualified_added": sum(row["refined_qualified"] and not row["frame_qualified"] for row in arm_rows),
                                 "qualified_lost": sum(row["frame_qualified"] and not row["refined_qualified"] for row in arm_rows)})
    return {"scope": "Interpolated poses and headings. Qualification uses refined visibility, all agents and the original geometry thresholds.",
            "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-qualification", action="store_true")
    args = parser.parse_args()
    result = audit(args.cohort, args.round, check_qualification=args.check_qualification)
    write_json(args.output, result)
    print(json.dumps(result["summary"]), flush=True)
