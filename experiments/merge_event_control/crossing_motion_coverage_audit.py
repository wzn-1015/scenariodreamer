"""Show how fixed pre-contact windows select replays in a frozen crossing grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_motion_fidelity import METRICS
from collision_evaluation import write_json
from crossing_round_report import eligible


def pair_key(row):
    return Path(row["scene"]).stem, row["seed"]


def summarize_window(rows, keys, arms, qualified, steps):
    candidate = arms[-1]
    observations = {key: rows[key]["windows"][steps] for key in keys}
    available = {arm: {key for key in keys if observations[key][arm] is not None} for arm in arms}
    complete = set.intersection(*available.values())
    with_event = {key for key in keys if any(key in qualified[arm] for arm in arms)}
    comparisons = {}
    for reference in arms[:-1]:
        matched = sorted(available[reference] & available[candidate])
        delta = np.empty((len(matched), len(METRICS)))
        for index, key in enumerate(matched):
            measured = observations[key]
            real = np.asarray(measured["real"])
            delta[index] = np.abs(measured[candidate] - real) - np.abs(measured[reference] - real)
        undefined = len(keys) - len(matched)
        effects = {}
        for name, values in zip(METRICS, delta.T):
            improved = int((values < -1e-6).sum())
            worsened = int((values > 1e-6).sum())
            contrast = improved - worsened
            effects[name] = {
                "matched_median_error_change": float(np.median(values)) if len(values) else None,
                "improved": improved, "worsened": worsened, "tied": len(matched) - improved - worsened,
                "net_improvement_pp_extreme_missing_assignments": [
                    100 * (contrast - undefined) / len(keys), 100 * (contrast + undefined) / len(keys),
                ],
            }
        comparisons[reference] = {
            "matched": len(matched),
            "qualified_in_either_arm": len(qualified[reference] | qualified[candidate]),
            "matched_qualified_in_either_arm": len(set(matched) & (qualified[reference] | qualified[candidate])),
            "only_reference": len(available[reference] - available[candidate]),
            "only_candidate": len(available[candidate] - available[reference]),
            "error_comparisons": effects,
        }
    return {
        "fixed_window_s": int(steps) / 10, "recording_seed_pairs": len(keys),
        "qualified_in_any_arm": len(with_event),
        "available_by_arm": {arm: len(selected) for arm, selected in available.items()},
        "available_with_qualified_in_same_arm": {arm: len(selected & qualified[arm])
                                                 for arm, selected in available.items()},
        "qualified_by_arm": {arm: len(events) for arm, events in qualified.items()},
        "all_arm_coverage": len(complete),
        "all_arm_coverage_with_qualified_in_any_arm": len(complete & with_event),
        "all_arm_coverage_without_qualified_in_any_arm": len(complete - with_event),
        "comparisons": comparisons,
    }


def audit(round_dir, candidate=None):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    arms = plan["arms"]
    if candidate is not None:
        if candidate not in arms:
            raise ValueError(f"{candidate} is absent from the frozen arms")
        arms = [arm for arm in arms if arm != candidate] + [candidate]
    pairs = json.loads((round_dir / "matched_real_motion.json").read_text(encoding="utf-8"))["rows"]
    outcomes = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    by_key = {pair_key(row): row for row in pairs}
    expected = {(scene, seed, arm) for scene, seed in by_key for arm in arms}
    event_keys = {(*pair_key(row), row["arm"]) for row in outcomes}
    if not pairs or len(by_key) != len(pairs) or len(outcomes) != len(event_keys) or expected != event_keys:
        raise ValueError("Fixed-window rows and collision outcomes must share one complete frozen grid")
    qualified = {arm: {pair_key(row) for row in outcomes if row["arm"] == arm and eligible(row, 8.0, 0.5)}
                 for arm in arms}
    return {"candidate": arms[-1],
            "windows": {steps: summarize_window(by_key, set(by_key), arms, qualified, steps)
                        for steps in pairs[0]["windows"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--candidate")
    args = parser.parse_args()
    result = audit(args.round, args.candidate)
    suffix = f"_{args.candidate}" if args.candidate else ""
    write_json(args.round / f"motion_window_coverage{suffix}.json", result)
    print(json.dumps({steps: {key: value for key, value in row.items() if key != "comparisons"}
                      for steps, row in result["windows"].items()}))
