"""Check whether existing AV2 rollouts supply distinct training preferences."""

import argparse
from collections import Counter
import json
from pathlib import Path

from collision_evaluation import write_json
from crossing_round_report import eligible


def audit(round_dir, angular_margin):
    outcomes = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    by_key = {(Path(row["scene"]).stem, row["seed"], row["arm"]): row for row in outcomes}
    if len(by_key) != len(outcomes):
        raise ValueError("Duplicate rollout outcome")
    comparisons = []
    for path in sorted(round_dir.glob("motion_censoring_*_angular.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        yaw_index = data["features"].index("abs_yaw_rate_rad_s")
        counts = Counter()
        records = []
        for row in data["rows"]:
            identity = (Path(row["scene"]).stem, row["seed"])
            reference, candidate = (by_key[(*identity, data[arm])] for arm in ("reference", "candidate"))
            counts["pairs"] += 1
            before, after = (eligible(outcome, 8.0, 0.5) for outcome in (reference, candidate))
            if before == after:
                continue
            counts["discordant_collision"] += 1
            if any(outcome["unrelated_collision"] for outcome in (reference, candidate)):
                counts["third_party_collision"] += 1
                continue
            motion = row["error_delta"]["10"]
            if motion is None:
                counts["missing_common_first_second"] += 1
                continue
            # Orient the error difference so positive values favor the non-collision trace.
            winning_yaw_error = motion[yaw_index] if after else -motion[yaw_index]
            if winning_yaw_error > angular_margin:
                label = "opposing_preferences"
            elif winning_yaw_error < -angular_margin:
                label = "aligned_preferences"
            else:
                label = "motion_tied"
            counts[label] += 1
            records.append({"scene": identity[0], "recording": row["recording"], "seed": identity[1],
                            "collision_arm": data["candidate" if after else "reference"],
                            "collision_minus_other_yaw_error_rad_s": winning_yaw_error, "label": label})
        comparisons.append({"reference": data["reference"], "candidate": data["candidate"],
                            "counts": dict(counts), "pairs": records})
    if not comparisons:
        raise ValueError("No fixed-window comparisons with angular motion found")
    record_sets = {label: sorted({row["recording"] for comparison in comparisons
                                  for row in comparison["pairs"] if row["label"] == label})
                   for label in ("opposing_preferences", "aligned_preferences")}
    return {"angular_margin_rad_s": angular_margin, "window": "final 0.5 s of the first full second",
            "distinct_source_recordings_by_label": record_sets, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--angular-margin", type=float, default=0.02)
    args = parser.parse_args()
    if args.angular_margin < 0:
        parser.error("angular margin must be nonnegative")
    result = audit(args.round, args.angular_margin)
    write_json(args.round / "crossing_preference_audit.json", result)
    print(json.dumps({"distinct_sources": {key: len(count) for key, count in
                                          result["distinct_source_recordings_by_label"].items()},
                      "comparisons": [{key: value for key, value in item.items() if key != "pairs"}
                                      for item in result["comparisons"]]}, indent=2))
