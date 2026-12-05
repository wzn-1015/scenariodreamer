"""Report the paired effect of the simulator's ego navigation assignment."""

import argparse
import json
from pathlib import Path

from av2_matched_summary import summarize, write_json


def gain_interval(errors, separation):
    if errors is None:
        return -separation, separation
    gain = errors[0] - errors[1]
    return gain, gain


def calculate_bounds(before, after, source, changed):
    recorded = {row["scene"]: row["results"]["24"]["geometry_disagreement_m"] for row in source["rows"]
                if row["results"].get("24") is not None}
    if recorded.keys() != before.keys():
        raise ValueError("Prediction bounds must share the same scenes")
    minimum, maximum = 0.0, 0.0
    for scene in changed:
        gap = recorded[scene]
        old_low, old_high = gain_interval(before[scene].get("sim_errors_m"), gap)
        new_low, new_high = gain_interval(after[scene].get("sim_errors_m"), gap)
        minimum += new_low - old_high
        maximum += new_high - old_low
    return [minimum / len(before), maximum / len(before)]


def run(original, variant, changes, output, source=None):
    before = {row["scene"]: row for row in json.loads(original.read_text(encoding="utf-8"))["rows"]}
    after = {row["scene"]: row for row in json.loads(variant.read_text(encoding="utf-8"))["rows"]}
    changed = {row["scene"] for row in json.loads(changes.read_text(encoding="utf-8")) if row["changed"]}
    if before.keys() != after.keys() or not changed <= before.keys():
        raise ValueError("Navigation variants must share the frozen cohort")
    rows, affected, new_domain = [], [], []
    for scene, previous in before.items():
        current = after[scene]
        left, right = previous.get("sim_errors_m"), current.get("sim_errors_m")
        if scene not in changed and left != right:
            raise ValueError(f"Unchanged navigation produced different outcomes for {scene}")
        row = {"scene": scene, "city": previous["city"], "changed": scene in changed}
        difference = {"scene": scene, "city": previous["city"], "changed": scene in changed}
        if left is not None and right is not None:
            row.update({"real_errors_m": left, "sim_errors_m": right})
            difference.update({"real_errors_m": current["real_errors_m"], "sim_errors_m": right})
        else:
            reason = "alternative_missing" if left is not None else "original_missing"
            if left is None and right is None:
                reason = "both_missing"
            row["excluded"] = difference["excluded"] = reason
        rows.append(row)
        new_domain.append(difference)
        if scene in changed:
            affected.append(row)
    report = {"original_to_alternative": summarize({"eligible": len(rows), "rows": rows}),
              "changed_only": summarize({"eligible": len(affected), "rows": affected}),
              "alternative_vs_recorded": summarize({"eligible": len(rows), "rows": new_domain}),
              "changed_scenes": len(changed), "rows": rows}
    if source:
        report["all_scenes_gain_change_bounds_m"] = calculate_bounds(
            before, after, json.loads(source.read_text(encoding="utf-8")), changed)
    write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("original", "variant", "changes", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    run(args.original, args.variant, args.changes, args.output, args.source)
