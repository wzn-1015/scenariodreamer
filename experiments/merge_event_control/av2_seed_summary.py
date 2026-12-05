"""Pool new simulation seeds within scenes before comparing with recorded futures."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_matched_summary import summarize, write_json


def pooled(records):
    maps = [{row["scene"]: row for row in record["rows"]} for record in records]
    if any(data.keys() != maps[0].keys() for data in maps):
        raise ValueError("Seed results must share the frozen scenes")
    rows = []
    for scene in maps[0]:
        observations = [data[scene] for data in maps]
        if any("sim_errors_m" not in row for row in observations):
            rows.append({"excluded": "missing_seed_observation"})
            continue
        original = observations[0]
        if any(row["real_errors_m"] != original["real_errors_m"] for row in observations):
            raise ValueError(f"Recorded errors changed across seeds for {scene}")
        sim_mean = np.mean([row["sim_errors_m"] for row in observations], axis=0)
        rows.append({**original, "sim_errors_m": sim_mean.tolist()})
    return summarize({"eligible": len(rows), "rows": rows})


def read(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if "summary" in record:
        record["eligible"] = record["summary"]["eligible"]
    return record


def build_report(original, new, baseline):
    records = {path.name: read(path) for path in [original, *new]}
    report = {"by_file": {name: summarize(record) for name, record in records.items()},
              "new_seeds_complete": pooled([records[path.name] for path in new]),
              "all_seeds_complete": pooled(list(records.values()))}
    if baseline == "turn_rate_cv":
        for summary in [*report["by_file"].values(), report["new_seeds_complete"], report["all_seeds_complete"]]:
            for key in ("real_error_m", "sim_error_m"):
                if key in summary:
                    summary[key][baseline] = summary[key].pop("planar_cv")
    report["baseline"] = baseline
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("new_seeds", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", choices=("planar_cv", "turn_rate_cv"), default="planar_cv")
    args = parser.parse_args()
    write_json(args.output, build_report(args.original, args.new_seeds, args.baseline))
