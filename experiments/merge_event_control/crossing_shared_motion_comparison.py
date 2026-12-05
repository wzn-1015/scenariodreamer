"""Compare fixed-window motion errors on the same eligible recordings across arms."""

import argparse
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json


def compare(reports):
    fields = ("reference", "features", "role", "speed_source", "window")
    reference_report = reports[0]
    candidates = [report["candidate"] for report in reports]
    if len(set(candidates)) != len(candidates) or len(candidates) < 2:
        raise ValueError("Provide two or more distinct candidate reports")

    tables = {}
    times = {step: value["seconds"] for step, value in reference_report["endpoints"].items()}
    for report in reports:
        if any(report[field] != reference_report[field] for field in fields):
            raise ValueError("All reports must use the same reference, role and motion definitions")
        if {step: value["seconds"] for step, value in report["endpoints"].items()} != times:
            raise ValueError("Fixed window endpoints differ between reports")
        rows = report["rows"]
        table = {(row["scene"], row["seed"], row["recording"]): row for row in rows}
        if not table or len(table) != len(rows):
            raise ValueError("Each report must contain one row per scene and seed")
        tables[report["candidate"]] = table

    keys = sorted(tables[candidates[0]])
    if any(set(table) != set(keys) for table in tables.values()):
        raise ValueError("The reports must cover the same registered scene and seed grid")

    def series(key, step):
        matched = [tables[arm][key] for arm in candidates]
        availability = [row["availability"][step] for row in matched]
        if any(flags[:2] != availability[0][:2] for flags in availability):
            raise ValueError(f"Shared reference availability differs for {key}, step {step}")
        reference_errors = [row["signed_speed_error_m_s"][step][0] for row in matched
                            if row["signed_speed_error_m_s"][step] is not None]
        if reference_errors and not np.allclose(reference_errors, reference_errors[0], atol=1e-8, rtol=0):
            raise ValueError(f"Shared reference speed errors differ for {key}, step {step}")
        return [row["error_delta"][step] for row in matched]

    groups = {
        "all_pairs": keys,
        "event_in_any_arm": [key for key in keys if any(
            table[key]["qualified_in_either_arm"] for table in tables.values())],
    }
    endpoints = {}
    for step in reference_report["endpoints"]:
        endpoints[step] = {}
        for label, group in groups.items():
            values = [series(key, step) for key in group]
            shared = [deltas for deltas in values if all(delta is not None for delta in deltas)]
            by_arm = {}
            if shared:
                medians = np.median(shared, axis=0)
                by_arm = {
                    name: dict(zip(reference_report["features"], deltas.tolist(), strict=True))
                    for name, deltas in zip(candidates, medians, strict=True)
                }
            endpoints[step][label] = {"pairs": len(group), "matched_in_all_arms": len(shared),
                                      "median_error_delta_vs_reference": by_arm}
    return {**{field: reference_report[field] for field in fields}, "candidates": candidates,
            "endpoints": endpoints,
            "scope": "The event subset is the union of qualified events across all arms. "
                     "Only windows available for all arms enter the median."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_bytes()) for path in args.inputs]
    result = compare(reports)
    write_json(args.output, result)
    print(json.dumps(result["endpoints"], indent=2))
