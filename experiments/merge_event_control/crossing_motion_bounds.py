"""Bound paired motion error under censoring, with nearby recordings resampled together."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np

from collision_evaluation import write_json


def finite(value):
    return float(value) if np.isfinite(value) else None


def summarize(values, draws):
    measured = values[np.isfinite(values)]
    best = np.where(np.isnan(values), -np.inf, values)
    worst = np.where(np.isnan(values), np.inf, values)
    # Padding preserves cluster membership while allowing different block sizes.
    sampled = np.full(draws.shape, np.nan)
    present = draws >= 0
    sampled[present] = values[draws[present]]
    sampled_worst = sampled.copy()
    sampled_worst[present & np.isnan(sampled_worst)] = np.inf
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        bootstrap_complete = np.nanmedian(sampled, axis=1)
    bootstrap_worst = np.nanmedian(sampled_worst, axis=1)
    defined = bootstrap_complete[np.isfinite(bootstrap_complete)]
    return {
        "matched_pairs": len(measured),
        "matched_median_delta": finite(np.median(measured)) if len(measured) else None,
        "matched_cluster_bootstrap_95pct_upper": finite(np.quantile(defined, .95)) if len(defined) else None,
        "matched_bootstrap_undefined_fraction": float(1 - len(defined) / len(draws)),
        "all_pairs_median_bounds": [finite(np.median(best)), finite(np.median(worst))],
        "censoring_worst_case_cluster_bootstrap_95pct_upper": finite(
            np.quantile(bootstrap_worst, .95, method="inverted_cdf")),
        "censoring_worst_case_bootstrap_unbounded_fraction": float(np.mean(np.isposinf(bootstrap_worst))),
    }


def bootstrap_indices(blocks, draws=10000):
    rng = np.random.default_rng(614035)
    width = max(map(len, blocks))
    padded = np.full((len(blocks), width), -1, dtype=int)
    for index, block in enumerate(blocks):
        padded[index, :len(block)] = block
    return padded[rng.integers(len(blocks), size=(draws, len(blocks)))].reshape(draws, -1)


def audit(motion_path, roster_path):
    motion = json.loads(motion_path.read_bytes())
    groups = json.loads(roster_path.read_bytes())["groups"]
    group_of = {}
    for i, group in enumerate(groups):
        for recording in group["recordings"]:
            if recording in group_of:
                raise ValueError(f"Duplicate spatial assignment for {recording}")
            group_of[recording] = i
    rows = motion["rows"]
    if (not rows or set(group_of) != {row["recording"] for row in rows}
            or len(rows) != len({(row["recording"], row["scene"], row["seed"]) for row in rows})):
        raise ValueError("The motion grid and spatial roster do not match")
    results = {}
    for label, subset in (("all_pairs", rows),
                          ("event_pairs", [row for row in rows if row["qualified_in_either_arm"]])):
        if not subset:
            continue
        blocks = [[] for _ in groups]
        for index, row in enumerate(subset):
            blocks[group_of[row["recording"]]].append(index)
        draws = bootstrap_indices([block for block in blocks if block])
        endpoints = {}
        for step, endpoint in motion["endpoints"].items():
            metrics = {}
            for i, name in enumerate(motion["features"]):
                values = np.array([row["error_delta"][step][i] if row["error_delta"][step] is not None else np.nan
                                   for row in subset])
                metrics[name] = summarize(values, draws)
            endpoints[step] = {"seconds": endpoint["seconds"], "metrics": metrics}
        results[label] = {"pairs": len(subset), "spatial_clusters": sum(bool(block) for block in blocks),
                          "endpoints": endpoints}
    return {"candidate": motion["candidate"], "reference": motion["reference"], "role": motion["role"],
            "speed_source": motion["speed_source"], "groups": results,
            "scope": "Missing pairs are ranked below or above all observed errors to bound the median; no post-contact physical motion is imputed. Bootstrap samples recording clusters. Null bounds are unbounded or undefined. Event pairs are selected by recorded rollout outcomes and are descriptive."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--spatial-roster", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.motion, args.spatial_roster)
    destination = args.motion.with_name(f"{args.motion.stem}_bounds.json")
    write_json(destination, result)
    print(destination)
