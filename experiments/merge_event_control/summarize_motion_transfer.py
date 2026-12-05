"""Pool fixed comparisons by source scene, retaining per-cohort effects."""

import argparse
from collections import defaultdict
import json

import numpy as np

from collision_evaluation import HERE, write_json
from reference_motion_audit import STATS


REFERENCE = HERE / "waymo_collision_holdout/rounds/reference_motion_audit"
INPUTS = {
    "waymo_test": REFERENCE / "waymo_two_seed_audit.json",
    "waymo_validation": HERE / "waymo_validation_motion/rounds/motion_envelope_seed5/fixed_windows_audit.json",
    "av2_transfer": HERE / "av2_motion_transfer_all_pairs/rounds/seeds6_7/fixed_windows_audit.json",
    "av2_expansion": HERE / "av2_motion_transfer_expansion/rounds/seed8/fixed_windows_audit.json",
}


def contrast(rows, ref, arm):
    scenes = defaultdict(list)
    for row in rows:
        if ref not in row["outcomes"] or arm not in row["outcomes"]:
            continue
        delta = [int(row["outcomes"][arm][key]) - int(row["outcomes"][ref][key]) for key in STATS]
        scenes[row["scene"]].append((row["shard"], delta))
    shards = defaultdict(list)
    for values in scenes.values():
        shards[values[0][0]].append(np.mean([delta for _, delta in values], axis=0))
    return [np.stack(values) for values in shards.values()], set(scenes)


def summarize(groups, draws=10_000):
    rng = np.random.default_rng(47)
    rates, sizes, simulations, details, seen = [], [], [], {}, set()
    for name, (shards, scenes) in groups.items():
        if not shards:
            continue
        assert seen.isdisjoint(scenes)
        seen.update(scenes)
        totals = np.stack([data.sum(axis=0) for data in shards])
        counts = np.asarray([len(data) for data in shards])
        sample = rng.integers(0, len(shards), (draws, len(shards)))
        boot = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)[:, None]
        mean = totals.sum(axis=0) / counts.sum()
        rates.append(mean)
        sizes.append(len(scenes))
        simulations.append(boot)
        details[name] = {"scenes": len(scenes), "source_groups": len(shards),
                         "delta_pp": dict(zip(STATS, (mean * 100).tolist()))}
    values = {}
    for name, weights in (("per_scene", sizes), ("equal_cohorts", np.ones(len(sizes)))):
        mean = np.average(rates, axis=0, weights=weights) * 100
        boot = np.average(simulations, axis=0, weights=weights) * 100
        intervals = np.quantile(boot, [.025, .975], axis=0).T
        values[name] = {key: {"delta_pp": float(value), "ci95_pp": interval.tolist()}
                        for key, value, interval in zip(STATS, mean, intervals)}
    return {"inputs": details, "scenes": len(seen), "pooled": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-anchor-challenge", action="store_true")
    parser.add_argument("--include-interaction", action="store_true")
    args = parser.parse_args()
    inputs = dict(INPUTS)
    output = REFERENCE / "pooled_transfer.json"
    if args.include_anchor_challenge or args.include_interaction:
        inputs["av2_early_anchors"] = HERE / "av2_motion_transfer_anchor_challenge/rounds/seed9/fixed_windows_audit.json"
        output = REFERENCE / "pooled_transfer_with_anchors.json"
    if args.include_interaction:
        inputs["interaction_tapers"] = HERE / "interaction_taper_35m/rounds/seed10/fixed_windows_audit.json"
        output = REFERENCE / "pooled_transfer_with_interaction.json"
    datasets = {name: json.loads(path.read_text(encoding="utf-8"))["rows"] for name, path in inputs.items()}
    summary = {
        arm: summarize({name: contrast(rows, "risk_distance", arm) for name, rows in datasets.items()})
        for arm in ("risk_route", "risk_route_motion_envelope")
    }
    write_json(output, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
