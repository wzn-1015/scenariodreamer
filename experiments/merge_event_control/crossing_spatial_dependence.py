"""Check whether paired effects survive grouping nearby crossing recordings."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from collision_evaluation import write_json
from crossing_paired_evidence import two_sided_sign_flip
from crossing_round_report import eligible


def grouped_effect(totals, sizes, indices):
    total = int(sum(totals))
    counts = np.asarray(sizes)
    values = np.asarray(totals)
    means = 100 * values[indices].sum(axis=1) / counts[indices].sum(axis=1)
    bounds = None if not np.any(values) else np.quantile(means, [.025, .975]).tolist()
    return {
        "recording_weighted_delta_pp": 100 * total / counts.sum().item(),
        "equal_cluster_weight_delta_pp": float(100 * np.mean(values / counts)),
        "spatial_bootstrap95_pp": bounds,
        "spatial_sign_flip_two_sided": two_sided_sign_flip([int(value) for value in values]),
        "clusters_with_nonzero_net_change": int(np.count_nonzero(values)),
    }


def audit(cohort, round_dir, roster_path):
    cases = {case["scene"]: case for case in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
             if case.get("candidate_vehicles")}
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    rows = json.loads((round_dir / "collision_rows.json").read_bytes())
    lookup = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    keys = [(scene, seed) for scene in sorted(cases) for seed in plan["seeds"]]
    expected = {(scene, seed, arm) for scene, seed in keys for arm in plan["arms"]}
    if not expected or len(rows) != len(lookup) or set(lookup) != expected:
        raise ValueError("The frozen rollout grid is incomplete")
    roster_bytes = roster_path.read_bytes()
    roster = json.loads(roster_bytes)
    groups = roster["groups"]
    group_of = {}
    for index, group in enumerate(groups):
        if not group["recordings"]:
            raise ValueError("Found an empty spatial group")
        for source in group["recordings"]:
            if source in group_of:
                raise ValueError(f"Recording appears in multiple groups: {source}")
            group_of[source] = index
    if set(group_of) != {row["source"] for row in cases.values()}:
        raise ValueError("The spatial roster must cover every evaluated recording")
    if any(groups[group_of[case["source"]]]["city"] != case["site"] for case in cases.values()):
        raise ValueError("Spatial group sites disagree with the frozen cohort")
    grouped_keys = defaultdict(list)
    for scene, seed in keys:
        grouped_keys[group_of[cases[scene]["source"]]].append((scene, seed))
    blocks = [grouped_keys[index] for index in range(len(groups))]
    sizes = [len(block) for block in blocks]
    generator = np.random.default_rng(763446)
    indices = generator.integers(len(blocks), size=(10000, len(blocks)))
    metrics = {
        "qualified_contact": lambda row: eligible(row, 8, .5),
        "third_party_contact": lambda row: row["unrelated_collision"],
        "target_corridor_departure": lambda row: row["target_left_corridor"],
    }
    candidate = plan["arms"][-1]
    comparisons = {}
    for reference in plan["arms"][:-1]:
        effects = {}
        for name, event in metrics.items():
            totals = [sum(int(event(lookup[scene, seed, candidate])) - int(event(lookup[scene, seed, reference]))
                          for scene, seed in block) for block in blocks]
            effects[name] = grouped_effect(totals, sizes, indices)
        comparisons[reference] = effects
    return {
        "scope": "Full paired sample. Nearby recordings are exchanged together in the sign-flip test and resampled together in a percentile bootstrap. The bootstrap interval is omitted if every cluster net change is zero. This is a sensitivity analysis, not a non-inferiority test.",
        "candidate": candidate,
        "spatial_radius_m": roster["radius_m"],
        "roster_sha256": hashlib.sha256(roster_bytes).hexdigest(),
        "recordings": len(group_of),
        "paired_rollouts": len(keys),
        "clusters": len(groups),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--spatial-roster", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.spatial_roster)
    write_json(args.round / "crossing_spatial_dependence.json", report)
    print(json.dumps(report))
