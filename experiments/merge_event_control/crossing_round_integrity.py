"""Verify frozen inputs, replay coverage, and startup-only intervention invariants."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from collision_evaluation import BINARY_METRICS, write_json
from crossing_round_report import eligible
from motion_compare import trajectory_directory


HERE = Path(__file__).resolve().parent
STARTUP_PARENTS = {
    "crossing_swept_short_startup_turn_guard": "crossing_swept_short_opportunity_guard",
    "crossing_swept_qualified_window_startup_turn_guard": "crossing_swept_qualified_window_opportunity_guard",
    "crossing_swept_short_startup_turn_rank": "crossing_swept_short_opportunity_guard",
}
EARLY_STEPS = 5


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest().upper()


def verify_inputs(cohort, round_dir, hashes):
    archived = []
    for name, required in hashes.items():
        live = cohort / name if name == "cohort_testing.json" else HERE / name
        if live.is_file() and digest(live) == required.upper():
            continue
        snapshot = round_dir / (name + ".snapshot")
        if Path(name).name != name or Path(name).suffix != ".py" or not snapshot.is_file():
            raise ValueError(f"Frozen input is absent or changed: {name}")
        if digest(snapshot) != required.upper():
            raise ValueError(f"Archived source does not match the plan: {name}")
        archived.append(name)
    return sorted(archived)


def first_divergence(reference, candidate):
    reference_n = len(reference["ego"])
    candidate_n = len(candidate["ego"])
    n = min(reference_n, candidate_n)
    if n == 0:
        raise ValueError("A paired replay lacks an initial state")
    both = np.zeros(n, dtype=bool)
    for name in ("ego", "actors", "visible"):
        before = reference[name][:n]
        after = candidate[name][:n]
        if before.shape != after.shape:
            raise ValueError(f"Paired replay tensors differ in shape: {name}")
        distinct = (before != after) & ~(np.isnan(before) & np.isnan(after))
        both |= distinct.reshape(n, -1).any(axis=1)
    changed = np.flatnonzero(both)
    if not len(changed):
        return n if reference_n != candidate_n else None
    return int(changed[0])


def verify_startup_pairs(store, keys, table, candidate, parent):
    summary = {"pairs": len(keys), "different_pairs": 0, "filtered_candidates": 0, "blocked_steps": 0,
               "ranked_steps": 0, "reranked_steps": 0,
               "earliest_divergence_frame": None, "latest_first_divergence_frame": None}
    uses_ranking = candidate.endswith("_rank")
    for scene, seed in keys:
        prefix = f"{Path(scene).stem}_{seed}"
        with (np.load(store / f"{prefix}_{parent}.npz", allow_pickle=False) as before,
              np.load(store / f"{prefix}_{candidate}.npz", allow_pickle=False) as after):
            motion_change = first_divergence(before, after)
            guidance = json.loads(after["outcomes"].item())["guidance"]
        if guidance["max_k"] != 32:
            raise ValueError(f"The startup method exceeded the frozen candidate budget: {scene}")
        if uses_ranking:
            ranked = guidance["startup_turn_ranked_steps"]
            reranked = guidance["startup_turn_reranked_steps"]
            if not 0 <= reranked <= ranked <= EARLY_STEPS:
                raise ValueError(f"Invalid startup ranking counters: {scene}")
            summary["ranked_steps"] += ranked
            summary["reranked_steps"] += reranked
            intervention = reranked
        else:
            filtered = guidance["startup_turn_filtered_candidates"]
            blocked = guidance["startup_turn_blocked_steps"]
            if not 0 <= blocked <= min(EARLY_STEPS, filtered):
                raise ValueError(f"Invalid startup gate counters: {scene}")
            summary["filtered_candidates"] += filtered
            summary["blocked_steps"] += blocked
            intervention = filtered
        if motion_change is None:
            reference = table[scene, seed, parent]
            treatment = table[scene, seed, candidate]
            if eligible(reference, 8, .5) != eligible(treatment, 8, .5):
                raise ValueError(f"Identical replays have different qualified outcomes: {scene}")
            continue
        if not intervention or not 1 <= motion_change <= EARLY_STEPS:
            raise ValueError(f"First motion change did not arise within the startup scope: {scene}")
        summary["different_pairs"] += 1
        first = summary["earliest_divergence_frame"]
        last = summary["latest_first_divergence_frame"]
        summary["earliest_divergence_frame"] = motion_change if first is None else min(first, motion_change)
        summary["latest_first_divergence_frame"] = motion_change if last is None else max(last, motion_change)
    return summary


def audit(cohort, round_dir, staging_limit=None):
    plan = load(round_dir / "plan.json")
    archived = verify_inputs(cohort, round_dir, plan["hashes"])
    arms = plan["arms"]
    seeds = [plan["prior_seed"], *plan["seeds"]] if "prior_seed" in plan else plan["seeds"]
    scenes = [row["scene"] for row in load(cohort / "cohort_testing.json")["scenes"] if row.get("candidate_vehicles")]
    if not scenes or len(scenes) != len(set(scenes)) or len(arms) != len(set(arms)) or len(seeds) != len(set(seeds)):
        raise ValueError("The plan must describe a nonempty grid with unique scene, seed, and arm labels")
    if staging_limit is not None:
        if not 0 < staging_limit <= len(scenes):
            raise ValueError("The staging limit exceeds the frozen scene roster")
        scenes = scenes[:staging_limit]
        if any((round_dir / name).exists() for name in ("collision_rows.json", "collision_summary.json")):
            raise ValueError("A stage-only reference batch must not have collision evaluations")
    store = trajectory_directory(cohort, plan)
    pairs = [(scene, seed) for scene in scenes for seed in seeds]
    expected = {(scene, seed, arm) for scene, seed in pairs for arm in arms}
    missing = [f"{Path(scene).stem}_{seed}_{arm}.npz" for scene, seed, arm in expected
               if not (store / f"{Path(scene).stem}_{seed}_{arm}.npz").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} of {len(expected)} frozen replays are absent, including {sorted(missing)[0]}")
    report = {"recordings": len(scenes), "seeds": seeds, "arms": arms, "trajectory_files": len(expected),
              "input_hashes_verified": len(plan["hashes"]), "sources_verified_from_archive": archived}
    if staging_limit is not None:
        return {**report, "evaluation": "not performed"}
    rows = load(round_dir / "collision_rows.json")
    table = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    if len(rows) != len(table) or set(table) != expected:
        raise ValueError("Collision records do not match the complete frozen grid")
    summaries = load(round_dir / "collision_summary.json")
    for seed in seeds:
        singleton = [value for value in summaries if value["seeds"] == [seed]]
        if len(singleton) != 1 or singleton[0]["pairs_per_arm"] != len(scenes):
            raise ValueError(f"The simulator summary does not cover seed {seed}")
        counts = singleton[0]["counts"]
        for arm in arms:
            for metric in BINARY_METRICS:
                if counts[arm][metric] != sum(table[scene, seed, arm][metric] for scene in scenes):
                    raise ValueError(f"Stale simulator summary for {arm}, seed {seed}, metric {metric}")
    report["outcome_summary_consistent"] = True
    report["qualification_source_sha256"] = digest(HERE / "crossing_round_report.py")
    report["qualified_counts"] = {
        arm: sum(eligible(table[scene, seed, arm], 8, .5) for scene, seed in pairs) for arm in arms
    }
    candidate = arms[-1]
    if candidate in STARTUP_PARENTS:
        parent = STARTUP_PARENTS[candidate]
        if parent not in arms:
            raise ValueError("A startup study must include the unchanged parent arm")
        report["startup_invariants"] = verify_startup_pairs(store, pairs, table, candidate, parent)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--staging-limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.staging_limit)
    output = args.output
    if output is None and args.staging_limit is None:
        output = args.round / "round_integrity.json"
    if output is not None:
        write_json(output, report)
    print(json.dumps(report))
