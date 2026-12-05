"""Locate excess heading changes in the matched crossing-motion windows."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from geometry import make_merge
from motion_compare import trajectory_directory
from reference_motion_audit import shard_ci


METRICS = ("yaw_rate_p95", "heading_change_cancellation_per_s",
           "abs_net_heading_change_per_s", "route_heading_error_median")


def features(path, states):
    increments = (np.diff(states[:, 4]) + np.pi) % (2 * np.pi) - np.pi
    duration = DT * len(increments)
    net_turn = abs(increments.sum())
    alignment = np.clip(path.project(states)[2], -1.0, 1.0)
    return [np.quantile(np.abs(increments), 0.95) / DT,
            max(0.0, np.abs(increments).sum() - net_turn) / duration,
            net_turn / duration, float(np.median(np.arccos(alignment)))]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(cohort, round_dir):
    matched = read_json(round_dir / "common_prefix_motion_factors_80steps.json")
    plan = read_json(round_dir / "plan.json")
    cases = {Path(row["scene"]).stem: row for row in read_json(cohort / "cohort_testing.json")["scenes"]}
    output = trajectory_directory(cohort, plan)
    arms = matched["arms"]
    rows = []
    for row in matched["rows"]:
        scene, seed, frames = row["scene"], row["seed"], row["frames"]
        case = cases[scene]
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            route = make_merge(pickle.load(handle), case)
        real = contiguous(observed_pair(case, None, frames=frames)[1])
        if len(real) != frames:
            raise ValueError(f"Recorded target trajectory does not cover the published window: {scene}")
        measured = features(route.actor_path, real)
        simulated = {}
        for arm in arms:
            with np.load(output / f"{scene}_{seed}_{arm}.npz", allow_pickle=False) as record:
                track = record["actors"][:frames, route.actor]
                if len(track) != frames:
                    raise ValueError(f"Incomplete simulation motion window: {scene}, {arm}")
                simulated[arm] = features(route.actor_path, track)
            error = abs(simulated[arm][0] - measured[0])
            np.testing.assert_allclose(error, row["errors"][arm][-1], atol=1e-8, rtol=0)
        rows.append({"scene": scene, "source": row["source"], "frames": frames,
                     "recorded": measured, "simulated": simulated})
    candidate = arms[-1]
    sources = [row["source"] for row in rows]
    actual = np.asarray([row["recorded"] for row in rows])
    comparisons = {}
    for base in arms[:-1]:
        before = np.asarray([row["simulated"][base] for row in rows]) - actual
        after = np.asarray([row["simulated"][candidate] for row in rows]) - actual
        error = np.abs(after) - np.abs(before)
        ci = shard_ci(error, sources, statistic=np.median)
        comparisons[base] = dict(zip(METRICS, (
            {"reference_signed_error_median": float(np.median(x)), "candidate_signed_error_median": float(np.median(y)),
             "paired_absolute_error_median_change": float(np.median(delta)), "ci95": limits,
             "improved": int((delta < -1e-6).sum()), "worsened": int((delta > 1e-6).sum())}
            for x, y, delta, limits in zip(before.T, after.T, error.T, ci, strict=True)
        ), strict=True))
    return {"candidate": candidate, "windows": len(rows), "metrics": METRICS,
            "units": ["rad/s", "rad/s", "rad/s", "rad"],
            "recording_medians": dict(zip(METRICS, np.median(actual, axis=0).tolist(), strict=True)),
            "comparisons": comparisons, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "crossing_turn_audit.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}), flush=True)
