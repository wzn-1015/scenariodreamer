"""Compare precontact heading and speed at matched route positions."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import write_json
from crossing_motion_bounds import bootstrap_indices, summarize
from crossing_recorded_route_audit import contiguous, observed_pair
from crossing_round_report import eligible
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from motion_compare import observed_prefix, trajectory_directory


GRID = np.arange(-24., 9.)
METRICS = ("heading_mae_deg", "signed_curvature_mae_deg_m", "speed_mae_m_s")


def interpolate_track(route, track):
    result = np.full((len(GRID), 2), np.nan)
    if len(track) < 2:
        return result
    station, offset, alignment = route.project(track)
    station += GATE_OFFSET
    first_exit = np.flatnonzero((offset > CORRIDOR) | (alignment < .68))
    if len(first_exit):
        station = station[:first_exit[0]]
    if len(station):
        reversed_progress = np.flatnonzero(np.maximum.accumulate(station) - station > .5)
        if len(reversed_progress):
            station = station[:reversed_progress[0]]
    if len(station) < 2:
        return result
    # Keep the first pass, dropping repeated or slightly backward station values.
    prev_max = np.r_[-np.inf, np.maximum.accumulate(station[:-1])]
    moving = station > prev_max + 1e-6
    progress = station[moving]
    if len(progress) < 2:
        return result
    values = track[:len(station)][moving]
    heading = np.unwrap(track[:len(station), 4])[moving]
    speed = np.linalg.norm(values[:, 2:4], axis=1)
    right = np.clip(np.searchsorted(progress, GRID, side="right"), 1, len(progress) - 1)
    supported = ((GRID >= progress[0]) & (GRID <= progress[-1]) &
                 (progress[right] - progress[right - 1] <= 3.0))
    result[supported, 0] = np.interp(GRID[supported], progress, heading)
    result[supported, 1] = np.interp(GRID[supported], progress, speed)
    return result


def errors(observed, reference, candidate):
    supported = np.isfinite(np.stack((observed, reference, candidate))).all(axis=(0, 2))
    adjacent = supported[1:] & supported[:-1]
    if supported.sum() < 3 or adjacent.sum() < 2:
        return int(supported.sum()), None
    measured_curvature = np.diff(observed[:, 0])[adjacent]
    values = []
    for run in (reference, candidate):
        delta = (run[supported, 0] - observed[supported, 0] + np.pi) % (2 * np.pi) - np.pi
        curvature_error = np.diff(run[:, 0])[adjacent] - measured_curvature
        values.append([np.degrees(np.mean(np.abs(delta))),
                       np.degrees(np.mean(np.abs(curvature_error))),
                       np.mean(np.abs(run[supported, 1] - observed[supported, 1]))])
    return int(supported.sum()), (np.asarray(values[1]) - values[0]).tolist()


def spatial_summary(rows, group_of):
    blocks = {}
    for index, row in enumerate(rows):
        blocks.setdefault(group_of[row["recording"]], []).append(index)
    draws = bootstrap_indices(list(blocks.values()))
    return {
        metric: summarize(np.asarray([row["errors_delta"][position] if row["errors_delta"] is not None else np.nan
                                      for row in rows]), draws)
        for position, metric in enumerate(METRICS)
    }


def audit(cohort, round_dir, reference, ego=False, spatial_roster=None):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    candidate = plan["arms"][-1]
    if reference not in plan["arms"][:-1]:
        raise ValueError("The reference and candidate must be distinct frozen arms")
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    outcomes = {(row["scene"], row["seed"], row["arm"]): eligible(row, 8.0, .5)
                for row in json.loads((round_dir / "collision_rows.json").read_bytes())}
    store = trajectory_directory(cohort, plan)
    rows = []
    for case in cases:
        scene = case["scene"]
        with (cohort / "maps" / scene).open("rb") as handle:
            pair = make_merge(pickle.load(handle), case)
        route = pair.ego_path if ego else pair.actor_path
        observed = interpolate_track(route, contiguous(observed_pair(case, None, 81)[0 if ego else 1]))
        for seed in plan["seeds"]:
            runs = []
            arms = (reference, candidate)
            for arm in arms:
                with np.load(store / f"{Path(scene).stem}_{seed}_{arm}.npz") as rollout:
                    track = observed_prefix(rollout, pair.actor)
                    if ego:
                        track = rollout["ego"][:len(track)]
                    runs.append(interpolate_track(route, track))
            count, delta = errors(observed, *runs)
            coverage = {
                name: int(np.isfinite(values[:, 0]).sum())
                for name, values in zip(("observed", "reference", "candidate"), (observed, *runs), strict=True)
            }
            rows.append({"scene": scene, "recording": case["source"], "seed": seed,
                         "positions": count, "errors_delta": delta,
                         "supported_positions_by_stream": coverage,
                         "qualified_in_either_arm": any(outcomes[scene, seed, arm] for arm in arms)})

    group_of = None
    if spatial_roster is not None:
        groups = json.loads(spatial_roster.read_bytes())["groups"]
        items = [(source, index) for index, block in enumerate(groups) for source in block["recordings"]]
        group_of = dict(items)
        if len(group_of) != len(items) or set(group_of) != {row["recording"] for row in rows}:
            raise ValueError("The spatial roster must cover each recording exactly once")
    summary = {}
    for label, group in (("all", rows), ("qualified_in_either_arm", [r for r in rows if r["qualified_in_either_arm"]])):
        available = [r for r in group if r["errors_delta"] is not None]
        values = np.asarray([r["errors_delta"] for r in available])
        summary[label] = {"pairs": len(group), "matched": len(available)}
        summary[label]["at_least_three_positions_by_stream"] = {
            arm: sum(row["supported_positions_by_stream"][arm] >= 3 for row in group)
            for arm in ("observed", "reference", "candidate")
        }
        if available:
            summary[label]["median_positions"] = float(np.median([r["positions"] for r in available]))
            summary[label]["median_error_delta"] = dict(zip(METRICS, np.median(values, axis=0).tolist(), strict=True))
            summary[label]["worse"] = dict(zip(METRICS, (values > 1e-6).sum(axis=0).tolist(), strict=True))
        if group and group_of is not None:
            summary[label]["spatially_grouped_motion_bounds"] = spatial_summary(group, group_of)
    return {"reference": reference, "candidate": candidate, "role": "ego" if ego else "target",
            "summary": summary, "rows": rows,
            "scope": "Common one-metre grid positions on the first in-corridor approach before contact. "
                     "Pairs require at least three positions and two adjacent segments. Conditional "
                     "comparison measures the shape of motion, with differing coverage reported separately."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--reference", default="risk_distance_corridor_lookahead")
    parser.add_argument("--ego", action="store_true")
    parser.add_argument("--spatial-roster", type=Path)
    args = parser.parse_args()
    report = audit(args.cohort, args.round, args.reference, args.ego, args.spatial_roster)
    suffix = "_ego" if args.ego else ""
    write_json(args.round / f"progress_motion_vs_{args.reference}{suffix}.json", report)
    print(json.dumps(report["summary"]))
