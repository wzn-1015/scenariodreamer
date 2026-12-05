"""Compare equal phase candidates before spending a closed-loop budget."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from collision_evaluation import write_json
from collision_guidance import anchored_prediction, footprint_gap
from geometry import GATE_OFFSET, make_merge
from initial_phase_audit import COLUMNS, immediate_clearance, phase_options


# Fixed symmetric uncertainty for both ranking methods.
SPEED_DELTAS = np.array([-0.75, 0, 0.75])
TIMES = np.arange(3, 16) * 0.2
RANKINGS = {"phase_eta": "expect_eta_gap_s", "phase_footprint": "expect_footprint_gap_m",
            "phase_planar": "expect_planar_gap_m", "phase_eta_nominal": "nominal_eta_gap_s"}
DEFAULT_MODES = ("phase_eta", "phase_footprint")


def profiles(path, state, station):
    speeds = np.linalg.norm(state[2:4]) + SPEED_DELTAS
    states = np.repeat(state[None], len(speeds), axis=0)
    states[:, 2:4] *= (speeds / np.linalg.norm(state[2:4]))[:, None]
    points, directions = anchored_prediction(path, states, np.full(len(speeds), station), speeds, TIMES)
    progress = station + speeds[:, None] * TIMES
    available = (np.abs(progress + GATE_OFFSET) <= 8) & (progress <= path.s_end)
    return states, speeds, points, directions, available


def phase_scores(crossing, ego, actor, ego_station, actor_station):
    es, ev, ep, ed, ea = profiles(crossing.ego_path, ego, ego_station)
    ts, tv, tp, td, ta = profiles(crossing.actor_path, actor, actor_station)
    arrival = np.abs((-ego_station - GATE_OFFSET) / ev[:, None] - (-actor_station - GATE_OFFSET) / tv)
    ego_xy = es[:, None, :2] + es[:, None, 2:4] * TIMES[:, None]
    actor_xy = ts[:, None, :2] + ts[:, None, 2:4] * TIMES[:, None]
    gaps, planar = [], []
    for index in range(len(es)):
        clearance = footprint_gap(es[index], ts, ep[index], tp, ed[index], td)
        valid = ea[index] & ta
        gaps.extend(np.where(valid, clearance.clip(max=12), 12).min(axis=1))
        distances = np.linalg.norm(actor_xy - ego_xy[index], axis=-1)
        planar.extend(np.where(valid, distances.clip(max=12), 12).min(axis=1))
    return {"expect_eta_gap_s": float(arrival.mean()), "nominal_eta_gap_s": float(arrival[1, 1]),
            "expect_footprint_gap_m": float(np.mean(gaps)), "expect_planar_gap_m": float(np.mean(planar))}


def run(cohort, source, output, variants_root=None, modes=DEFAULT_MODES):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    rows = []
    variants = {name: [] for name in modes}
    for case in manifest["scenes"]:
        original_bytes = (cohort / "maps" / case["scene"]).read_bytes()
        snapshot = pickle.loads(original_bytes)
        track_file = source / "recorded_trackfiles" / case["site"] / case["recording"]
        tracks = pd.read_csv(track_file)
        actor = tracks.loc[tracks["track_id"].eq(int(case["observed_track_ids"][1]))].set_index("timestamp_ms")
        crossing = make_merge(snapshot, case)
        ego = snapshot["agents"][case["source_ego_index"], 0]
        ego_station = crossing.ego_path.project(ego)[0][0]
        options, invalid = phase_options(snapshot, case, actor)
        safe = immediate_clearance(snapshot, case, actor, options)
        candidate_scores = []
        for option in safe:
            tick = case["timestamp_ms"] + option["offset_ms"]
            observed = actor.reindex(tick + 100 * np.arange(25))[COLUMNS].to_numpy(dtype=float)
            if not np.isfinite(observed).all():
                continue
            actor_station = crossing.actor_path.project(observed[0])[0][0]
            score = phase_scores(crossing, ego, observed[0], ego_station, actor_station)
            candidate_scores.append({"offset_ms": option["offset_ms"], **score})
        row = {"scene": case["scene"], "source": case["source"], "options": candidate_scores, "invalid": invalid}
        if candidate_scores:
            for metric in RANKINGS.values():
                row[metric] = min(candidate_scores, key=lambda x: (x[metric], abs(x["offset_ms"]), x["offset_ms"]))
        if variants_root is not None:
            for group in modes:
                field = RANKINGS[group]
                delta = row.get(field, {}).get("offset_ms", 0)
                tick = case["timestamp_ms"] + delta
                scene = dict(snapshot)
                if delta:
                    scene["agents"] = snapshot["agents"].copy()
                    scene["agents"][crossing.actor, 0, :7] = actor.loc[tick, COLUMNS].to_numpy(dtype=float)
                path = variants_root / group / "maps" / case["scene"]
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = pickle.dumps(scene) if delta else original_bytes
                if path.exists():
                    installed = path.read_bytes()
                    if installed != payload and (delta or installed != pickle.dumps(scene)):
                        raise ValueError(f"Frozen phase map changed: {path}")
                else:
                    path.write_bytes(payload)
                variants[group].append({**case, "target_timestamp_ms": tick, "phase_ms": delta,
                                        "phase_candidates": len(candidate_scores), "seed_scene": case["scene"]})
        rows.append(row)
    with_options = [row for row in rows if row["options"]]
    summary = {"scenes": len(rows), "with_options": len(with_options),
               "different_rankings": sum(row["expect_eta_gap_s"]["offset_ms"] != row["expect_footprint_gap_m"]["offset_ms"]
                                         for row in with_options)}
    write_json(output, {"summary": summary, "rows": rows})
    if variants_root is not None:
        for group, cases in variants.items():
            path = variants_root / group / "cohort_testing.json"
            phase_manifest = {**manifest, "scenes": cases, "condition": group, "initial_clearance_horizon_s": 0.5}
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != phase_manifest:
                raise ValueError(f"Frozen phase cohort changed: {path}")
            write_json(path, phase_manifest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--modes", choices=tuple(RANKINGS), nargs="+", default=DEFAULT_MODES)
    args = parser.parse_args()
    run(args.cohort, args.source, args.output, args.variants, args.modes)
