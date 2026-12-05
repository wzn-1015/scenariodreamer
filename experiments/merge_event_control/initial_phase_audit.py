"""Audit realistic initial-phase alternatives from recorded target trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, ORIGIN
from collision_evaluation import BOX, write_json
from geometry import GATE_OFFSET, make_merge
from initial_risk_screen import score_initial
from utils.collision_helpers import batched_collision_checker


OFFSETS_MS = np.arange(-500, 501, 100)
COLUMNS = ["x", "y", "vx", "vy", "psi_rad", "length", "width"]


def phase_options(snapshot, case, recording):
    merge = make_merge(snapshot, case)
    states = snapshot["agents"][:, 0]
    target = states[merge.actor]
    ego = states[case["source_ego_index"]]
    other = np.delete(states[:, BOX], merge.actor, axis=0)
    ego_station = merge.ego_path.project(ego)[0][0]
    crossing = "crossing_paths" in snapshot
    reference = GATE_OFFSET if crossing else 0
    ego_eta = (-ego_station - reference) / np.linalg.norm(ego[2:4])
    tick = case["timestamp_ms"]
    shifted = recording.reindex(tick + OFFSETS_MS)[COLUMNS].to_numpy(dtype=float)
    if not np.allclose(shifted[5], target[:7], rtol=0, atol=1e-4):
        raise ValueError(f"Initial phase does not match its source for {case['scene']}")
    choices, invalid = [], Counter()
    for offset, candidate in zip(OFFSETS_MS, shifted):
        if not np.isfinite(candidate).all():
            invalid["visibility"] += 1
            continue
        speed = np.linalg.norm(candidate[2:4])
        if not 3 <= speed <= 20:
            invalid["speed"] += 1
            continue
        along, lateral, alignment = [values[0] for values in merge.actor_path.project(candidate)]
        eta = (-along - reference) / speed
        minimum_time = 0.5 if crossing else 1.2
        if (lateral > 1.8 or alignment < 0.75 or along > -GATE_OFFSET - 2
                or not minimum_time <= eta <= 6 or abs(ego_eta - eta) > 2.5):
            invalid["approach_coverage"] += 1
            continue
        if batched_collision_checker(candidate[BOX][None, None], other[:, None]).any():
            invalid["initial_overlap"] += 1
            continue
        alternative = dict(snapshot)
        alternative["agents"] = snapshot["agents"].copy()
        alternative["agents"][merge.actor, 0, :7] = candidate
        score = score_initial(case, alternative)
        choices.append({"offset_ms": int(offset), **score})
    return choices, invalid


def av2_recording(case, target_size):
    scene = Path(case["scene"]).stem
    cache = CACHE.with_name(f"forecast_{case['dataset']}")
    source = cache / scene / f"scenario_{scene}.parquet"
    table = pd.read_parquet(source)
    track = case["observed_track_ids"][1]
    selected = table.loc[table["track_id"].eq(track)].rename(
        columns={"position_x": "x", "position_y": "y", "velocity_x": "vx", "velocity_y": "vy", "heading": "psi_rad"})
    selected["timestamp_ms"] = selected["timestep"] * 100
    selected["length"], selected["width"] = target_size
    return selected.set_index("timestamp_ms")


def immediate_clearance(snapshot, case, recording, options):
    states = snapshot["agents"][:, 0]
    actor = case["candidate_vehicles"][0]["actor_index"]
    background = np.delete(states, actor, axis=0)
    times = np.arange(1, 6) * 0.1
    future = np.broadcast_to(background[:, None, BOX], (len(background), len(times), len(BOX))).copy()
    future[:, :, :2] += background[:, None, 2:4] * times[None, :, None]
    safe = []
    for option in options:
        tick = case["timestamp_ms"] + option["offset_ms"]
        initial = recording.loc[tick, COLUMNS].to_numpy(dtype=float)
        trace = np.tile(initial[BOX], (len(times), 1))
        trace[:, :2] += initial[2:4] * times[:, None]
        if not batched_collision_checker(trace[None], future).any():
            safe.append(option)
    return safe


def run(cohort, raw, output):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    records, rows = {}, []
    for case in cases:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            snapshot = pickle.load(handle)
        if raw is None:
            actor = case["candidate_vehicles"][0]["actor_index"]
            target = av2_recording(case, snapshot["agents"][actor, 0, 5:7])
            case = {**case, "timestamp_ms": 100 * case.get("origin", ORIGIN)}
        else:
            key = (case["site"], case["recording"])
            if key not in records:
                records[key] = pd.read_csv(raw / "recorded_trackfiles" / key[0] / key[1])
            track = case["observed_track_ids"][1]
            recording = records[key]
            target = recording.loc[recording["track_id"].astype(str).eq(str(track))].set_index("timestamp_ms")
        options, invalid = phase_options(snapshot, case, target)
        identity = next((option for option in options if option["offset_ms"] == 0), None)
        if identity is None:
            rows.append({"scene": case["scene"], "excluded": "original_target_initial_overlap_or_infeasibility",
                         "invalid": invalid})
            continue
        best = min(options, key=lambda option: (option["road_distance_m"], abs(option["offset_ms"]), option["offset_ms"]))
        guarded = immediate_clearance(snapshot, case, target, options)
        rows.append({"scene": case["scene"], "source": case["source"], "invalid": invalid,
                     "original": identity, "best": best, "options": options, "half_second_clear_options": guarded})
    paired = [row for row in rows if "best" in row]
    gains = [row["original"]["road_distance_m"] - row["best"]["road_distance_m"] for row in paired]
    summary = {"admitted": len(paired), "alternative_improves_distance": int(np.sum(np.asarray(gains) > 1e-6)),
               "distance_gain_at_least_0_2_m": int(np.sum(np.asarray(gains) >= 0.2)),
               "median_gain_m": float(np.median(gains)) if gains else None}
    write_json(output, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="INTERACTION source directory. Omit for AV2.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.source, args.output)
