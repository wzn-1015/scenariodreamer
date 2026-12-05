"""Audit the road forecast against a map-free constant-turn-rate baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_forecast_audit import DT, ORIGIN, STATE_COLUMNS, summarize, write_json


METHODS = ("planar_cv", "centerline_cv", "turn_rate_cv")
HISTORY_STEPS = 5


def turn_position(current, earlier_heading, horizon):
    heading_change = current[4] - earlier_heading
    rate = np.arctan2(np.sin(heading_change), np.cos(heading_change)) / (HISTORY_STEPS * DT)
    half_turn = np.clip(rate, -1.0, 1.0) * horizon / 2
    cos, sin = np.cos(half_turn), np.sin(half_turn)
    velocity = current[2:4]
    rotated = np.array((cos * velocity[0] - sin * velocity[1], sin * velocity[0] + cos * velocity[1]))
    return current[:2] + rotated * horizon * np.sinc(half_turn / np.pi)


def endpoint(states, track, steps):
    track_states = states.loc[states["track_id"].eq(track)].set_index("timestep")
    history = track_states.reindex(range(ORIGIN - HISTORY_STEPS, ORIGIN + 1))
    if not history["observed"].eq(True).all() or not np.isfinite(history[STATE_COLUMNS]).to_numpy().all():
        return None
    current = history.loc[ORIGIN, STATE_COLUMNS].to_numpy(dtype=float)
    earlier_heading = history["heading"].iat[0]
    actual = track_states.loc[ORIGIN + steps, STATE_COLUMNS[:2]].to_numpy(dtype=float)
    return turn_position(current, earlier_heading, steps * DT) - actual


def run(cache, comparison, output):
    source = json.loads(comparison.read_text(encoding="utf-8"))
    rows = []
    eligible = [row for row in source["rows"] if row["results"].get("24") is not None]
    for row in eligible:
        scene = row["scene"]
        tracks = pd.read_parquet(cache / scene / f"scenario_{scene}.parquet")
        offsets = [endpoint(tracks, row["pair"][key], 24) for key in ("track_a", "track_b")]
        if any(offset is None for offset in offsets):
            continue
        planar, centerline, _ = row["results"]["24"]["errors_m"]
        turn = float(np.linalg.norm(offsets[0] - offsets[1]))
        rows.append({"scene": scene, "shard": scene, "city": row["city"],
                     "windows": 1, "means_m": [planar, centerline, turn]})
    summary = summarize(rows) if rows else None
    if summary:
        for key in ("mean_errors_m", "comparisons"):
            summary[key] = {name.replace("offset_cv", "turn_rate_cv"): value
                            for name, value in summary[key].items()}
    write_json(output, {"horizon_s": 2.4, "primary_eligible": len(eligible), "methods": METHODS,
                        "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.comparison, args.output)
