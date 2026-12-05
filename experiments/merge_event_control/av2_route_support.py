"""Assess whether deterministic downstream extension changes AV2 evaluation coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_forecast_audit import ORIGIN, STATE_COLUMNS, RoadPath, choose_pair, paired_errors, summarize, write_json


def segment_tangent(points, at_end):
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    valid = np.flatnonzero(lengths > 1e-7)
    if not len(valid):
        return None
    index = valid[-1] if at_end else valid[0]
    return deltas[index] / lengths[index]


def extend_route(lanes, centers, upstream, first):
    used = {upstream, first}
    result = [centers[first]]
    current = first
    for _ in range(4):
        direction = segment_tangent(centers[current], at_end=True)
        if direction is None:
            break
        candidates = []
        for successor in lanes[current]["successors"]:
            if successor in used or successor not in centers:
                continue
            next_line = centers[successor]
            if np.linalg.norm(next_line[0] - centers[current][-1]) > 3.0:
                continue
            next_direction = segment_tangent(next_line, at_end=False)
            if next_direction is not None:
                candidates.append((float(-direction @ next_direction), successor))
        if not candidates:
            break
        _, current = min(candidates)
        result.append(centers[current])
        used.add(current)
    return RoadPath([centers[upstream]], result)


def recover(cache, row):
    scene = row["scene"]
    folder = cache / scene
    tracks = pd.read_parquet(folder / f"scenario_{scene}.parquet")
    raw = json.loads((folder / f"log_map_archive_{scene}.json").read_text(encoding="utf-8"))
    lanes = {lane["id"]: lane for lane in raw["lane_segments"].values()}
    centers = {index: np.array([(p["x"], p["y"]) for p in lane["centerline"]])
               for index, lane in lanes.items() if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    pair = row["pair"]
    meta, before = choose_pair(tracks, raw["lane_segments"])
    if tuple(meta[1:]) != tuple(pair[key] for key in ("lane_a", "lane_b", "shared_lane", "track_a", "track_b")):
        raise ValueError(f"Frozen pair differs for {scene}")
    roads = [extend_route(lanes, centers, pair[key], pair["shared_lane"]) for key in ("lane_a", "lane_b")]
    for track, original, extended in zip(meta[-2:], before, roads):
        current = tracks.loc[tracks["track_id"].eq(track) & tracks["timestep"].eq(ORIGIN), STATE_COLUMNS].to_numpy()
        if not np.allclose(original.project(current), extended.project(current), atol=1e-7, rtol=0):
            return None, "origin_projection_changed"
    return paired_errors(tracks, meta, roads, 24)


def stats(rows):
    return summarize([{**r, "windows": 1, "means_m": r["errors_m"]} for r in rows]) if rows else None


def run(cache, source, output):
    primary = json.loads(source.read_text(encoding="utf-8"))
    unchanged, recovered = [], []
    dropped = Counter()
    for row in primary["rows"]:
        relative = row["results"].get("24")
        meta = {label: row[label] for label in ("scene", "shard", "city")}
        if relative is not None:
            unchanged.append({**meta, **relative})
        elif row["excluded"].get("24") == "route_end":
            relative, reason = recover(cache, row)
            if reason:
                dropped[reason] += 1
            else:
                recovered.append({**meta, **relative})
    report = {"original": stats(unchanged), "recovered": stats(recovered), "combined": stats(unchanged + recovered),
              "still_excluded": dict(dropped), "recovered_scenes": recovered}
    write_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.source, args.output)
