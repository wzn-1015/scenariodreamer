"""Audit independent drone-recorded motorway and urban merge references."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from av2_motion_fidelity import METRICS
from collision_evaluation import write_json
from motion_forecast_features import apply_motion_residual, constant_turn_endpoint, kinematic_features


TRACK_COLUMNS = ["x", "y", "vx", "vy", "psi_rad"]


def topology(path):
    root = ET.parse(path).getroot()
    nodes = {node.get("id"): np.radians([float(node.get("lon")), float(node.get("lat"))])
             for node in root.findall("node")}
    ways = {way.get("id"): [node.get("ref") for node in way.findall("nd")] for way in root.findall("way")}
    lanelets = {}
    for relation in root.findall("relation"):
        tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("subtype") not in {"road", "highway"}:
            continue
        members = {member.get("role"): member.get("ref") for member in relation.findall("member")}
        left, right = [ways[members[role]] for role in ("left", "right")]
        paired = np.stack((nodes[left[0]] - nodes[right[0]], nodes[left[-1]] - nodes[right[-1]]))
        crossed = np.stack((nodes[left[0]] - nodes[right[-1]], nodes[left[-1]] - nodes[right[0]]))
        if np.linalg.norm(crossed, axis=1).sum() < np.linalg.norm(paired, axis=1).sum():
            right = right[::-1]
        lanelets[relation.get("id")] = ((left[0], right[0]), (left[-1], right[-1]))
    incoming = {lane: [other for other, (_, end) in lanelets.items() if other != lane and end == start]
                for lane, (start, _) in lanelets.items()}
    return {"lanelets": len(lanelets), "following_edges": sum(map(len, incoming.values())),
            "shared_successors": {lane: links for lane, links in incoming.items() if len(links) > 1}}


def measures(states, position_speed):
    speed = (np.linalg.norm(np.diff(states[:, :, :2], axis=1), axis=2) / 0.1 if position_speed
             else np.linalg.norm(states[:, :, 2:4], axis=2))
    yaw = np.diff(states[:, :, 4], axis=1)
    yaw = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))) / 0.1
    accel = (speed[:, 5:] - speed[:, :-5]) / 0.5
    jerk = (accel[:, 5:] - accel[:, :-5]) / 0.5
    return np.column_stack((speed.mean(axis=1), *[np.quantile(np.abs(x), .95, axis=1) for x in (accel, jerk, yaw)]))


def summarize(values):
    return {name: [float(x) for x in bounds]
            for name, bounds in zip(METRICS, np.quantile(values, [.5, .9], axis=0).T)}


def recording(path, forecast_weights):
    table = pd.read_csv(path).sort_values(["track_id", "timestamp_ms"])
    table = table[table[TRACK_COLUMNS].notna().all(axis=1)]
    selected = []
    forecast_errors = {key: [] for key in forecast_weights}
    for _, track in table.groupby("track_id", sort=False):
        values = track[TRACK_COLUMNS].to_numpy()
        timed = track["timestamp_ms"].to_numpy()
        starts = np.arange(0, len(track) - 24, 25)
        if not len(starts):
            continue
        speed = np.linalg.norm(values[starts, 2:4], axis=1)
        adjacent = timed[starts[:, None] + np.arange(25)]
        valid = (speed >= 3) & (speed <= 20) & (np.diff(adjacent, axis=1) == 100).all(axis=1)
        for frame in starts[valid]:
            selected.append((int(timed[frame]), values[frame:frame + 25]))
            if frame < 5 or not (np.diff(timed[frame - 5:frame + 1]) == 100).all():
                continue
            if not forecast_weights:
                continue
            history = values[frame - 5:frame + 1]
            features, local, velocity, turn = kinematic_features(history, 0.1)
            for key, weights in forecast_weights.items():
                steps = int(key)
                actual = (values[frame + steps, :2] - values[frame, :2]) @ local
                nominal = constant_turn_endpoint(velocity, turn, steps * 0.1)
                learned = apply_motion_residual(nominal, features, weights)
                forecast_errors[key].append([np.linalg.norm(prediction - actual)
                                             for prediction in (nominal, learned)])
    if not selected:
        return None
    states = np.stack([v for _, v in selected])
    flags = np.zeros(len(selected), dtype=bool)
    by_time = {}
    for index, (tick, _) in enumerate(selected):
        by_time.setdefault(tick, []).append(index)
    known = table[table["timestamp_ms"].isin(by_time)]
    for tick, group in known.groupby("timestamp_ms", sort=False):
        if len(group) > 1:
            idx = by_time[tick]
            gaps = cKDTree(group[["x", "y"]].to_numpy()).query(states[idx, 0, :2], k=2)[0][:, 1]
            flags[idx] = gaps <= 15.0
    observed = measures(states, False)
    position = measures(states, True)
    return {"windows": len(states), "nearby_windows": int(flags.sum()),
            "agent_types": dict(Counter(table["agent_type"])),
            "recorded_velocity": summarize(observed), "position_difference": summarize(position),
            "recorded_velocity_nearby": summarize(observed[flags]) if flags.any() else None,
            "frozen_forecast": {key: {"windows": len(errors), "ctrv_and_history_error_m": np.mean(errors, axis=0).tolist()}
                                for key, errors in forecast_errors.items() if errors}}


def run(source, output, weights):
    result = {}
    for map_path in sorted((source / "maps").glob("*Merging*.osm")):
        site = map_path.stem
        records = {path.name: recording(path, weights) for path in sorted(
            (source / "recorded_trackfiles" / site).glob("vehicle_tracks_*.csv"))}
        usable = [record for record in records.values() if record is not None]
        result[site] = {"map": topology(map_path), "files": len(records),
                        "windows": sum(r["windows"] for r in usable),
                        "nearby_windows": sum(r["nearby_windows"] for r in usable),
                        "per_recording": records}
        print(site, len(records), result[site]["windows"], result[site]["map"], flush=True)
    write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    weights = json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else {}
    run(args.source, args.output, weights)
