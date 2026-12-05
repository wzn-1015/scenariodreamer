"""Find AV2 crossing scenarios by starting from two observed passages."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, STRtree

from av2_crossing_capacity import angle_and_height, crossings, polyline
from av2_forecast_audit import ORIGIN, STATE_COLUMNS, assign_lanes
from av2_matched_sim import load_scene
from collision_evaluation import write_json


LEAD_FRAMES = (15, 10, 20, 25)


def map_conflicts(lanes, centers):
    roads = sorted(centers)
    lines = [LineString(centers[lane][:, :2]) for lane in roads]
    road_index = STRtree(lines)
    polylines = {lane: polyline(centers[lane][:, :2]) for lane in roads}
    for index, line in enumerate(lines):
        a = roads[index]
        for neighbor in sorted(road_index.query(line, predicate="intersects")):
            b = roads[neighbor]
            if neighbor <= index or b in lanes[a]["successors"] or a in lanes[b]["successors"]:
                continue
            for hit in crossings(polylines[a], polylines[b]):
                z_a, heading_a = angle_and_height(centers[a], hit["t1"])
                z_b, heading_b = angle_and_height(centers[b], hit["t2"])
                if np.isfinite([z_a, z_b]).all() and abs(z_a - z_b) <= 2 and abs(heading_a @ heading_b) <= np.cos(np.deg2rad(25)):
                    yield (a, b), hit, (heading_a, heading_b)


def passages(tracks, nearest, directions, heading):
    matching = nearest[(directions[nearest] @ heading) >= 0.68]
    selected = tracks.iloc[matching].drop_duplicates("track_id")
    return list(selected[["track_id", "timestep"]].itertuples(index=False, name=None))


def recorded_pairs(scene, tracks, raw_lanes, *, slow_approach=False, keep_all_anchors=False):
    vehicles = tracks.loc[tracks["object_type"].eq("vehicle") & np.isfinite(tracks[STATE_COLUMNS]).all(axis=1)]
    trajectories = {track: group.set_index("timestep") for track, group in vehicles.groupby("track_id")}
    if len(trajectories) < 2:
        return []
    lanes = {lane["id"]: lane for lane in raw_lanes.values()
             if lane["lane_type"] == "VEHICLE" and len(lane["centerline"]) >= 2}
    xyz = {i: np.asarray([[point["x"], point["y"], point.get("z", np.nan)] for point in lane["centerline"]])
           for i, lane in lanes.items()}
    centers = {lane: points[:, :2] for lane, points in xyz.items()}
    xy = vehicles[STATE_COLUMNS[:2]].to_numpy(dtype=float)
    yaw = vehicles["heading"].to_numpy(dtype=float)
    directions = np.column_stack((np.cos(yaw), np.sin(yaw)))
    tree = cKDTree(xy)
    candidates = []
    for lane_pair, hit, headings in map_conflicts(lanes, xyz):
        center = np.array([hit["x"], hit["y"]])
        nearby = np.asarray(tree.query_ball_point(center, 2.5), dtype=int)
        nearest = nearby[np.argsort(np.linalg.norm(xy[nearby] - center, axis=1), kind="stable")]
        routes = [passages(vehicles, nearest, directions, heading) for heading in headings]
        for (a, ta), (b, tb) in product(*routes):
            if a == b or not 5 <= abs(ta - tb) <= 50:
                continue
            candidates.append((abs(ta - tb), a, b, int(ta), int(tb), lane_pair, hit))
    supported = []
    for _, a, b, ta, tb, lane_pair, hit in sorted(candidates, key=lambda row: row[:-1]):
        for lead in LEAD_FRAMES:
            start = min(ta, tb) - lead
            pair = (a, b)
            windows = [trajectories[actor].reindex(start + np.arange(25)) for actor in pair]
            if not 0 <= start <= ORIGIN or not all(np.isfinite(window[STATE_COLUMNS]).to_numpy().all()
                                                   and bool(window["observed"].iloc[0]) for window in windows):
                continue
            current = vehicles.loc[vehicles["timestep"].eq(start) & vehicles["track_id"].isin(pair)].set_index("track_id")
            speed = np.linalg.norm(current[STATE_COLUMNS[2:4]], axis=1)
            if min(speed) < 1 or max(speed) > 20 or (slow_approach and min(speed) >= 3):
                continue
            initial = assign_lanes(current, centers)
            if not all(actor in initial and (initial[actor][0] == lane or lane in lanes[initial[actor][0]]["successors"])
                       for actor, lane in zip(pair, lane_pair)):
                continue
            supported.append({"scene": scene, "origin": start, "crossing": {
                "tracks": list(pair), "lanes": list(lane_pair), "arc_fractions": [hit["t1"], hit["t2"]],
                "crossing_xy": [hit["x"], hit["y"]]},
                "observed": {"first_near_center_s": [(ta - start) / 10, (tb - start) / 10]}})
            if not keep_all_anchors:
                break
    return supported


def run(args):
    ids = sorted({scene for path in args.scan_lists for scene in
                  json.loads(path.read_text(encoding="utf-8"))["scanned"]})
    rows = []
    for index, scene in enumerate(ids, 1):
        rows.extend(recorded_pairs(scene, *load_scene(args.cache, scene)))
        if index % 256 == 0:
            print(f"{index}/{len(ids)} recordings; {len(rows)} pairs with observed crossings and initial support", flush=True)
    write_json(args.output, {"scanned": ids, "recordings_with_candidate": len({r["scene"] for r in rows}),
                             "lead_frames": LEAD_FRAMES, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scan-lists", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
