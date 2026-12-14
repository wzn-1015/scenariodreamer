"""Common original-map evaluation and independent OBB intersection audit."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import math
import sys

import numpy as np
from shapely.geometry import Polygon

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREV = OUT.parent / "same_map_pipeline_v1"
sys.path[:0] = [str(PREV), str(ROOT)]
from map_adapter import Frame, evaluate, footprint, wrapped
from utils.collision_helpers import compute_corners, is_colliding

EPS = 1e-4


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def clipped_area(subject, clip):
    """Sutherland–Hodgman clipping and shoelace area, independent of GEOS."""
    origin = np.array(subject[0])
    subject = list(np.asarray(subject) - origin)
    clip = np.asarray(clip) - origin
    orientation = np.sign(sum(cross(a, b) for a, b in zip(clip, np.roll(clip, -1, axis=0))))
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        if not subject:
            return 0.
        next_points = []
        previous = subject[-1]
        d_previous = orientation * cross(b - a, previous - a)
        for point in subject:
            d_point = orientation * cross(b - a, point - a)
            if (d_previous >= 0) != (d_point >= 0):
                next_points.append(previous + (point - previous) * d_previous / (d_previous - d_point))
            if d_point >= 0:
                next_points.append(point)
            previous, d_previous = point, d_point
        subject = next_points
    if len(subject) < 3:
        return 0.
    return abs(sum(cross(a, b) for a, b in zip(subject, subject[1:] + subject[:1]))) / 2


def official_format(rows):
    return np.asarray([[*r["world"], r["speed"], math.cos(r["yaw"]), math.sin(r["yaw"]),
                        r["length"], r["width"]] for r in rows], dtype=float).reshape(-1, 7)


def diagnose(rows, frame):
    from utils.metrics_helpers import compute_vehicle_circles
    lookup = {r["id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate vehicle IDs")
    fmt = official_format(rows)
    official_corners = compute_corners(fmt[:, None, :2], np.array([r["yaw"] for r in rows])[:, None],
                                       fmt[:, 5:6], fmt[:, 6:7])[:, 0]
    boxes, circles = {}, {}
    max_corner_error = 0.
    for r, expected in zip(rows, official_corners):
        key = r["id"]
        actual = np.array(r["corners_world"])
        expected = expected[[0, 3, 2, 1]]
        local_actor = {**r, "world": frame.forward(r["world"]), "yaw": wrapped(r["yaw"] + frame.angle)}
        err = max(np.max(np.abs(actual - expected)), np.max(np.abs(actual.mean(axis=0) - r["world"])),
                  np.max(np.abs(footprint(local_actor) - frame.forward(actual))))
        max_corner_error = max(max_corner_error, float(err))
        boxes[key] = Polygon(actual)
        circles[key] = compute_vehicle_circles(np.array(r["world"]), r["yaw"], r["length"], r["width"])[0]
    pairs, official_agents = [], set()
    max_area_error = 0.
    minimum_gap = {key: None for key in lookup}
    for a, b in combinations(lookup, 2):
        row_a, row_b = lookup[a], lookup[b]
        first, second = (np.array(row["corners_world"]) for row in (row_a, row_b))
        area = boxes[a].intersection(boxes[b]).area
        other_area = clipped_area(first, second)
        sat = bool(is_colliding(first, second))
        max_area_error = max(max_area_error, abs(area - other_area))
        if (area > EPS) != (other_area > EPS) or (area > EPS and not sat):
            raise ValueError(f"Inconsistent geometry {a}, {b}")
        gap = boxes[a].distance(boxes[b])
        for key in (a, b):
            minimum_gap[key] = gap if minimum_gap[key] is None else min(minimum_gap[key], gap)
        circle = bool(np.min(np.linalg.norm(circles[a][:, None] - circles[b][None], axis=-1)) <
                      (row_a["width"] + row_b["width"]) / np.sqrt(3.8))
        if circle:
            official_agents.update((a, b))
        if area > EPS:
            pairs.append({"ids": [a, b], "center_distance_m": float(np.linalg.norm(
                np.subtract(row_a["world"], row_b["world"]))), "minimum_gap_m": gap,
                "heading_difference_rad": abs(wrapped(row_a["yaw"] - row_b["yaw"])),
                "area_geos_m2": area, "area_clipping_m2": other_area,
                "official_sat": sat, "official_circles": circle})
    if max_area_error > 1e-8 or max_corner_error > 1e-8:
        raise ValueError(f"Geometry mismatch {max_corner_error}, {max_area_error}")
    for r in rows:
        r["vehicle_footprint_clearance_m"] = minimum_gap[r["id"]]
        r["model_xy"] = frame.forward(r["world"]).tolist()
        r["heading_model_rad"] = wrapped(r["yaw"] + frame.angle)
        r["corners_model"] = frame.forward(r["corners_world"]).tolist()
        r["minimum_boundary_clearance_m"] = min(r["g1"]["left_clearance_m"], r["g1"]["right_clearance_m"]) if r["g1"] else None
        r["boundary_crossing"] = None if r["g1"] is None else (
            "both" if max(r["g1"]["left_clearance_m"], r["g1"]["right_clearance_m"]) < 0 else
            "left" if r["g1"]["left_clearance_m"] < 0 else
            "right" if r["g1"]["right_clearance_m"] < 0 else "neither")
        r["front_vehicle_id"] = r["front_vehicle_gap_m"] = None
        if r["g0"] is None:
            continue
        ahead = [p for p in rows if p["id"] != r["id"] and p["lane_id"] == r["lane_id"]
                 and p["g0"]["s_m"] > r["g0"]["s_m"]]
        if ahead:
            lead = min(ahead, key=lambda p: p["g0"]["s_m"])
            half_extents = sum((p["length"] * abs(math.cos(p["g0"]["heading_error_rad"])) +
                                p["width"] * abs(math.sin(p["g0"]["heading_error_rad"]))) / 2 for p in (r, lead))
            r["front_vehicle_id"] = lead["id"]
            r["front_vehicle_gap_m"] = lead["g0"]["s_m"] - r["g0"]["s_m"] - half_extents
    n = len(rows)
    possible = n * (n - 1) // 2
    gaps = [x for x in minimum_gap.values() if x is not None]
    areas = [r["area_geos_m2"] for r in pairs]
    return {"vehicle_count": n, "possible_pairs": possible, "collision_pair_count": len(pairs),
            "collision_pair_rate": len(pairs) / possible if possible else None,
            "collision_scenario": bool(pairs), "total_intersection_m2": sum(areas),
            "maximum_intersection_m2": max(areas, default=0.), "minimum_vehicle_gap_m": min(gaps, default=None),
            "official_circle_implicated_vehicles": len(official_agents), "official_circle_implicated_fraction": len(official_agents) / n if n else None,
            "boundary_crossing": dict(Counter(r["boundary_crossing"] or "NA" for r in rows)),
            "max_area_error_m2": max_area_error, "max_corner_error_m": max_corner_error,
            "collision_pairs": pairs, "rows": rows}


def archive_audit():
    prior = load(PREV / "smoke_metrics.json")
    frame = Frame(np.asarray(prior["model_frame_origin_world"]), prior["model_rotation_rad"])
    real, generated = (diagnose(prior[key + "_rows"], frame) for key in ("real", "generated"))
    assert real["collision_pair_count"] == 0
    assert {tuple(p["ids"]) for p in generated["collision_pairs"]} == {(5, 7), (14, 16)}
    assert all(abs(p["area_geos_m2"] - q["overlap_area_m2"]) < 1e-8 for p, q in
               zip(generated["collision_pairs"], prior["footprint_overlaps"]["generated"]))
    # A positive gap and zero-area edge contact must both be unflagged.
    box = np.array([[0., 0.], [2., 0.], [2., 1.], [0., 1.]])
    for shift, expected in [(1., 1.), (2., 0.), (2.001, 0.)]:
        assert abs(clipped_area(box, box + [shift, 0]) - expected) < 1e-12
    save(OUT / "archive_geometry.json", {"gate_passed": True, "real": real, "generated": generated})


if __name__ == "__main__":
    archive_audit()
