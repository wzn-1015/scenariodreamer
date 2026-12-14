"""Evaluation-only adapter from original WOMD lanes and boundary spans."""

from dataclasses import dataclass
from pathlib import Path
import gzip
from itertools import combinations
import json
import math
import sys

import numpy as np
from shapely.geometry import LineString, Polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ACQUISITION = HERE.parent / "motion_data_acquisition"
SHARD = Path("D:/datasets/waymo_motion_v1_1_0/validation/validation.tfrecord-00003-of-00150")
ACTOR_TYPES = {"TYPE_VEHICLE": 1, "TYPE_PEDESTRIAN": 2, "TYPE_CYCLIST": 3}
UNKNOWN = {"TYPE_UNKNOWN", "TYPE_UNDEFINED", None, 0}


def read_scenario(row):
    if "derived_path" in row:
        with gzip.open(row["derived_path"], "rt", encoding="utf-8") as stream:
            scene = json.load(stream)
    else:
        # C\B was retained in the original 00003 shard, not in the boundary export.
        sys.path.insert(0, str(ACQUISITION))
        from womd_acquire import records, scenario_class, serialize
        with SHARD.open("rb") as stream:
            for ordinal, payload in records(stream):
                if ordinal == row["record_index"]:
                    scene = serialize(scenario_class().FromString(payload))
                    break
            else:
                raise ValueError("Expected raw ordinal missing")
    if scene["scenario_id"] != row["scenario_id"]:
        raise ValueError("Scenario manifest mismatch")
    return scene


def snapshot(scene, index):
    names = ("center_x", "center_y", "velocity_x", "velocity_y", "heading", "length", "width")
    states = []
    for i, t in enumerate(scene["tracks"]):
        s = t["states"][index]
        cls = ACTOR_TYPES.get(t.get("object_type"))
        if cls is None or not s.get("valid") or not all(k in s and math.isfinite(float(s[k])) for k in names):
            continue
        x, y, vx, vy, yaw, length, width = [float(s[k]) for k in names]
        if min(length, width) <= 0:
            continue
        states.append({"id": t["id"], "type": cls, "world": [x, y], "velocity": [vx, vy],
                       "speed": math.hypot(vx, vy), "yaw": yaw, "length": length, "width": width,
                       "ego": i == scene["sdc_track_index"]})
    ego = next(s for s in states if s["ego"] and s["type"] == 1)
    return states, ego


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@dataclass
class Frame:
    center: np.ndarray
    angle: float

    def forward(self, points):
        return (np.asarray(points) - self.center) @ rotation(self.angle).T

    def inverse(self, points):
        return np.asarray(points) @ rotation(self.angle) + self.center


def xy(points):
    if len(points) < 2 or any("x" not in p or "y" not in p for p in points):
        return None
    result = np.array([[p["x"], p["y"]] for p in points], dtype=float)
    if not np.isfinite(result).all() or not np.any(result != result[0]):
        return None
    return result


class Lane:
    def __init__(self, lane_id, points, spans, data):
        self.id, self.points, self.spans, self.data = lane_id, points, spans, data
        self.delta = np.diff(points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=-1)
        self.stations = np.r_[0., self.lengths.cumsum()]
        self.tangents = self.delta / np.maximum(self.lengths[:, None], 1e-12)

    def project(self, position):
        delta = np.asarray(position) - self.points[:-1]
        along = np.einsum("ni,ni->n", self.tangents, delta)
        limited = np.clip(along, 0, self.lengths)
        vectors = delta - limited[:, None] * self.tangents
        d2 = np.einsum("ni,ni->n", vectors, vectors)
        d2[self.lengths <= 1e-8] = np.inf
        index = int(d2.argmin())
        tangent = self.tangents[index]
        normal = np.array([-tangent[1], tangent[0]])
        return (float(self.stations[index] + limited[index]), float(vectors[index] @ normal),
                float(np.sqrt(d2[index])), index, float(along[index] - limited[index]),
                self.points[index] + tangent * limited[index], tangent)

    def coverage(self):
        n = len(self.points) - 1
        masks = []
        for side in ("left", "right"):
            mask = np.zeros(n, dtype=bool)
            for lo, hi, _, _, _ in self.spans[side]:
                mask[lo:hi] = True
            masks.append(mask)
        return masks[0] & masks[1]


def original_map(scene):
    features = {}
    duplicates = set()
    for feat in scene["map_features"]:
        if "id" in feat:
            key = int(feat["id"])
            if key in features:
                duplicates.add(key)
            features[key] = feat
    boundaries, lanes = {}, {}
    for key, f in features.items():
        if key in duplicates:
            continue
        for kind in ("road_line", "road_edge"):
            if kind not in f or f[kind].get("type") in UNKNOWN:
                continue
            points = xy(f[kind].get("polyline", []))
            if points is not None:
                boundaries[key] = (points, f"{kind}/{f[kind]['type']}")
    for key, f in features.items():
        if key in duplicates or "lane" not in f:
            continue
        line = f["lane"]
        points = xy(line.get("polyline", []))
        if points is None:
            continue
        spans = {"left": [], "right": []}
        for side in spans:
            for ref in line.get(f"{side}_boundaries", []):
                boundary_id = int(ref.get("boundary_feature_id", -1))
                lo, hi = ref.get("lane_start_index", -1), ref.get("lane_end_index", -1)
                if boundary_id not in boundaries or not 0 <= lo < hi < len(points):
                    continue
                geometry, semantic = boundaries[boundary_id]
                spans[side].append((lo, hi, boundary_id, semantic, LineString(geometry)))
        lanes[key] = Lane(key, points, spans, line)
    return lanes, boundaries


def vehicle_lanes(lanes):
    return {k: lane for k, lane in lanes.items()
            if lane.data.get("type") in {"TYPE_FREEWAY", "TYPE_SURFACE_STREET"}}


def wrapped(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def nearby(lanes, center, radius=47):
    return {k: lane for k, lane in lanes.items()
            if np.all(lane.points.min(axis=0) <= center + radius) and
            np.all(lane.points.max(axis=0) >= center - radius)}


def choose_reference(ego, lanes, preferred=None):
    scored = []
    for key, lane in nearby(vehicle_lanes(lanes), np.asarray(ego["world"])).items():
        if preferred is not None and key != preferred:
            continue
        projection = lane.project(ego["world"])
        tangent = projection[-1]
        theta = math.atan2(tangent[1], tangent[0])
        angular = abs(wrapped(ego["yaw"] - theta))
        if angular <= math.pi / 3:
            scored.append((projection[2], key, projection, theta))
    if not scored:
        return None
    _, key, p, theta = min(scored, key=lambda item: (item[0], item[1]))
    return key, Frame(p[-2], -theta), p[0], p[2]


def footprint(actor):
    l, w = actor["length"] / 2, actor["width"] / 2
    return np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) @ rotation(actor["yaw"]).T + actor["world"]


def boundary_hit(origin, direction, curve):
    intersection = LineString([origin - 12 * direction, origin + 12 * direction]).intersection(curve)
    if intersection.geom_type == "Point" and not intersection.is_empty:
        return np.array(intersection.coords[0])
    return None


def boundary_metric(lane, corners, fov_frame, half_fov):
    if np.any(np.abs(fov_frame.forward(corners)) >= half_fov):
        return None, "footprint_outside_crop"
    proj = [lane.project(pos) for pos in corners]
    if any(abs(p[4]) > 1e-6 for p in proj):
        return None, "corner_projection_outside_segment"
    start, end = min(p[0] for p in proj), max(p[0] for p in proj)
    if end - start < 1e-4:
        return None, "empty_station_interval"
    choices = {}
    for side in ("left", "right"):
        valid = [v for v in lane.spans[side] if lane.stations[v[0]] <= start and lane.stations[v[1]] >= end]
        if len(valid) != 1:
            return None, f"{side}_missing_or_ambiguous_span"
        choices[side] = valid[0]
    clearance = {}
    for side, (_, _, _, _, curve) in choices.items():
        sign = 1 if side == "left" else -1
        dist = []
        for _, d, _, _, _, point, tangent in proj:
            normal = np.array([-tangent[1], tangent[0]])
            h = boundary_hit(point, normal, curve)
            if h is None or np.any(np.abs(fov_frame.forward(h)) >= half_fov):
                return None, f"{side}_nonunique_or_outside_boundary_intersection"
            lateral = float((h - point) @ normal)
            if lateral * sign <= .05:
                return None, f"{side}_side_geometry_inconsistent"
            dist.append(sign * (lateral - d))
        clearance[side] = min(dist)
    # Extend the support cap beyond the four corner stations so it cannot clip the box
    # solely because the curved-centerline end section is oblique to a footprint edge.
    lo = max(start - .6, *(lane.stations[v[0]] for v in choices.values()))
    hi = min(end + .6, *(lane.stations[v[1]] for v in choices.values()))
    if lo >= start or hi <= end:
        return None, "no_cap_margin"
    stations = np.unique(np.r_[np.linspace(lo, hi, 17), lane.stations[(lane.stations > lo) & (lane.stations < hi)]])
    sides = {"left": [], "right": []}
    for station in stations:
        i = min(np.searchsorted(lane.stations, station, side="right") - 1, len(lane.tangents) - 1)
        tangent = lane.tangents[i]
        point = lane.points[i] + (station - lane.stations[i]) * tangent
        normal = np.array([-tangent[1], tangent[0]])
        for side, spec in choices.items():
            hit = boundary_hit(point, normal, spec[-1])
            side_sign = 1 if side == "left" else -1
            if (hit is None or np.any(np.abs(fov_frame.forward(hit)) >= half_fov)
                    or ((hit - point) @ normal) * side_sign <= .05):
                return None, "unsupported_strip_section"
            sides[side].append(hit)
    region = Polygon(sides["left"] + sides["right"][::-1])
    box = Polygon(corners)
    if not region.is_valid or region.area < 1e-8 or not box.is_valid:
        return None, "invalid_strip_polygon"
    return {"left_clearance_m": clearance["left"], "right_clearance_m": clearance["right"],
            "left_boundary_id": choices["left"][2], "right_boundary_id": choices["right"][2],
            "left_type": choices["left"][3], "right_type": choices["right"][3],
            "inside_visible_lane_strip_fraction": float(np.clip(box.intersection(region).area / box.area, 0, 1)),
            "support_chainage_m": [float(lo), float(hi)]}, None


def evaluate(actors, lanes, frame, half_fov, reference):
    roads = nearby(vehicle_lanes(lanes), frame.center)
    if reference is None:
        ref_lane, reference_s0 = None, None
    else:
        ref_lane, reference_s0 = lanes[reference[0]], reference[2]
    xy0 = np.array([x["world"] for x in actors], dtype=float).reshape(-1, 2)
    results = []
    for i, actor in enumerate(actors):
        box = footprint(actor)
        candidates = []
        for k, lane in roads.items():
            p = lane.project(actor["world"])
            angle = wrapped(actor["yaw"] - math.atan2(p[-1][1], p[-1][0]))
            if p[2] <= 3.5 and abs(angle) <= math.pi / 3:
                candidates.append((p[2], k, p, angle))
        candidates.sort(key=lambda c: (c[0], c[1]))
        peers = np.delete(xy0, i, axis=0)
        row = {**actor, "corners_world": box.tolist(),
               "nearest_neighbor_m": float(np.linalg.norm(peers - xy0[i], axis=-1).min()) if len(peers) else None,
               "lane_id": None, "g0": None, "g1": None, "g2": None, "reference_lane_frenet": None}
        if ref_lane is not None:
            pr = ref_lane.project(actor["world"])
            a = wrapped(actor["yaw"] - math.atan2(pr[-1][1], pr[-1][0]))
            if abs(pr[4]) < 1e-6 and pr[2] <= 3.5 and abs(a) <= math.pi / 3:
                row["reference_lane_frenet"] = {"s_m": pr[0] - reference_s0, "d_m": pr[1], "heading_error_rad": a}
            row["reference_frame_xy"] = reference[1].forward(actor["world"]).tolist()
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .2):
            row["boundary_status"] = "no_compatible_lane" if not candidates else "ambiguous_lane"
        else:
            _, k, p, angle = candidates[0]
            row["lane_id"] = k
            row["g0"] = {"s_m": p[0], "d_m": p[1], "heading_error_rad": angle, "centerline_distance_m": p[2]}
            data, reason = boundary_metric(lanes[k], box, frame, half_fov)
            row["boundary_status"] = reason or "supported"
            if data is not None:
                row["g1"] = {a: b for a, b in data.items() if not a.endswith("_type")}
                row["g2"] = {a: b for a, b in data.items() if a.endswith("_type")}
        results.append(row)
    return results


def shuffled_semantics(boundaries, seed):
    """Permute type labels within boundary family; never change geometry or support."""
    rng = np.random.default_rng(seed)
    output = {}
    for family in ("road_line", "road_edge"):
        keys = sorted(k for k, (_, typ) in boundaries.items() if typ.split("/")[0] == family)
        shuffled = rng.permutation([boundaries[k][1] for k in keys])
        output.update({k: str(t) for k, t in zip(keys, shuffled)})
    return output


def footprint_overlaps(rows):
    """Identify intersections of the current-frame boxes, in square metres."""
    polygons = [(r["id"], Polygon(r["corners_world"])) for r in rows]
    overlaps = []
    for (id_a, box_a), (id_b, box_b) in combinations(polygons, 2):
        area = box_a.intersection(box_b).area
        if area > 1e-4:
            overlaps.append({"ids": [id_a, id_b], "overlap_area_m2": area})
    return overlaps
