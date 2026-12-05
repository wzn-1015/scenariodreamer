"""Audit transverse centerline crossings in preprocessed Waymo lane graphs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle
import random

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("none", "pred", "succ", "left", "right", "self")
REVERSE_RELATION = {1: 2, 2: 1, 3: 4, 4: 3}
EPS = 1e-7


def cross(left, right):
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def polyline(points):
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > EPS]
    points = points[keep]
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    return points, delta, lengths, np.r_[0.0, lengths.cumsum()]


def incident_rays(delta, segment, parameter):
    if parameter <= EPS:
        return np.array([-delta[segment - 1], delta[segment]]) if segment else None
    if parameter >= 1 - EPS:
        return np.array([-delta[segment], delta[segment + 1]]) if segment + 1 < len(delta) else None
    return np.array([-delta[segment], delta[segment]])


def transverse(left, right):
    if left is None or right is None:
        return False
    rays = np.concatenate((left, right))
    angles = np.arctan2(rays[:, 1], rays[:, 0])
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.r_[sorted_angles, sorted_angles[0] + 2 * np.pi])
    categories = order // 2
    return bool((gaps > EPS).all() and (categories != np.roll(categories, 1)).all())


def crossings(first, second):
    p, d, d_len, d_s = first
    q, e, e_len, e_s = second
    if not len(d) or not len(e):
        return []
    offset = q[None, :-1] - p[:-1, None]
    det = cross(d[:, None], e[None])
    valid = np.abs(det) > EPS * d_len[:, None] * e_len[None]
    denominator = np.where(valid, det, 1.0)
    t = cross(offset, e[None]) / denominator
    u = cross(offset, d[:, None]) / denominator
    valid &= (t >= -EPS) & (t <= 1 + EPS) & (u >= -EPS) & (u <= 1 + EPS)
    results = []
    for i, j in np.argwhere(valid):
        t1, t2 = np.clip([t[i, j], u[i, j]], 0.0, 1.0)
        if not transverse(incident_rays(d, i, t1), incident_rays(e, j, t2)):
            continue
        xy = p[i] + t1 * d[i]
        f1 = float((d_s[i] + t1 * d_len[i]) / d_s[-1])
        f2 = float((e_s[j] + t2 * e_len[j]) / e_s[-1])
        if any(np.allclose([f1, f2], [hit["t1"], hit["t2"]], atol=EPS, rtol=0) for hit in results):
            continue
        results.append({"x": float(xy[0]), "y": float(xy[1]), "t1": f1, "t2": f2})
    return results


def analyze_scene(scene):
    points = np.asarray(scene["road_points"], dtype=float)[..., :2]
    edge = np.asarray(scene["edge_index_lane_to_lane"], dtype=int)
    encoded = np.asarray(scene["road_connection_types"])
    count = len(points)
    if points.ndim != 3 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid lane centerlines")
    if (count != scene["num_lanes"] or encoded.shape != (count * count, len(RELATIONS))
            or edge.shape != (2, count * count) or not np.isin(encoded, [0, 1]).all()
            or not (encoded.sum(axis=1) == 1).all() or (edge < 0).any() or (edge >= count).any()
            or len(np.unique(edge[0] * count + edge[1])) != count * count):
        raise ValueError("Expected a complete directed edge table with six one-hot relation columns")
    types = np.empty((count, count), dtype=int)
    types[edge[0], edge[1]] = encoded.argmax(axis=1)
    lines = [polyline(lane) for lane in points]
    minimum, maximum = points.min(axis=1), points.max(axis=1)
    pairs = np.triu(((minimum[:, None] <= maximum[None] + EPS)
                    & (minimum[None] <= maximum[:, None] + EPS)).all(axis=2), 1)
    found = []
    for i, j in np.argwhere(pairs):
        # Express both records in the stored i-to-j convention.
        labels = {types[i, j], REVERSE_RELATION.get(types[j, i], types[j, i])}
        known = [RELATIONS[label] for label in sorted(labels) if 1 <= label <= 4]
        for hit in crossings(lines[i], lines[j]):
            found.append({"lane_a": int(i), "lane_b": int(j), "existing_relations": known, **hit})
    return found


def sample_files(data, count, seed):
    eligible = defaultdict(dict)
    for path in sorted(data.glob("training.tfrecord-*.pkl")):
        source, partition, _ = path.stem.rsplit("_", 2)
        if partition == "0":
            eligible[source.split("_", 1)[0]].setdefault(source, path)
    if not eligible or max(map(len, eligible.values())) < count or len(eligible) < count:
        raise ValueError(f"Insufficient non-partitioned training scenes for {count} samples")
    first = next(shard for shard, files in eligible.items() if len(files) >= count)
    prefix = list(eligible[first].values())[:count]
    prefix_ids = {path.stem.rsplit("_", 2)[0] for path in prefix}
    separated = {
        shard: [path for source, path in items.items() if source not in prefix_ids]
        for shard, items in eligible.items()
    }
    rng = random.Random(seed)
    spread = [rng.choice(separated[shard]) for shard in rng.sample(
        [shard for shard, items in separated.items() if items], count)]
    return {"lexicographic_prefix": prefix, "one_per_source_shard": spread}


def summarize(files):
    distribution = Counter()
    overlap = Counter()
    examples = []
    scenes = []
    total_crossings = 0
    crossing_fractions = []
    for path in files:
        with path.open("rb") as handle:
            data = pickle.load(handle)
        if data["lg_type"] != 0:
            raise ValueError(f"Expected a non-partitioned scene: {path.name}")
        crossings_in_scene = analyze_scene(data)
        new = [point for point in crossings_in_scene if not point["existing_relations"]]
        total_crossings += len(crossings_in_scene)
        distribution[str(len(new)) if len(new) < 3 else "3+"] += 1
        crossing_fractions.extend([hit["t1"], hit["t2"]] for hit in new)
        for hit in crossings_in_scene:
            overlap.update(hit["existing_relations"] or ["new"])
        examples.extend({"scene": path.name, **hit} for hit in new[:max(0, 10 - len(examples))])
        scenes.append({"file": path.name, "lanes": data["num_lanes"], "crossings_all": len(crossings_in_scene),
                       "new_crossings": len(new),
                       "new_lane_pairs": len({(hit["lane_a"], hit["lane_b"]) for hit in new})})
    covered = len(files) - distribution["0"]
    rate = covered / len(files)
    return {"scenes": len(files), "with_new_crossing": covered, "coverage": rate,
            "feasibility": "high" if rate > .4 else "moderate" if rate >= .2 else "low",
            "distribution": {key: distribution[key] for key in ("0", "1", "2", "3+")},
            "all_crossings": total_crossings, "crossings_already_related": total_crossings - overlap["new"],
            "new_crossings": overlap["new"], "relation_overlap_nonexclusive": dict(overlap),
            "new_lane_pairs": sum(scene["new_lane_pairs"] for scene in scenes),
            "possible_lane_pairs": sum(scene["lanes"] * (scene["lanes"] - 1) // 2 for scene in scenes),
            "new_arc_fraction_quantiles_q25_q50_q75": (
                np.quantile(crossing_fractions, [.25, .5, .75], axis=0).tolist() if crossing_fractions else None),
            "examples": examples, "scene_results": scenes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "scenario_dreamer_ae_preprocess_waymo/train")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    results = {name: summarize(files) for name, files in sample_files(args.data, args.count, args.seed).items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps({"sampling_seed": args.seed, "cohorts": results}, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(args.output)
    for name, result in results.items():
        print(f"{name}: {result['with_new_crossing']}/{result['scenes']} ({result['coverage']:.1%})")


if __name__ == "__main__":
    main()
