"""Build directed centerline-crossing labels for the frozen Waymo probe."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
import random

import numpy as np

from analyze_conflict_points import ROOT, analyze_scene


PHASE1 = ROOT / "experiments/phase1_conflict_embedding/coverage.json"
PHASE2 = ROOT / "experiments/phase2_crossing_probe"
DATA = ROOT / "scenario_dreamer_ae_preprocess_waymo/train"
SEED = 47


def source_shard(filename):
    return filename.split("_", 1)[0]


def load_scene(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def select_splits(data, coverage, limit):
    cohorts = coverage["cohorts"]
    evaluations = cohorts["one_per_source_shard"]["scene_results"]
    eval_files = [row["file"] for row in evaluations]
    eval_shards = {source_shard(name) for name in eval_files}
    prefix_files = {row["file"] for row in cohorts["lexicographic_prefix"]["scene_results"]}
    if coverage["sampling_seed"] != SEED or len(eval_files) != 50 or len(eval_shards) != 50:
        raise ValueError("Expected the 50 fixed Phase 1 evaluation scenes on distinct shards")
    if prefix_files.intersection(eval_files):
        raise ValueError("The fixed evaluation cohort overlaps the Phase 1 prefix")

    candidates = defaultdict(list)
    for path in sorted(data.glob("training.tfrecord-*.pkl")):
        shard = source_shard(path.name)
        if shard not in eval_shards:
            candidates[shard].append(path)

    rng = random.Random(SEED)
    shards = sorted(candidates)
    rng.shuffle(shards)
    for paths in candidates.values():
        rng.shuffle(paths)

    train_files = []
    skipped = 0
    while shards and len(train_files) < limit:
        remaining = []
        for shard in shards:
            paths = candidates[shard]
            while paths:
                path = paths.pop()
                if load_scene(path)["lg_type"] == 0:
                    train_files.append(path.name)
                    break
                skipped += 1
            if len(train_files) == limit:
                break
            if paths:
                remaining.append(shard)
        shards = remaining

    if len(train_files) != limit:
        raise ValueError(f"Found {len(train_files)} non-partitioned training scenes, need {limit}")
    split = {
        "seed": SEED,
        "data_dir": data.as_posix(),
        "evaluation_cohort": "one_per_source_shard",
        "train": [{"file": name, "source_shard": source_shard(name)} for name in train_files],
        "eval": [{"file": name, "source_shard": source_shard(name)} for name in eval_files],
    }
    return split, skipped


def label_edges(scene, hits):
    edge_index = np.asarray(scene["edge_index_lane_to_lane"], dtype=np.int64)
    num_lanes = int(scene["num_lanes"])
    columns = np.empty((num_lanes, num_lanes), dtype=np.intp)
    columns[tuple(edge_index)] = np.arange(edge_index.shape[1])
    cross = np.zeros(edge_index.shape[1], dtype=np.uint8)
    t1 = np.zeros(cross.shape, dtype=np.float32)
    t2 = np.zeros_like(t1)
    multipoint = np.zeros(cross.shape, dtype=np.uint16)

    groups = defaultdict(list)
    for hit in hits:
        groups[hit["lane_a"], hit["lane_b"]].append(hit)
    for (i, j), points in groups.items():
        hit = max(points, key=lambda p: (p["t1"] + p["t2"], p["t1"], p["t2"]))
        forward, reverse = columns[i, j], columns[j, i]
        cross[[forward, reverse]] = 1
        t1[[forward, reverse]] = [hit["t1"], hit["t2"]]
        t2[[forward, reverse]] = [hit["t2"], hit["t1"]]
        multipoint[[forward, reverse]] = len(points)

    return {"edge_index": edge_index, "cross": cross, "t1": t1, "t2": t2,
            "multipoint": multipoint}


def verify_edges(labels, num_lanes):
    edge = labels["edge_index"]
    np.testing.assert_equal(edge.shape, (2, num_lanes**2))
    rows, cols = edge
    columns = np.empty((num_lanes, num_lanes), dtype=np.intp)
    columns[rows, cols] = np.arange(edge.shape[1])
    reverse = columns[cols, rows]
    np.testing.assert_array_equal(labels["cross"], labels["cross"][reverse])
    np.testing.assert_array_equal(labels["t1"], labels["t2"][reverse])
    np.testing.assert_array_equal(labels["multipoint"], labels["multipoint"][reverse])
    np.testing.assert_array_equal(labels["cross"], labels["multipoint"] > 0)
    assert not labels["cross"][rows == cols].any()
    for key in ("t1", "t2"):
        positive = labels[key][labels["cross"] == 1]
        assert np.all((positive > 0) & (positive < 1))


def verify_geometry(labels, hits):
    # Compare the chosen hit to an independently sorted list for each ordered edge.
    expected = {}
    counts = Counter()
    for hit in sorted(hits, key=lambda h: (h["t1"] + h["t2"], h["t1"], h["t2"])):
        i, j = hit["lane_a"], hit["lane_b"]
        expected[i, j] = (hit["t1"], hit["t2"])
        expected[j, i] = (hit["t2"], hit["t1"])
        counts.update(((i, j), (j, i)))
    for index, pair in enumerate(map(tuple, labels["edge_index"].T)):
        assert labels["cross"][index] == (pair in expected)
        assert labels["multipoint"][index] == counts[pair]
        actual = (labels["t1"][index], labels["t2"][index])
        np.testing.assert_allclose(actual, expected.get(pair, (0, 0)), rtol=0, atol=3e-8)


def json_write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def process_scene(data, output, entry, check_geometry):
    filename = entry["file"]
    path = data / filename
    scene = load_scene(path)
    if scene["lg_type"] != 0:
        raise ValueError(f"Locked manifest contains a partitioned scene: {path}")
    num_lanes = int(scene["num_lanes"])
    if np.shape(scene["road_points"]) != (num_lanes, 20, 2):
        raise ValueError(f"Expected [L,20,2] centerlines: {path}")
    hits = analyze_scene(scene)
    labels = label_edges(scene, hits)
    verify_edges(labels, num_lanes)
    target = output / path.with_suffix(".npz").name
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **labels, filename=filename, source_path=path.as_posix(),
                            num_lanes=num_lanes, lg_type=0)
    temporary.replace(target)
    if check_geometry:
        with np.load(target, allow_pickle=False) as saved:
            verify_geometry(saved, analyze_scene(scene))

    new_pairs = {(hit["lane_a"], hit["lane_b"]) for hit in hits if not hit["existing_relations"]}
    positives = int(labels["cross"].sum())
    return {**entry, "num_lanes": num_lanes, "directed_edges": num_lanes**2,
            "directed_positive_edges": positives, "positive_pairs": positives // 2,
            "multipoint_pairs": int((labels["multipoint"] > 1).sum()) // 2,
            "new_positive_pairs": len(new_pairs), "crossing_points": len(hits)}


def summarize(rows):
    def field(name):
        return np.array([row[name] for row in rows], dtype=np.int64)

    edges = field("directed_edges")
    positive = field("directed_positive_edges")
    points = field("crossing_points")
    pairs = field("positive_pairs")
    multipoint = field("multipoint_pairs")
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, len(rows), size=(10_000, len(rows)))

    def ci95(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()

    return {
        "scenes": len(rows),
        "source_shards": len({row["source_shard"] for row in rows}),
        "directed_edges": int(edges.sum()),
        "directed_positive_edges": int(positive.sum()),
        "positive_edge_rate": float(positive.sum() / edges.sum()),
        "positive_edge_rate_ci95": ci95(positive[resamples].sum(axis=1) / edges[resamples].sum(axis=1)),
        "mean_scene_positive_edge_rate": float((positive / edges).mean()),
        "mean_scene_positive_edge_rate_ci95": ci95((positive / edges)[resamples].mean(axis=1)),
        "crossing_points": int(points.sum()),
        "new_positive_pairs": int(field("new_positive_pairs").sum()),
        "positive_pairs": int(pairs.sum()),
        "multipoint_pairs": int(multipoint.sum()),
        "mean_multipoint_pairs_per_scene": float(multipoint.mean()),
        "mean_multipoint_pairs_per_scene_ci95": ci95(multipoint[resamples].mean(axis=1)),
        "mean_crossing_points_per_scene": float(points.mean()),
        "mean_crossing_points_per_scene_ci95": ci95(points[resamples].mean(axis=1)),
        "scene_crossing_point_histogram": dict(sorted(Counter(points.tolist()).items())),
        "scene_positive_pair_histogram": dict(sorted(Counter(pairs.tolist()).items())),
        "scene_results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--coverage", type=Path, default=PHASE1)
    parser.add_argument("--output", type=Path, default=PHASE2 / "labels",
                        help="Use a separate output directory to create a new locked split.")
    parser.add_argument("--limit", type=int, default=500, help="Number of training scenes.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    input_files = [Path(__file__).with_name("analyze_conflict_points.py"), args.coverage,
                   PHASE2 / "PHASE2_PROMPTS.md", ROOT / "cfgs/dataset/waymo_base.yaml",
                   ROOT / "cfgs/model/waymo_autoencoder.yaml"]
    source_hashes = {path.resolve().as_posix(): sha256(path.read_bytes()).hexdigest() for path in input_files}
    data = args.data.resolve()
    output = args.output.resolve()
    manifest = output / "split.json"
    locked = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    if locked is not None and len(locked["train"]) != args.limit:
        parser.error(f"{manifest} is already locked; choose a different --output directory")
    coverage = json.loads(args.coverage.read_text(encoding="utf-8-sig"))
    split, skipped = select_splits(data, coverage, args.limit)
    train_shards = {row["source_shard"] for row in split["train"]}
    eval_shards = {row["source_shard"] for row in split["eval"]}
    assert not train_shards.intersection(eval_shards)

    output.mkdir(parents=True, exist_ok=True)
    if locked is not None and locked != split:
        parser.error(f"{manifest} is already locked; choose a different --output directory")
    for entry in split["eval"]:
        if not (data / entry["file"]).is_file():
            raise FileNotFoundError(data / entry["file"])

    eval_sample = set(random.Random(SEED).sample([row["file"] for row in split["eval"]], 5))
    summary = {}
    for name in ("eval", "train"):
        rows = []
        for index, entry in enumerate(split[name], 1):
            rows.append(process_scene(data, output, entry, entry["file"] in eval_sample))
            if index % 50 == 0 or index == len(split[name]):
                print(f"{name}: processed {index}/{len(split[name])}", flush=True)
        summary[name] = summarize(rows)
        print(f"{name}: directed positive edge rate {summary[name]['positive_edge_rate']:.4%}", flush=True)
        if name == "eval" and not 0.06 <= summary[name]["positive_edge_rate"] <= 0.08:
            raise ValueError("Evaluation positive edge rate is outside the expected 6–8%")

    assert all(sha256(Path(path).read_bytes()).hexdigest() == digest
               for path, digest in source_hashes.items()), "A source input changed during labeling"
    summary.update({
        "target": "all transverse interior crossings, including pairs with existing relations",
        "negative_arc_value": 0,
        "multipoint_selection": "maximize t1+t2, then t1, then t2 in lane_a < lane_b order",
        "bootstrap": {"unit": "scene", "replicates": 10_000, "seed": SEED, "interval": "percentile"},
        "training_partition_candidates_skipped": skipped,
        "source_sha256": source_hashes,
        "checks": {
            "eval_rate_6_to_8_percent": True,
            "geometry_checked_eval_files": sorted(eval_sample),
            "reverse_arcs_swap": True,
            "edge_count_equals_num_lanes_squared": True,
            "train_eval_shards_disjoint": True,
        },
    })
    if not manifest.exists():
        json_write(manifest, split)
    json_write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
