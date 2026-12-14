"""Train/test scene-paired screening of topology-conditioned static pair occupancy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from utils.pyg_helpers import get_edge_index_complete_graph

NAMES = ("same_segment", "predecessor_or_successor", "lateral_neighbor", "other")
PILOT = ROOT / "experiments/road_prior_research/lateral_validation/protocol.json"


def scene_pairs(scene, protocol):
    lanes = np.asarray(scene["road_points"])
    full = scene["agent_states"][np.argmax(scene["agent_types"], axis=1) == 0]
    if len(full) < 2 or len(lanes) == 0:
        return [], {"insufficient_geometry_or_vehicle_support": 1}
    start = lanes[:, :-1, :]
    delta = np.diff(lanes, axis=1)
    length = np.linalg.norm(delta, axis=-1)
    tangent = delta / np.maximum(length[..., None], 1e-9)
    heading = full[:, 3:5] / np.maximum(np.linalg.norm(full[:, 3:5], axis=1, keepdims=True), 1e-9)
    delta_pos = full[:, None, None, :2] - start
    t = np.clip((delta_pos * tangent).sum(-1) / np.maximum(length, 1e-9), 0., 1.)
    offset = np.linalg.norm(delta_pos - t[..., None] * delta, axis=-1)
    agreement = np.einsum("ad,lsd->als", heading, tangent)
    cfg = protocol["assignment"]
    offset[(agreement < cfg["min_heading_cosine"]) | (length < 1e-6)] = np.inf
    dist = offset.min(-1)
    winner = dist.argmin(-1)
    runner_up = np.partition(dist, 1, axis=1)[:, 1] if len(lanes) > 1 else np.full(len(full), np.inf)
    best = dist[np.arange(len(full)), winner]
    assignable = (best <= cfg["max_offset_m"]) & (runner_up >= best + cfg["min_lane_margin_m"])
    segment = offset[np.arange(len(full)), winner].argmin(-1)
    axis = tangent[winner, segment]
    lanes_edges = get_edge_index_complete_graph(len(lanes))
    kind = np.zeros((len(lanes), len(lanes)), dtype=int)
    kind[lanes_edges[0], lanes_edges[1]] = np.argmax(scene["road_connection_types"], axis=1)
    cfg = protocol["pair_selection"]
    reasons = Counter(unassigned_vehicles=int((~assignable).sum()))
    features = []
    for i, j in zip(*np.triu_indices(len(full), k=1)):
        if not (assignable[i] and assignable[j]):
            reasons["unassigned_pair"] += 1
            continue
        separation = full[j, :2] - full[i, :2]
        distance = float(np.linalg.norm(separation))
        if not cfg["minimum_distance_m"] <= distance <= cfg["maximum_distance_m"]:
            reasons["out_of_range"] += 1
            continue
        if heading[i] @ heading[j] < cfg["minimum_heading_cosine"]:
            reasons["non_codirectional"] += 1
            continue
        a, b = winner[i], winner[j]
        edges = {kind[a, b], kind[b, a]}
        if a == b:
            relation = 0
        elif edges & {1, 2}:
            relation = 1
        elif edges & {3, 4}:
            relation = 2
        else:
            relation = 3
        mean_axis = axis[i] + axis[j]
        mean_axis /= max(np.linalg.norm(mean_axis), 1e-9)
        longitudinal = float(abs(separation @ mean_axis))
        lateral = float(abs(separation @ np.array([-mean_axis[1], mean_axis[0]])))
        speed = (full[i, 2] + full[j, 2]) / 2
        context = int(speed >= protocol["context_speed_cut_mps"]) * 2 + int(distance >= protocol["context_range_cut_m"])
        # Deliberately label from the observed displacement to expose a geometric shortcut.
        heuristic = int(np.searchsorted([1.5, 3.0, 5.0], lateral, side="right"))
        u = int(np.searchsorted(protocol["longitudinal_bin_edges_m"], longitudinal, side="right") - 1)
        v = int(np.searchsorted(protocol["lateral_bin_edges_m"], lateral, side="right") - 1)
        features.append((context, relation, heuristic, u, v))
    return features, dict(reasons)


def probabilities(train, protocol):
    rng = np.random.default_rng(protocol["seed"])
    dims = (len(protocol["longitudinal_bin_edges_m"]) - 1, len(protocol["lateral_bin_edges_m"]) - 1)
    all_counts = np.full((4, *dims), .5)
    tagged = {key: np.zeros((4, 4, *dims)) for key in ("topology", "placebo", "geometry")}
    context, relation, geometry, u, v = np.asarray(train).T
    shuffled = relation.copy()
    for level in range(4):
        ix = np.flatnonzero(context == level)
        shuffled[ix] = rng.permutation(relation[ix])
    np.add.at(all_counts, (context, u, v), 1)
    coarse = all_counts / all_counts.sum(axis=(1, 2), keepdims=True)
    for key, categories in (("topology", relation), ("placebo", shuffled), ("geometry", geometry)):
        counts = tagged[key]
        np.add.at(counts, (context, categories, u, v), 1)
        counts += protocol["model_prior_mass"] * coarse[:, None]
        tagged[key] = counts / counts.sum(axis=(2, 3), keepdims=True)
    return coarse, tagged


def load_group(names, split, protocol):
    dataset = ROOT / "scenario_dreamer_ae_preprocess_waymo" / split
    rows = []
    for name in names:
        with (dataset / name).open("rb") as stream:
            scene = pickle.load(stream)
        rows.append(scene_pairs(scene, protocol))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False)
    start = time.perf_counter()
    protocol_path = HERE / "topology_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    cohort = json.loads(PILOT.read_text(encoding="utf-8"))
    train_names = cohort["fit_real"][:12] if args.smoke else cohort["fit_real"]
    eval_names = cohort["validation_real"][:4] if args.smoke else cohort["validation_real"]
    if {x.rsplit("_", 2)[0] for x in train_names} & {x.rsplit("_", 2)[0] for x in eval_names}:
        raise ValueError("Evaluation overlaps source WOMD training contexts")
    train_rows = load_group(train_names, "train", protocol)
    test_rows = load_group(eval_names, "test", protocol)
    train = [pair for features, _ in train_rows for pair in features]
    coarse, tagged = probabilities(train, protocol)
    rows = []
    for name, (features, reasons) in zip(eval_names, test_rows, strict=True):
        row = {"scene": name, "pairs": len(features), "relations": {}, "exclusions": reasons}
        if features:
            context, relation, geometry, u, v = np.asarray(features).T
            row["relations"] = dict(Counter(NAMES[i] for i in relation))
            probs = {"context": coarse[context, u, v],
                     **{key: table[context, geometry if key == "geometry" else relation, u, v]
                        for key, table in tagged.items()}}
            row["score"] = {key: float(np.log(val).mean()) for key, val in probs.items()}
        rows.append(row)
    supported = [row for row in rows if row["pairs"]]
    if not supported:
        raise ValueError("No supported evaluation pairs")
    rng = np.random.default_rng(protocol["seed"] + 1)
    n = len(supported)
    # Same WOMD recording may contribute multiple snapshots. Resample whole recordings.
    ids = [row["scene"].rsplit("_", 2)[0] for row in supported]
    grouped = [np.flatnonzero(np.asarray(ids) == key) for key in sorted(set(ids))]
    draws = rng.integers(len(grouped), size=(protocol["bootstrap_replicates"], len(grouped)))
    group_sizes = np.array([len(group) for group in grouped])
    contrasts = {}
    for control in ("context", "placebo", "geometry"):
        delta = np.array([row["score"]["topology"] - row["score"][control] for row in supported])
        group_delta = np.array([delta[group].sum() for group in grouped])
        wins, losses = int((group_delta > 0).sum()), int((group_delta < 0).sum())
        bootstrap = group_delta[draws].sum(1) / group_sizes[draws].sum(1)
        contrasts[control] = {"gain_nat_per_pair": float(delta.mean()),
                              "ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
                              "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.}
    tests = [contrasts[key] for key in ("context", "placebo")]
    previous = 0.
    for rank, result in enumerate(sorted(tests, key=lambda item: item["p"])):
        previous = max(previous, min(1., result["p"] * (2 - rank)))
        result["holm_p"] = previous
    go = n >= 30 and all(x["holm_p"] < .05 and x["gain_nat_per_pair"] >= .10 for x in tests)
    report = {"status": "GO_FOR_GATE_DESIGN" if go else "HOLD", "train_scenes": len(train_rows),
              "train_pairs": len(train), "test_scenes": len(rows), "supported_test_scenes": n,
              "supported_recordings": len(grouped), "test_pairs": sum(row["pairs"] for row in rows),
              "train_relation_counts": dict(Counter(NAMES[pair[1]] for pair in train)),
              "test_relation_counts": dict(sum((Counter(row["relations"]) for row in rows), Counter())),
              "contrasts": contrasts, "rows": rows, "peak_gpu_mib": 0, "elapsed_seconds": time.perf_counter() - start,
              "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), protocol_path, PILOT)}}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "completion.json").write_text(json.dumps({"complete": True, "test_scenes": len(rows)}), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
