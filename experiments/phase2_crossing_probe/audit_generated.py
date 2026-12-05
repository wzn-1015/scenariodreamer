"""Compare geometry-conditioned cached samples and audit baseline rollout strata."""

from collections import defaultdict
import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import random

import numpy as np

from probe_model import HERE, ROOT, analyze_scene, load_scene
from utils import metrics_helpers as mh


SEED = 47
OFFICIAL = ROOT / "checkpoints/scenario_dreamer_ldm_large_waymo/initial_scene_samples"
BASELINE = ROOT / "runs/baseline_20261201"
ROLL_OUT = ROOT / "metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles"


def crossing_hits(raw):
    graph = dict(raw)
    n = graph["num_lanes"]
    graph.setdefault("edge_index_lane_to_lane", np.indices((n, n)).reshape(2, -1))
    if "road_connection_types" not in graph:
        # Simulator pickles carry a DiGraph. This audit only uses geometry.
        graph["road_connection_types"] = np.eye(6, dtype=np.uint8)[np.eye(n, dtype=int).ravel() * 5]
    return analyze_scene(graph)


def paired_ci(control, selected):
    delta = np.asarray(selected, dtype=float) - np.asarray(control, dtype=float)
    sample = np.random.default_rng(SEED).integers(0, len(delta), size=(10_000, len(delta)))
    return np.quantile(delta[sample].mean(axis=1), [0.025, 0.975]).tolist()


def route_strata():
    with (BASELINE / "idm_seed0_scenes.csv").open(newline="", encoding="utf-8-sig") as f:
        rollouts = list(csv.DictReader(f))
    rows = []
    for row in rollouts:
        env = load_scene(ROLL_OUT / row["scene"])
        hits = crossing_hits({**env, "road_points": env["lanes"]})
        route = set(env["route_lane_indices"])
        route_hits = {(hit["lane_a"], hit["lane_b"]) for hit in hits
                      if (hit["lane_a"] in route) ^ (hit["lane_b"] in route)}
        rows.append({"file": row["scene"], "route_crossing_pairs": len(route_hits),
                     **{key: float(row[key]) for key in ("collision", "off_route", "completed", "progress")}})
    assert len(rows) == 75 and sum(row["collision"] for row in rows) == 26
    result = {}
    rng = np.random.default_rng(SEED)
    for key, group in (("no_route_crossing", [r for r in rows if not r["route_crossing_pairs"]]),
                       ("route_crossing", [r for r in rows if r["route_crossing_pairs"]])):
        if not group:
            result[key] = {"scenes": 0}
            continue
        collision = np.array([r["collision"] for r in group])
        bootstrap = rng.choice(collision, size=(10_000, len(group))).mean(axis=1)
        result[key] = {"scenes": len(group), "collisions": int(collision.sum()),
                       "collision_rate": float(collision.mean()),
                       "collision_rate_ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
                       **{key: float(np.mean([r[key] for r in group]))
                          for key in ("off_route", "completed", "progress")}}
    return result, rows


def metrics(scenes, reference):
    with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
        return {**mh.compute_agent_metrics(scenes, reference),
                **dict(zip(("route_length_mean", "route_length_std"), mh.compute_route_length(scenes))),
                **dict(zip(("endpoint_dist_mean", "endpoint_dist_std"), mh.compute_endpoint_dist(scenes)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "phase3_geometry_pilot")
    parser.add_argument("--pool", type=int, default=2048)
    args = parser.parse_args()
    rng = random.Random(SEED)
    paths = rng.sample(sorted(OFFICIAL.glob("*.pkl")), args.pool)
    cutoff = len(paths) // 2
    arms = {"control": defaultdict(list), "conditioned": defaultdict(list)}
    records = []
    for index, path in enumerate(paths):
        raw = load_scene(path)
        hits = crossing_hits(raw)
        unified = mh.convert_data_to_unified_format(raw, "waymo")
        stratum = (raw["num_lanes"], raw["num_agents"], int(raw["map_id"]))
        pairs = len({(hit["lane_a"], hit["lane_b"]) for hit in hits})
        arm = "control" if index < cutoff else "conditioned"
        eligible = bool(len(unified["G"]) and len(unified["vehicles"]))
        if eligible and (arm == "control" or pairs > 0):
            arms[arm][stratum].append((path.name, pairs, unified))
        records.append({"file": path.name, "arm": arm, "crossing_pairs": pairs,
                        "eligible": eligible, "stratum": stratum})
        if (index + 1) % 512 == 0:
            print(f"Scanned {index + 1}/{len(paths)} cached LDM samples", flush=True)

    matched = []
    for stratum in sorted(arms["control"].keys() & arms["conditioned"].keys()):
        matched.extend(zip(arms["control"][stratum], arms["conditioned"][stratum]))
    control, selection = map(list, zip(*matched))
    references = list(dict.fromkeys(load_scene(ROOT / "metadata/waymo_eval_set.pkl")["files"]))
    ref_names = rng.sample(references, len(matched))
    holdout_data = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    refs = [mh.convert_data_to_unified_format(load_scene(holdout_data / name), "waymo_gt") for name in ref_names]
    groups = {"control": control, "conditioned": selection}
    result = {
        "seed": SEED, "pool": len(paths), "matched_pairs": len(matched),
        "gate": "at least one transverse centerline crossing",
        "reference_waymo_test_files": ref_names, "candidates": records,
        "paired_files": [[a[0], b[0]] for a, b in matched],
    }
    for name, rows in groups.items():
        pool = [row for row in records if row["arm"] == name]
        valid = [row for row in pool if row["eligible"]]
        result[name] = {"candidate_pool": len(pool), "eligible_before_gate": len(valid),
                        "positive_in_eligible_pool": sum(row["crossing_pairs"] > 0 for row in valid),
                        "crossing_coverage": float(np.mean([row[1] > 0 for row in rows])),
                        "mean_crossing_pairs": float(np.mean([row[1] for row in rows])),
                        **metrics([row[2] for row in rows], refs)}
    result["coverage_delta_ci95"] = paired_ci([a[1] > 0 for a in control], [b[1] > 0 for b in selection])
    result["mean_crossing_pairs_delta_ci95"] = paired_ci([a[1] for a in control], [b[1] for b in selection])
    print("Finished initial-geometry and realism comparison; auditing existing IDM rollouts", flush=True)
    result["rollout_strata"], result["rollout_rows"] = route_strata()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("matched_pairs", "control", "conditioned", "rollout_strata")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
