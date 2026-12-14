"""Freeze and generate one shared candidate cache using the native model."""

import argparse
from hashlib import sha256
import pickle
import random
import tempfile
from pathlib import Path

import numpy as np

from trace import OUT, PILOT, ACQUISITION, OVERRIDES, baseline_loading, encode, prepare, scene_input, torch, load, save, evaluate, diagnose, wrapped
from map_adapter import choose_reference

SEEDS = (261213, 261214, 261215)
K = 4


def protocol():
    from scipy.stats import rankdata
    old = load(PILOT.parent / "same_map_pipeline_v1" / "SCENE_SELECTION.json")
    geometry = load(PILOT.parent / "same_map_pipeline_v1" / "candidate_geometry.json")
    used = {r["scenario_id"] for r in load(PILOT / "PILOT_PROTOCOL.json")["selection"]["selected"]}
    used.add(old["selected"]["scenario_id"])
    keep = [r for r in geometry["records"] if r["scenario_id"] in old["groups"]["A"] and
            r["scenario_id"] not in used and r["real_vehicles_supported"] >= 2]
    raw = np.asarray([[r["real_vehicles_in_crop"], r["real_vehicles_supported"],
                       len(r["full_boundary_lane_ids"])] for r in keep])
    rank = rankdata(raw, axis=0) / len(keep)
    order = [int(np.argmin(np.linalg.norm(rank - .5, axis=1)))]
    for _ in range(63):
        d = np.linalg.norm(rank[:, None] - rank[order][None], axis=2).min(axis=1)
        d[order] = -1
        order.append(int(d.argmax()))
    selected = []
    for j, i in enumerate(order):
        r = keep[i]
        selected.append({"scenario_id": r["scenario_id"], "ordinal": r["record_index"],
                         "frame": r["frame_index"], "partition": "tuning" if j % 4 == 0 else "development_evaluation",
                         "features": raw[i].tolist()})
    spec = {"phase": "pre_registered", "frozen_overrides": OVERRIDES, "basis": "previously vetted shard 00003 Scenario windows",
            "seeds": list(SEEDS), "K": K, "candidate_model": "native lane_conditioned, one batch of 4 for each window-seed. No weights, model architecture or Hydra configuration changed.",
            "selection": {"eligible": len(keep), "method": "A, >=2 supported boxes at current frame, exclude anchor and historical eight. Rank three observable source features; center then maximin. Every fourth window is tuning.", "selected": selected},
            "run_order": "First eight windows are the pre-experiment prefix. Cache complete candidate pools and freeze C0 rollup before full-cohort tuning/evaluation.",
            "controls": {"C0": "first native sample", "C1": "uniform index with SHA256 domain separation", "C2": "minimum total positive OBB intersection area",
                         "C3": "lexicographic any collision then total area", "C4": "hard zero-collision priority where feasible; area and boundary penalty combined on grid",
                         "B": "boundary-only", "D": "maximum minimum OBB gap (distance only)"},
            "qualification": {"minimum_supported_boxes_for_each_candidate": 2, "cross_candidate_coverage_range_max": .35,
                              "on_unavailable_boundary": "C4 uses C3, B uses C0; retain all windows", "geometry_overlap_m2": .0001},
            "joint_grid_boundary_weight": [.25, 1., 4.],
            "tune_rule": "minimize among tuning windows lexicographically collision scenario rate, total area, supported crossing, and absolute departure in support; conservative lowest weight tie",
            "statistical_unit": "Scenario, seeds nested. Actual parent log is unknown.",
            "bootstrap": {"reps": 2000, "seed": 261217, "interval": "paired percentile 95%, generated seeds averaged in each window"},
            "decision": {"collision": "C3 must improve paired scenario collision and area over C0,C1,D; intervals excluding zero for superiority claims",
                         "joint": "strictly improve with paired support on collision vs B and boundary crossing vs C3, no coverage degradation, disallow selecting on missing labels",
                         "preservation": "flag JSD increases above 0.03 bits on any preregistered observable or >10% relative scene histogram diversity loss as development thresholds",
                         "danger": "current-snapshot kinematic proxy only, .05–1.5m OBB gap and closing projection TTC <3s; closed loop not measured"}}
    save(OUT / "EXPERIMENT_PROTOCOL.json", spec)


def score_geometry(out, labels, lanes, frame, ref):
    good = (np.isfinite(out).all(axis=1) & (out[:, 5:7] > 0).all(axis=1) & (out[:, 2] >= 0) &
            (np.linalg.norm(out[:, 3:5], axis=1) > .1) & (np.abs(out[:, :2]) <= 32.00001).all(axis=1))
    if not good.all() or len(np.unique(out, axis=0)) != len(out):
        raise ValueError("Invalid or duplicate native decoder row")
    vehicles = [{"id": i, "type": 1, "world": frame.inverse(a[:2]).tolist(),
                 "yaw": wrapped(np.arctan2(a[4], a[3]) - frame.angle),
                 "speed": float(a[2]), "length": float(a[5]), "width": float(a[6]), "ego": i == 0}
                for i, a in enumerate(out) if labels[i] == 0]
    return diagnose(evaluate(vehicles, lanes, frame, 32, ref), frame)


def generate():
    gate = load(OUT / "logs" / "trace_comparison.json")
    if not gate["passed_numeric_gate"]:
        raise RuntimeError("Numeric gate blocked 64-window candidate generation")
    spec = load(OUT / "EXPERIMENT_PROTOCOL.json")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = baseline_loading.config(OVERRIDES)
    model = baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    manifest = load(ACQUISITION / "RECORD_MANIFEST.json")["records"]
    for s in spec["selection"]["selected"]:
        sid, ordinal = s["scenario_id"], s["ordinal"]
        home = OUT / "candidate_cache" / sid
        if all((home / f"{seed}.json").is_file() for seed in SEEDS):
            continue
        lanes, actors, ego, frame, index = scene_input(manifest[ordinal])
        assert index == s["frame"]
        reference = choose_reference(ego, lanes)
        graph, a, l, mat = prepare(lanes, actors, ego, cfg.ae.dataset)
        observed_path = home / "observed.json"
        if not observed_path.is_file():
            real = [r for r in actors if r["type"] == 1 and np.max(np.abs(frame.forward(r["world"]))) < 32.]
            matched_world = frame.inverse(a[graph["agent"].type[:, 0].numpy().astype(bool), :2])
            d = np.linalg.norm(matched_world[:, None] - np.asarray([x["world"] for x in real])[None], axis=-1)
            assert d.min(axis=1).max() < 1e-7 and len(set(d.argmin(axis=1))) == len(d)
            admit = [real[i] for i in d.argmin(axis=1)]
            save(observed_path, {"full": diagnose(evaluate(real, lanes, frame, 32, reference), frame),
                                 "matched": diagnose(evaluate(admit, lanes, frame, 32, reference), frame),
                                 "map_input": l.tolist(), "relations": mat.tolist()})
        condition = encode(model, graph, ordinal)
        condition_hash = sha256(condition["lane_mu"].tobytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="womd_K4_") as temp:
            for k in range(K):
                (Path(temp) / f"validation.tfrecord-00003-of-00150_{ordinal}_0_{index}_{k}.pkl").write_bytes(pickle.dumps(condition))
            for seed in SEEDS:
                target = home / f"{seed}.json"
                if target.exists():
                    continue
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                try:
                    raw = model.generate(mode="lane_conditioned", num_samples=K, batch_size=K,
                                         conditioning_path=temp, return_samples=True, cache_samples=False, visualize=False)
                    assert len(raw) == K
                    candidates = []
                    for k, sample in enumerate(raw.values()):
                        out, labels = sample["agent_states"], sample["agent_types"].argmax(axis=1)
                        assert len(out) == len(a) and np.isfinite(sample["road_points"]).all()
                        candidates.append({"index": k, "metrics": score_geometry(out, labels, lanes, frame, reference),
                                           "all_native_agent_states": out.tolist(), "classes": labels.tolist(),
                                           "decoded_lane_points": sample["road_points"].tolist()})
                    save(target, {"scenario_id": sid, "ordinal": ordinal, "seed": seed,
                                  "condition_sha256": condition_hash, "candidates": candidates})
                    print("COMPLETE", ordinal, seed, len(a), len(l), [c["metrics"]["collision_pair_count"] for c in candidates], flush=True)
                except Exception as e:
                    save(OUT / "failure_cases" / f"generation_{sid}_{seed}.json", {"error": repr(e), "ordinal": ordinal, "seed": seed})
                    raise


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "register":
        protocol()
    else:
        generate()
