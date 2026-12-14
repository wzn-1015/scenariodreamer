"""Run exactly one native lane-conditioned Scenario Dreamer sample."""

from collections import Counter
from pathlib import Path
import json
import math
import pickle
import random
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

from map_adapter import (ACQUISITION, HERE, ROOT, Frame, choose_reference, evaluate, footprint_overlaps,
                         original_map, read_scenario, shuffled_semantics, snapshot, vehicle_lanes, wrapped)
from select_scene import save

sys.path.insert(0, str(ROOT))
from experiments.rule_conflict_placement import baseline_loading

import torch
from torch_geometric.data import Batch
from datasets.waymo.dataset_autoencoder_waymo import WaymoDatasetAutoEncoder
from utils.data_helpers import modify_agent_states, unnormalize_scene
from utils.geometry import apply_se2_transform
from utils.lane_graph_helpers import get_compact_lane_graph
from utils.pyg_helpers import get_edge_index_complete_graph, get_edge_index_bipartite


def lane_graph(lanes):
    # Mirrors process_lanegraph() field conversion, while the official AE methods
    # below perform compaction, coordinate transform, crop and graph tensorization.
    allowed = vehicle_lanes(lanes)
    graph = {"lanes": {k: v.points.copy() for k, v in allowed.items()}}
    for output, field, nested in (
        ("pre_pairs", "entry_lanes", False), ("suc_pairs", "exit_lanes", False),
        ("left_pairs", "left_neighbors", True), ("right_pairs", "right_neighbors", True),
    ):
        graph[output] = {}
        for key, lane in allowed.items():
            linked = [int(item["feature_id"] if nested else item) for item in lane.data.get(field, [])]
            graph[output][key] = [idx for idx in linked if idx in allowed]
    return graph


def prepare(lanes, actors, ego, cfg):
    dataset = object.__new__(WaymoDatasetAutoEncoder)
    dataset.cfg, dataset.mode, dataset.preprocess = cfg, "eval", True
    transform = {"center": np.array(ego["world"], dtype=float), "yaw": ego["yaw"]}
    graph = get_compact_lane_graph({"lane_graph": lane_graph(lanes)})
    graph = dataset.get_lane_graph_within_fov(dataset.normalize_compact_lane_graph(graph, transform))
    if not graph["lanes"]:
        raise ValueError("Official AE crop is empty")
    points, pred, succ, left, right, nl = dataset.get_road_points_adj(graph)
    matrix = np.zeros((nl, nl), dtype=np.int64)
    for adj, code in ((right, 4), (left, 3), (succ, 2), (pred, 1)):
        matrix[adj != 0] = code
    np.fill_diagonal(matrix, 5)
    selected = [a for a in actors if a["type"] == 1 or not cfg.generate_only_vehicles]
    states = np.array([[*a["world"], *a["velocity"], a["yaw"], a["length"], a["width"], 1.]
                       for a in selected], dtype=float)
    labels = np.eye(5)[[a["type"] for a in selected]]
    states, labels = dataset.get_agents_within_fov(states, labels, transform)
    if len(states) == 0 or not np.allclose(states[0, :2], 0, atol=1e-8):
        raise ValueError("Ego missing from official AE crop")
    if cfg.remove_offroad_agents:
        states, labels = dataset.remove_offroad_agents(states, labels, graph["lanes"])
    states = modify_agent_states(states)[:, :7]
    na = len(states)
    edges = get_edge_index_complete_graph(nl)
    src, dst = edges.numpy()
    # The official tensorizer normalizes the arrays in place.
    payload = {"road_points": points.copy(), "agent_states": states.copy(), "agent_types": labels[:, 1:4],
               "edge_index_lane_to_lane": edges,
               "edge_index_lane_to_agent": get_edge_index_bipartite(nl, na),
               "edge_index_agent_to_agent": get_edge_index_complete_graph(na),
               "road_connection_types": np.eye(6)[matrix[dst, src]],
               "num_lanes": nl, "num_agents": na, "lg_type": 0}
    pyg = dataset.get_data(payload, 0)
    return pyg, states, points, matrix


def nocturne_flag(index):
    key = f"tfrecord-00003-of-00150_{index}"
    return int(any(key in pickle.loads((ROOT / f"metadata/nocturne_{split}_filenames.pkl").read_bytes())
                   for split in ("train", "val")))


def unpack_norm(pyg, cfg):
    return unnormalize_scene(pyg["agent"].x.clone(), pyg["lane"].x.clone(), cfg.fov,
                             cfg.min_speed, cfg.max_speed, cfg.min_length, cfg.max_length,
                             cfg.min_width, cfg.max_width, cfg.min_lane_x, cfg.max_lane_x,
                             cfg.min_lane_y, cfg.max_lane_y)


def create_condition(model, pyg, index):
    batch = Batch.from_data_list([pyg]).to("cuda")
    with torch.inference_mode():
        a, l, sa, sl = model.autoencoder.model.forward_encoder(batch, return_stats=True)
        modified = batch.clone()
        # A direct check that present agent feature values do not leak into lane_mu.
        modified["agent"].x[:, :5] = 0
        _, l_perturbed, _, _ = model.autoencoder.model.forward_encoder(modified, return_stats=True)
    difference = float((l - l_perturbed).abs().max())
    if difference > 1e-6 or not torch.isfinite(l).all():
        raise ValueError(f"Unexpected lane latent dependence on agent features: {difference}")
    result = {"idx": 0, "scene_type": 0, "nocturne_compatible": nocturne_flag(index),
              "agent_mu": a.cpu().numpy(), "lane_mu": l.cpu().numpy(),
              "agent_log_var": sa.cpu().numpy(), "lane_log_var": sl.cpu().numpy(),
              "agent_states": pyg["agent"].x.numpy(), "road_points": pyg["lane"].x.numpy()}
    for name, edge in (("lane_to_lane", ("lane", "to", "lane")),
                       ("lane_to_agent", ("lane", "to", "agent")),
                       ("agent_to_agent", ("agent", "to", "agent"))):
        result[f"edge_index_{name}"] = pyg[edge].edge_index.numpy()
    return result, difference


def summarize(rows):
    fields = {
        "length_m": [r["length"] for r in rows], "width_m": [r["width"] for r in rows],
        "speed_mps": [r["speed"] for r in rows], "heading_world_rad": [r["yaw"] for r in rows],
        "nearest_neighbor_m": [r["nearest_neighbor_m"] for r in rows],
        "left_clearance_m": [r["g1"]["left_clearance_m"] for r in rows if r["g1"] is not None],
        "right_clearance_m": [r["g1"]["right_clearance_m"] for r in rows if r["g1"] is not None],
        "inside_visible_lane_strip_fraction":
            [r["g1"]["inside_visible_lane_strip_fraction"] for r in rows if r["g1"] is not None],
    }
    stats = {}
    for k, field in fields.items():
        v = [x for x in field if x is not None]
        stats[k] = {"n": len(v), "min_median_max": [float(np.min(v)), float(np.median(v)), float(np.max(v))] if v else None}
    return {"vehicles": len(rows), "lane_assigned": sum(r["g0"] is not None for r in rows),
            "supported_boxes": sum(r["g1"] is not None for r in rows),
            "coverage": dict(Counter(r["boundary_status"] for r in rows)), "fields": stats}


def same_map_smoke():
    if (HERE / "smoke_metrics.json").exists():
        raise FileExistsError("Single draw already exists")
    started = time.perf_counter()
    selection = json.loads((HERE / "SCENE_SELECTION.json").read_text(encoding="utf-8"))
    pick, seed = selection["selected"], selection["seed"]
    manifest = json.loads((ACQUISITION / "RECORD_MANIFEST.json").read_text(encoding="utf-8"))
    scene = read_scenario(manifest["records"][pick["record_index"]])
    lanes, boundaries = original_map(scene)
    actors, ego = snapshot(scene, pick["frame_index"])
    del scene
    frame = Frame(np.array(ego["world"]), np.pi / 2 - ego["yaw"])
    reference = choose_reference(ego, lanes, pick["reference_lane_id"])
    real = [a for a in actors if a["type"] == 1 and np.all(np.abs(frame.forward(a["world"])) < 32)]
    cfg = baseline_loading.config(["dataset_name=waymo", "model_name=ldm", "ldm.model.num_l2l_blocks=3"])
    pyg, input_agents, input_lanes, connection = prepare(lanes, actors, ego, cfg.ae.dataset)
    back_agents, back_lanes = unpack_norm(pyg, cfg.ae.dataset)
    input_roundtrip = max(float(np.max(np.abs(back_agents.numpy() - input_agents))),
                          float(np.max(np.abs(back_lanes.numpy() - input_lanes))))
    native_xy = apply_se2_transform(np.array([a["world"] for a in real]), frame.center, frame.angle)
    matrix_error = float(np.max(np.abs(native_xy - frame.forward([a["world"] for a in real]))))
    if input_roundtrip > 2e-5 or matrix_error > 1e-9:
        raise ValueError(f"Input normalization round-trip failed: {input_roundtrip}, {matrix_error}")
    print(f"Selected {pick['scenario_id']} frame {pick['frame_index']}, "
          f"conditioning graph {len(input_lanes)} lanes and {len(input_agents)} actors", flush=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    model = baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    condition, lane_invariance = create_condition(model, pyg, pick["record_index"])
    native_checks = {}

    native_forward = model.diff_model.forward

    def check_diffusion_output(batch, mode):
        if "latents" in batch["agent"] or "type" in batch["agent"]:
            raise ValueError("Unexpected agent conditioning channels")
        expected_lane = batch["lane"].latents.clone()
        output = native_forward(batch, mode=mode)
        _, final_lane = output
        native_checks["lane_latents_bitwise_fixed"] = bool(torch.equal(expected_lane, final_lane))
        native_checks["agent_has_condition_latents"] = False
        if not native_checks["lane_latents_bitwise_fixed"]:
            raise ValueError("Condition lane latents changed")
        return output

    with patch.object(model.diff_model, "forward", side_effect=check_diffusion_output):
        # The official name filter expects a non-partitioned ("_0_") cache file.
        with tempfile.TemporaryDirectory(prefix="womd00003_cond_") as folder:
            source = Path(folder) / f"validation.tfrecord-00003-of-00150_{pick['record_index']}_0_{pick['frame_index']}.pkl"
            source.write_bytes(pickle.dumps(condition))
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            results = model.generate(mode="lane_conditioned", num_samples=1, batch_size=1,
                                     conditioning_path=folder, return_samples=True,
                                     cache_samples=False, visualize=False)
    if len(results) != 1 or not native_checks.get("lane_latents_bitwise_fixed"):
        raise ValueError("Expected one native generated sample")
    gen = next(iter(results.values()))
    out = np.asarray(gen["agent_states"])
    assert out.shape == (len(input_agents), 7)
    good = (np.isfinite(out).all(1) & (out[:, 5:7] > 0).all(1) &
            (np.linalg.norm(out[:, 3:5], axis=1) > .1) & (out[:, 2] >= 0) &
            (np.abs(out[:, :2]) <= 32.0 + 1e-5).all(1))
    actors_gen = []
    for i, (a, label) in enumerate(zip(out, np.asarray(gen["agent_types"]).argmax(-1))):
        if label != 0 or not good[i]:
            continue
        world = frame.inverse(a[:2])
        yaw = wrapped(math.atan2(a[4], a[3]) - frame.angle)
        actors_gen.append({"id": i, "type": 1, "world": world.tolist(), "speed": float(a[2]), "yaw": yaw,
                           "length": float(a[5]), "width": float(a[6]), "ego": i == 0})
    reconstruction = np.asarray(gen["road_points"])
    if not np.isfinite(reconstruction).all():
        raise ValueError("Nonfinite decoded map geometry")
    if not actors_gen:
        raise ValueError("No valid generated vehicles")
    frame_check = float(np.max(np.abs(frame.forward([a["world"] for a in actors_gen]) -
                                     out[[a["id"] for a in actors_gen], :2])))
    eval_real = evaluate(real, lanes, frame, 32, reference)
    eval_gen = evaluate(actors_gen, lanes, frame, 32, reference)
    types_before = {k: t for k, (_, t) in boundaries.items()}
    types_after = shuffled_semantics(boundaries, seed)
    assert types_before.keys() == types_after.keys() and Counter(types_before.values()) == Counter(types_after.values())
    for row in eval_real + eval_gen:
        if row["g1"] is not None:
            row["g2_shuffle"] = {f"{side}_type": types_after[row["g1"][f"{side}_boundary_id"]] for side in ("left", "right")}
    distance = np.linalg.norm(input_lanes.reshape(-1, 2)[:, None] - reconstruction.reshape(-1, 2)[None], axis=2)
    row_recons = {
        "max_abs_model_frame_xy_m": float(np.abs(reconstruction).max()),
        "polylines": len(reconstruction),
        "lane_condition_and_output_shapes": [list(input_lanes.shape), list(reconstruction.shape)],
        "input_to_decoded_nearest_point_p50_p95_m": np.quantile(distance.min(axis=1), [.50, .95]).tolist(),
        "decoded_to_input_nearest_point_p50_p95_m": np.quantile(distance.min(axis=0), [.50, .95]).tolist(),
    }
    metrics = {
        "seed": seed, "scenario_id": pick["scenario_id"], "frame": pick["frame_index"], "generations": 1,
        "native_checks": native_checks, "map_id": condition["nocturne_compatible"],
        "agent_token_budget": len(input_agents), "conditioned_vehicles": int(pyg["agent"].type[:, 0].sum()),
        "conditioned_lanes": len(input_lanes), "connection_counts": np.bincount(connection.ravel(), minlength=6).tolist(),
        "lane_mu_agent_value_max_error": lane_invariance, "input_minmax_roundtrip_max_error": input_roundtrip,
        "world_model_roundtrip_max_error_m": frame_check, "extracted_rotation_matches_native_max_error_m": matrix_error,
        "model_frame_origin_world": frame.center.tolist(), "model_rotation_rad": frame.angle,
        "fiducial_reference_lane_id": reference[0],
        "evaluation_original_map_geometry_sha256": pick["map_geometry_sha256"],
        "decoded_map_diagnostic": row_recons,
        "decoded_agent_xy_model_frame_min_max": [[float(np.min(out[:, j])), float(np.max(out[:, j]))] for j in range(2)],
        "invalid_agent_indices": np.flatnonzero(~good).tolist(),
        "decoded_agent_types_vehicle_pedestrian_cyclist": np.bincount(np.asarray(gen["agent_types"]).argmax(-1), minlength=3).tolist(),
        "g2_shuffle_interface": {"geometry_shared": True, "changed_boundary_labels": sum(t != types_after[k] for k, t in types_before.items()),
                                 "scope": "Interface check only, not a statistical comparison"},
        "real": summarize(eval_real), "generated": summarize(eval_gen),
        "real_rows": eval_real, "generated_rows": eval_gen,
        "footprint_overlaps": {"real": footprint_overlaps(eval_real), "generated": footprint_overlaps(eval_gen)},
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "elapsed_seconds": time.perf_counter() - started
    }
    save("smoke_metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if not k.endswith("_rows")}, indent=2))


if __name__ == "__main__":
    same_map_smoke()
