"""Pre-register diverse windows and execute only the requested 27 native draws."""

import argparse
from hashlib import sha256
from itertools import combinations
import pickle
import random
import tempfile
import traceback
from unittest.mock import patch

import numpy as np

from diagnostics import OUT, PREV, diagnose, load, save
from map_adapter import (ACQUISITION, Frame, choose_reference, evaluate, original_map, read_scenario,
                         snapshot, vehicle_lanes, wrapped)
from smoke import baseline_loading, nocturne_flag, prepare, torch, unpack_norm, Batch

SEEDS = [261213, 261214, 261215]
OVERRIDES = ["dataset_name=waymo", "model_name=ldm", "ldm.model.num_l2l_blocks=3"]


def scene_input(row):
    scene = read_scenario(row)
    lanes, _ = original_map(scene)
    index = scene["current_time_index"]
    actors, ego = snapshot(scene, index)
    frame = Frame(np.asarray(ego["world"]), np.pi / 2 - ego["yaw"])
    return lanes, actors, ego, frame, index


def preregister(manifest, archive):
    previous = load(PREV / "SCENE_SELECTION.json")
    group_a = set(previous["groups"]["A"])
    anchor = previous["selected"]["scenario_id"]
    candidate = load(PREV / "candidate_geometry.json")
    features = []
    for r in candidate["records"]:
        if r["scenario_id"] not in group_a or r["real_vehicles_supported"] < 2 or r["scenario_id"] == anchor:
            continue
        lanes, actors, _, frame, index = scene_input(manifest[r["record_index"]])
        eligible = [a for a in actors if a["type"] == 1 and np.all(np.abs(frame.forward(a["world"])) < 32)]
        local = {k: v for k, v in vehicle_lanes(lanes).items()
                 if np.any(np.max(np.abs(frame.forward(v.points)), axis=1) < 32.)}
        intersections = sum(len(lane.data.get("entry_lanes", [])) > 1 or
                            len(lane.data.get("exit_lanes", [])) > 1 for lane in local.values())
        turns = []
        for lane in local.values():
            pts = lane.points
            steps = np.diff(pts, axis=0)
            lengths = np.linalg.norm(steps, axis=1)
            nearby = np.max(np.abs(frame.forward(pts[1:-1])), axis=1) < 32
            angles = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
            ok = nearby & (lengths[:-1] >= .25) & (lengths[1:] >= .25)
            turns.extend((np.abs(np.diff(angles))[ok] / ((lengths[:-1] + lengths[1:]) / 2)[ok]).tolist())
        close = [(a, b) for a, b in combinations(eligible, 2)
                 if np.linalg.norm(np.subtract(a["world"], b["world"])) <= 12.]
        crossing = sum(.35 <= abs(wrapped(a["yaw"] - b["yaw"])) <= 2.8 for a, b in close)
        features.append({"scenario_id": r["scenario_id"], "record_index": r["record_index"], "frame": index,
                         "reference_lane_id": r["reference_lane_id"], "initial_supported_boxes": r["real_vehicles_supported"],
                         "map_sha256": r["map_geometry_sha256"],
                         "features": [len(local), intersections, len(eligible), float(np.quantile(turns, .9)) if turns else 0.,
                                      len(close), crossing]})
    from scipy.stats import rankdata
    rank = rankdata(np.asarray([r["features"] for r in features]), axis=0, method="average") / len(features)
    selected = [int(np.argmin(np.linalg.norm(rank - .5, axis=1)))]
    while len(selected) < 8:
        distances = np.linalg.norm(rank[:, None] - rank[selected][None], axis=2).min(axis=1)
        distances[selected] = -1
        selected.append(int(distances.argmax()))
    protocol = {
        "status": "frozen_before_generation", "source": "00003 previously audited Scenario windows",
        "seed_diagnostic": {"scenario_id": anchor, "record_index": 4, "frame": 10, "seeds": SEEDS},
        "selection": {"group": "A", "candidate_count": len(features), "rule": "Keep A windows with >=2 supported real boxes, exclude the smoke window. Rank-transform each feature and choose center then maximin distance, ties by record order.",
                      "feature_names": ["lanes_inside_crop", "lanes_with_branching_connectivity", "observed_vehicle_count",
                                        "centerline_curvature_p90_rad_per_m", "close_pairs_12m", "close_pairs_with_heading_difference_0.35_to_2.8_rad"],
                      "candidate_features": features, "selected": [features[i] for i in selected]},
        "pilot_seeds": SEEDS, "expected_pilot_draws": 24, "hydra_overrides": OVERRIDES,
        "model": "Frozen published Waymo LDM large EMA and embedded AE; native lane_conditioned, batch_size=1",
        "inputs": "Original centerlines, topology, present-frame-derived object token count, metadata. No true future states.",
        "evaluators": {"primary_real_arm": "same native current-frame admission as used for token count",
                       "secondary_real_arm": "all valid current-frame vehicle centers within same 64 m crop",
                       "collision_primary": "GEOS planar OBB intersection >1e-4 m²; cross-checked via Sutherland-Hodgman and official SAT",
                       "collision_official": "official snapshot circle-proxy fraction of participating vehicles",
                       "nearest_and_front": "Euclidean center NND, min OBB gap, nearest forward same-lane signed station interval gap",
                       "boundary": "valid visible original-map spans only, NA otherwise"},
        "bootstrap": {"repeats": 10000, "seed": 261216, "unit": "eight observed Scenario windows",
                      "estimator": "within each window average the three generated outcomes then subtract matched observed outcome; percentile paired 95% CI"},
        "gates": {"geometry_verified_before_draws": archive["gate_passed"],
                  "extension": "24 retained Pilot runs; observed archived outcomes exactly reproduced; no structural adapter errors; matched observed comparisons; retain failures. Collision is an outcome."},
    }
    save(OUT / "PILOT_PROTOCOL.json", protocol)
    return protocol


def encode(model, graph, ordinal):
    batch = Batch.from_data_list([graph]).to("cuda")
    with torch.inference_mode():
        a, l, sa, sl = model.autoencoder.model.forward_encoder(batch, return_stats=True)
    if not all(torch.isfinite(t).all() for t in (a, l, sa, sl)):
        raise ValueError("Nonfinite AE cache")
    condition = {"idx": 0, "scene_type": 0, "nocturne_compatible": nocturne_flag(ordinal),
                 "agent_mu": a.cpu().numpy(), "lane_mu": l.cpu().numpy(),
                 "agent_log_var": sa.cpu().numpy(), "lane_log_var": sl.cpu().numpy(),
                 "agent_states": graph["agent"].x.numpy(), "road_points": graph["lane"].x.numpy()}
    for name, edge in (("lane_to_lane", ("lane", "to", "lane")), ("lane_to_agent", ("lane", "to", "agent")),
                       ("agent_to_agent", ("agent", "to", "agent"))):
        condition[f"edge_index_{name}"] = graph[edge].edge_index.numpy()
    return condition


def draw(model, folder, seed, token_count):
    import models.scenario_dreamer_ldm as ldm
    capture = {}
    forward, unnormalize = model.diff_model.forward, ldm.unnormalize_scene

    def inspect(data, mode):
        if "latents" in data["agent"] or "type" in data["agent"]:
            raise ValueError("Unexpected agent condition")
        initial = data["lane"].latents.clone()
        a, l = forward(data, mode=mode)
        capture["fixed_lanes"] = bool(torch.equal(initial, l))
        capture["latent_unique"] = int(torch.unique(a, dim=0).shape[0])
        return a, l

    def inspect_units(agent, lanes, *args, **kwargs):
        if "normalized" in capture:
            raise ValueError("Decoder inverse called twice")
        capture["normalized"] = agent.detach().cpu().numpy().copy()
        return unnormalize(agent, lanes, *args, **kwargs)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with patch.object(model.diff_model, "forward", side_effect=inspect), patch.object(ldm, "unnormalize_scene", side_effect=inspect_units):
        results = model.generate(mode="lane_conditioned", num_samples=1, batch_size=1,
                                 conditioning_path=folder, return_samples=True, cache_samples=False, visualize=False)
    if len(results) != 1 or not capture["fixed_lanes"]:
        raise ValueError("Unexpected sample count or lane latent changed")
    gen = next(iter(results.values()))
    out = np.asarray(gen["agent_states"])
    raw = capture["normalized"]
    c = model.cfg_dataset
    lower = np.array([-c.fov / 2, -c.fov / 2, c.min_speed, -1, -1, c.min_length, c.min_width])
    upper = np.array([c.fov / 2, c.fov / 2, c.max_speed, 1, 1, c.max_length, c.max_width])
    expected = lower + ((np.clip(raw.astype(float), -1, 1) + 1) / 2) * (upper - lower)
    inverse_error = float(np.max(np.abs(out - expected)))
    if not np.isfinite(out).all() or inverse_error > 2e-5 or out.shape != (token_count, 7):
        raise ValueError(f"Unexpected decoder output or inverse error {inverse_error}")
    return gen, capture, inverse_error


def evaluate_scene(model, cfg, row, seeds, kind):
    ordinal = row["record_index"]
    lanes, actors, ego, frame, index = scene_input(row)
    reference = choose_reference(ego, lanes)
    full = [a for a in actors if a["type"] == 1 and np.max(np.abs(frame.forward(a["world"]))) < 32.]
    graph, input_agents, input_lanes, _ = prepare(lanes, actors, ego, cfg.ae.dataset)
    back, back_lanes = unpack_norm(graph, cfg.ae.dataset)
    input_error = float(max(np.max(np.abs(back.numpy() - input_agents)), np.max(np.abs(back_lanes.numpy() - input_lanes))))
    # The official token budget includes pedestrians/cyclists in some windows.
    # Match only vehicle-type source nodes for the vehicle-only comparison.
    vehicle_mask = graph["agent"].type[:, 0].numpy().astype(bool)
    real_world = np.asarray([a["world"] for a in full])
    difference = np.linalg.norm(frame.inverse(input_agents[vehicle_mask, :2])[:, None] - real_world[None], axis=-1)
    match = difference.argmin(axis=1)
    if np.max(difference.min(axis=1)) > 1e-7 or len(set(match)) != len(match):
        raise ValueError("Ambiguous match to observed current tokens")
    matched = [full[i] for i in match]
    real_eval = diagnose(evaluate(full, lanes, frame, 32, reference), frame)
    matched_eval = diagnose(evaluate(matched, lanes, frame, 32, reference), frame)
    path = OUT / "runs" / kind / row["scenario_id"]
    observed_path = path / "observed.json"
    if not observed_path.is_file():
        save(observed_path, {"full_crop": real_eval, "same_token_admission": matched_eval,
                             "frame": index, "origin": frame.center.tolist(), "rotation": frame.angle,
                             "model_input_roundtrip_error": input_error, "input_road_points": input_lanes.tolist(),
                             "input_agent_types": graph["agent"].type.argmax(-1).tolist()})
    condition = encode(model, graph, ordinal)
    digest = sha256(condition["lane_mu"].tobytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="womd_collision_cond_") as folder:
        from pathlib import Path
        cache = Path(folder) / f"validation.tfrecord-00003-of-00150_{ordinal}_0_{index}.pkl"
        cache.write_bytes(pickle.dumps(condition))
        for seed in seeds:
            target = path / f"{seed}.json"
            if target.exists():
                continue
            try:
                result, capture, inverse_error = draw(model, folder, seed, len(input_agents))
                out = result["agent_states"]
                types = np.asarray(result["agent_types"]).argmax(-1)
                good = ((out[:, 5:7] > 0).all(axis=1) & (out[:, 2] >= 0) &
                        (np.linalg.norm(out[:, 3:5], axis=1) > .1) & (np.abs(out[:, :2]) <= 32.00001).all(axis=1))
                generated = [
                    {"id": i, "type": 1, "world": frame.inverse(a[:2]).tolist(),
                     "yaw": wrapped(np.arctan2(a[4], a[3]) - frame.angle),
                     "speed": float(a[2]), "length": float(a[5]), "width": float(a[6]), "ego": i == 0}
                    for i, a in enumerate(out) if types[i] == 0 and good[i]]
                geom = diagnose(evaluate(generated, lanes, frame, 32, reference), frame)
                recon = np.asarray(result["road_points"])
                if not np.isfinite(recon).all() or not np.isfinite(capture["normalized"]).all():
                    raise ValueError("Nonfinite model output")
                match_road = np.linalg.norm(input_lanes.reshape(-1, 2)[:, None] - recon.reshape(-1, 2)[None], axis=-1)
                save(target, {"status": "decoded", "scenario_id": row["scenario_id"], "record_index": ordinal,
                              "frame": index, "seed": seed, "condition_lane_sha256": digest,
                              "agent_tokens": len(out), "unique_diffusion_latents": capture["latent_unique"],
                              "unique_decoded_rows": int(len(np.unique(out, axis=0))), "condition_lane_latents_fixed": capture["fixed_lanes"],
                              "agent_classes": types.tolist(), "invalid_tokens": np.flatnonzero(~good).tolist(),
                              "normalization_max_error": inverse_error, "normalized_decoder_rows": capture["normalized"].tolist(),
                              "decoder_rows": out.tolist(), "decoder_logits_onehot": np.asarray(result["agent_types"]).tolist(),
                              "decoded_road_points": recon.tolist(), "decoded_road_p95_m": float(np.quantile(match_road.min(axis=1), .95)),
                              "metrics": geom})
                print(kind, ordinal, seed, len(out), geom["collision_pair_count"], geom["total_intersection_m2"], flush=True)
            except Exception:
                save(target, {"status": "failed", "scenario_id": row["scenario_id"], "seed": seed, "error": traceback.format_exc()})
                raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["register", "run"])
    args = p.parse_args()
    archive = load(OUT / "archive_geometry.json")
    if not archive["gate_passed"]:
        raise RuntimeError("Independent geometry gate failed")
    manifest = {r["record_index"]: r for r in load(ACQUISITION / "RECORD_MANIFEST.json")["records"]}
    if args.phase == "register":
        protocol = preregister(manifest, archive)
        print([(r["record_index"], r["features"]) for r in protocol["selection"]["selected"]], flush=True)
        return
    protocol = load(OUT / "PILOT_PROTOCOL.json")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = baseline_loading.config(OVERRIDES)
    model = baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    from omegaconf import OmegaConf
    config_file = OUT / "resolved_model_config.yaml"
    if not config_file.exists():
        OmegaConf.save(cfg, config_file)
    anchor = protocol["seed_diagnostic"]
    evaluate_scene(model, cfg, manifest[anchor["record_index"]], anchor["seeds"], "seed_recheck")
    for r in protocol["selection"]["selected"]:
        evaluate_scene(model, cfg, manifest[r["record_index"]], protocol["pilot_seeds"], "pilot")


if __name__ == "__main__":
    main()
