"""Static locality pilot on the official Waymo initial-scene decoder."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest, wasserstein_distance
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/road_prior_research"))

import bounded_centerline as base
from experiments.road_prior_l2o_v2.study import load_model

PROTOCOL_PATH = HERE.parent / "new_research/EXPERIMENT_PROTOCOL.json"
LATENT_ARMS = ("E4_target", "E4_local", "E4_protected", "E7_random")
ARMS = ("E0_official", "E2_spacing", *LATENT_ARMS, "E4_direct")


def physical(raw, cfg):
    scale = raw.new_tensor([cfg.fov, cfg.fov, cfg.max_speed - cfg.min_speed, 2, 2,
                            cfg.max_length - cfg.min_length, cfg.max_width - cfg.min_width]) / 2
    shift = raw.new_tensor([0, 0, (cfg.max_speed + cfg.min_speed) / 2, 0, 0,
                            (cfg.max_length + cfg.min_length) / 2, (cfg.max_width + cfg.min_width) / 2])
    return raw.clamp(-1, 1) * scale + shift


def eligible(vehicles, lanes, cfg):
    if len(vehicles) < cfg["minimum_vehicle_count"] or not len(lanes):
        return None, "insufficient_vehicle_or_lane_support"
    if not np.isfinite(vehicles).all() or (vehicles[:, 5:] <= 0).any():
        return None, "invalid_anchor_boxes"
    offset, distances, direction = base.projections(vehicles[:, :2], np.asarray(lanes))
    heading = vehicles[:, 3:5]
    heading = heading / np.maximum(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-6)
    aligned = np.where(heading @ direction.T >= cfg["minimum_heading_cosine"], distances, np.inf)
    row = np.arange(len(vehicles))
    seg = aligned.argmin(-1)
    along = aligned[row, seg]
    nearest = distances.min(-1)
    candidates = np.flatnonzero((nearest >= cfg["minimum_centerline_offset_m"])
                                 & (along <= cfg["maximum_aligned_offset_m"])
                                 & (along <= nearest + cfg["nearest_aligned_slack_m"]))
    if not len(candidates):
        return None, "no_aligned_offset_candidate"
    idx = candidates[np.argmax(along[candidates])]
    return (idx, cfg["request_m"] * offset[idx, seg[idx]] / along[idx]), None


def solve(jac, request, budget, damping, guard=None, weight=0):
    eye = np.eye(jac.shape[1])
    system = eye if guard is None else eye + weight * guard.T @ guard
    times_jac = np.linalg.solve(system, jac.T)
    step = times_jac @ np.linalg.solve(jac @ times_jac + damping * np.eye(2), request)
    return step * min(1., budget / max(np.linalg.norm(step), 1e-12))


def diagnostics(states, anchor, target, request, selected, types_ok, map_ok, guards):
    xy = np.linalg.norm(states[:, :2] - anchor[:, :2], axis=1)
    error = float(np.linalg.norm(states[target, :2] - anchor[target, :2] - request))
    background = np.arange(len(states)) != target
    change = np.abs(states - anchor)
    first, second = (np.arctan2(x[:, 4], x[:, 3]) for x in (states, anchor))
    heading = float(np.max(np.abs(np.arctan2(np.sin(first - second), np.cos(first - second)))))
    speed = float(change[:, 2].max())
    dims = float(change[:, 5:].max())
    background_max = float(xy[background].max(initial=0))
    finite = bool(np.isfinite(states).all() and (states[:, 5:] > 0).all())
    old_pairs = base.collision_pairs(anchor[selected])
    new_pairs = base.collision_pairs(states[selected]) - old_pairs if finite else set()
    passed = {
        "target": error <= guards["target_tolerance_m"],
        "background": background_max <= guards["background_max_xy_m"],
        "speed": speed <= guards["max_speed_change_mps"],
        "heading": heading <= guards["max_heading_change_rad"],
        "box": dims <= guards["max_box_dimension_change_m"] and finite,
        "type": types_ok,
        "map": map_ok,
        "collision": len(new_pairs) <= guards["new_vehicle_collision_pairs_allowed"],
    }
    return {
        "success": bool(all(passed.values())), "failed": [key for key, ok in passed.items() if not ok],
        "target_error_m": error, "background_max_m": background_max,
        "background_rms_m": float(np.sqrt(np.mean(xy[background] ** 2))) if background.any() else 0.,
        "max_speed_delta_mps": speed, "max_heading_delta_rad": heading, "max_size_delta_m": dims,
        "new_vehicle_collision_pairs": sorted(new_pairs),
        "new_background_collision_pairs": [p for p in sorted(new_pairs) if target not in selected[list(p)]],
    }


def run_scene(decoder, graph, teacher, mask, cached, spacing, settings, rng, cfg):
    ds = cfg.ae.dataset
    anchor_tensor = physical(teacher[0][mask], ds)
    anchor = anchor_tensor.cpu().numpy()
    selected = np.flatnonzero(teacher[2][mask].cpu().numpy() == 0)
    np.testing.assert_allclose(anchor[selected], cached["vehicles"], atol=5e-5, rtol=2e-5)
    target_info, reason = eligible(anchor[selected], cached["lanes"], settings["target"])
    samples = dict.fromkeys(ARMS, cached)
    samples["E2_spacing"] = spacing
    if target_info is None:
        return samples, {"eligible": False, "reason": reason}

    target_vehicle, request = target_info
    target = selected[target_vehicle]
    distance = np.linalg.norm(anchor[:, :2] - anchor[target, :2], axis=1)
    neighbors = sorted((i for i in selected if i != target), key=lambda i: (distance[i], i))
    opt = settings["optimization"]
    guards = dict(settings["guardrails"], target_tolerance_m=settings["target"]["tolerance_m"])
    local = [int(index) for index in [target, *neighbors[:opt["local_agent_budget"] - 1]]]
    token_index = torch.nonzero(mask, as_tuple=True)[0][local]
    latent = graph["agent"].z
    shape = (len(local), latent.shape[1])
    edge = base.reference.get_edge_indices(graph)
    zero = latent.new_zeros(np.prod(shape, dtype=int).item())

    def decode(delta):
        edited = latent.index_add(0, token_index, delta.reshape(shape))
        return decoder(edited, graph["lane"].z, *edge)

    def features(delta):
        states = physical(decode(delta)[0][mask], ds)
        target_xy = (states[target, :2] - anchor_tensor[target, :2]) / opt["target_xy_unit_m"]
        bg_xy = torch.cat((states[:target, :2], states[target + 1:, :2])) / guards["background_max_xy_m"]
        heading = torch.atan2(states[:, 4], states[:, 3])
        auxiliary = torch.cat((states[:, 2] / guards["max_speed_change_mps"],
                               heading / guards["max_heading_change_rad"],
                               (states[:, 5:] / guards["max_box_dimension_change_m"]).flatten()))
        return torch.cat((target_xy, bg_xy.flatten(), auxiliary))

    matrix = torch.autograd.functional.jacobian(features, zero).detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(matrix).all():
        return samples, {"eligible": True, "reason": "nonfinite_jacobian",
                         "arms": {name: {"success": False, "failed": ["nonfinite_jacobian"]} for name in ARMS}}
    objective, protect = matrix[:2], matrix[2:]
    args = (request / opt["target_xy_unit_m"], opt["max_scene_latent_l2_ae"], opt["predictor_damping"])
    target_step = solve(objective[:, :shape[1]], *args)
    steps = {
        "E4_target": np.pad(target_step, (0, zero.numel() - target_step.size)),
        "E4_local": solve(objective, *args),
        "E4_protected": solve(objective, *args, guard=protect, weight=opt["protection_weight"]),
    }
    direction = rng.normal(size=zero.numel())
    steps["E7_random"] = direction * np.linalg.norm(steps["E4_protected"]) / np.linalg.norm(direction)

    h = opt["finite_difference_step"]
    with torch.no_grad():
        difference = (features(zero.new_tensor(h * direction / np.linalg.norm(direction)))
                      - features(zero.new_tensor(-h * direction / np.linalg.norm(direction)))) / (2 * h)
    fd_rel = float(np.linalg.norm(difference.cpu().numpy() - matrix @ (direction / np.linalg.norm(direction)))
                   / max(np.linalg.norm(difference.cpu().numpy()), 1e-12))
    sv = np.linalg.svd(protect, compute_uv=False)
    info = {"eligible": True, "target_token": int(target), "target_vehicle_index": int(target_vehicle),
            "editable_tokens": local, "request_xy_m": request.tolist(),
            "gradient_relative_error": fd_rel, "target_jacobian_singular_values": np.linalg.svd(objective, compute_uv=False).tolist(),
            "protected_jacobian_singular_values": sv.tolist(), "arms": {}}

    for name in ARMS:
        states = anchor.copy()
        types_ok = map_ok = True
        step = steps.get(name)
        if step is not None:
            with torch.no_grad():
                candidate = decode(zero.new_tensor(step))
                states = physical(candidate[0][mask], ds).cpu().numpy()
                types_ok = torch.equal(candidate[2][mask], teacher[2][mask])
                map_ok = (torch.equal(candidate[7], teacher[7]) and
                          all(torch.allclose(candidate[i], teacher[i], atol=2e-5, rtol=2e-5) for i in (3, 6)))
            # A numerical failure keeps its input scene and is counted as an attempted failure.
            if not np.isfinite(states).all() or (states[:, 5:] <= 0).any():
                info["arms"][name] = {"success": False, "failed": ["invalid_decoded_state"],
                                      "latent_l2": float(np.linalg.norm(step))}
                continue
            samples[name] = {**cached, "vehicles": states[selected]}
        elif name == "E4_direct":
            states[target, :2] += request
            samples[name] = {**cached, "vehicles": states[selected]}
        elif name == "E2_spacing":
            states[selected] = spacing["vehicles"]

        row = diagnostics(states, anchor, target, request, selected, types_ok, map_ok, guards)
        row["latent_l2"] = float(np.linalg.norm(step)) if step is not None else None
        info["arms"][name] = row
    return samples, info


def compare(rows, settings):
    eligible_rows = [row for row in rows if row["eligible"]]
    opt = settings["optimization"]
    size = len(eligible_rows)
    if not size:
        return {"eligible": 0, "decision": "HOLD", "arms": {}, "contrasts": {}}
    bootstrap = np.random.default_rng(opt["bootstrap_seed"]).integers(size, size=(opt["bootstrap_replicates"], size))
    indicators = {name: np.array([row["arms"][name]["success"] for row in eligible_rows], dtype=int)
                  for name in ARMS}
    intervals = {}
    for name, bits in indicators.items():
        intervals[name] = {
            "successes": int(bits.sum()), "eligible_success_fraction": float(bits.mean()),
            "all_source_success_fraction": float(bits.sum() / len(rows)),
            "eligible_success_ci95": np.quantile(bits[bootstrap].mean(1), [.025, .975]).tolist(),
            "new_vehicle_collision_pairs": sum(len(row["arms"][name].get("new_vehicle_collision_pairs", []))
                                               for row in eligible_rows),
        }
        for key in ("target_error_m", "background_max_m", "background_rms_m", "latent_l2"):
            values = [row["arms"][name].get(key) for row in eligible_rows]
            if any(value is None for value in values):
                continue
            data = np.asarray(values)
            intervals[name][key] = {"mean": float(data.mean()),
                                     "ci95": np.quantile(data[bootstrap].mean(1), [.025, .975]).tolist()}
    contrasts = {}
    for control in ("E4_local", "E4_target"):
        delta = indicators["E4_protected"] - indicators[control]
        wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
        contrasts[control] = {"delta_pp": float(delta.mean() * 100), "wins": wins, "losses": losses,
                              "ci95_pp": np.quantile(delta[bootstrap].mean(1) * 100, [.025, .975]).tolist(),
                              "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.}
    corrected = 0.
    for i, row in enumerate(sorted(contrasts.values(), key=lambda row: row["p"])):
        corrected = max(corrected, min(1., row["p"] * (len(contrasts) - i)))
        row["holm_p"] = corrected
    protected = intervals["E4_protected"]
    rate = protected["eligible_success_fraction"]
    if size < 30:
        decision = "HOLD"
    elif rate < .2:
        decision = "NO-GO"
    elif (rate >= .5 and all(x["delta_pp"] >= 10 and x["holm_p"] < .05 for x in contrasts.values())
          and not protected["new_vehicle_collision_pairs"]):
        decision = "GO"
    else:
        decision = "HOLD"
    return {"eligible": size, "arms": intervals, "contrasts": contrasts, "decision": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    settings = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(settings["optimization"]["random_seed"])
    rng = np.random.default_rng(settings["optimization"]["random_seed"])
    pool = json.loads((base.POOL / "completion.json").read_text(encoding="utf-8"))
    pool_protocol = json.loads((base.POOL / "protocol.json").read_text(encoding="utf-8"))
    names = pool["files"][:1] if args.smoke else pool["files"][7::8]
    source = ROOT / "experiments/road_prior_geometry/static_seed0/reference_manifest.json"
    real_names = json.loads(source.read_text())[:len(names) * pool_protocol["batch_size"]]
    checkpoint_sha = base.reference.sha(ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt")
    if checkpoint_sha != pool_protocol["checkpoint_sha256"]["ae"]:
        raise ValueError("Official AE does not match pool teacher")
    evidence = {"protocol_sha256": base.reference.sha(PROTOCOL_PATH), "source_sha256": base.reference.sha(Path(__file__)),
                "pool_completion_sha256": base.reference.sha(base.POOL / "completion.json"),
                "checkpoint_sha256": pool_protocol["checkpoint_sha256"], "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "split": "training" if args.smoke else "validation",
                "real_reference_names": real_names, "source_batches": names,
                "implementation_sha256": {name: base.reference.sha(ROOT / name) for name in
                    ("nn_modules/autoencoder.py", "utils/layers.py", "utils/data_helpers.py",
                     "utils/metrics_helpers.py", "cfgs/dataset/waymo_base.yaml")}}
    base.write_result(out / "inputs.json", evidence)
    model, cfg = load_model()
    groups = {name: [] for name in ARMS}
    rows = []
    for name in names:
        path = base.POOL / name
        if base.reference.sha(path) != pool["sha256"][name]:
            raise ValueError(f"Invalid batch hash: {name}")
        record = torch.load(path, map_location="cpu", weights_only=False)
        if record["split"] != evidence["split"]:
            raise ValueError("Unexpected pool split")
        scenes = base.pool_scenes(path, record, model, cfg)
        graph = record["batch"].cuda()
        with torch.no_grad():
            teacher = model.decoder(graph["agent"].z, graph["lane"].z, *base.reference.get_edge_indices(graph))
        if args.smoke:
            spacing_group = list(scenes.values())
        else:
            file = ROOT / "experiments/road_prior_research/lateral_spacing_validation" / path.with_suffix(".pkl").name
            spacing_group, ids = base.reference.read(file)
            if list(scenes) != [row["scene"] for row in ids]:
                raise ValueError(f"E2 cohort mismatch: {name}")
        observed = []
        for index, ((key, scene), spacing) in enumerate(zip(scenes.items(), spacing_group, strict=True)):
            np.testing.assert_allclose(scene["vehicles"][:, 2:], spacing["vehicles"][:, 2:],
                                       atol=5e-5, rtol=2e-5)
            updated, info = run_scene(model.decoder, graph, teacher, graph["agent"].batch == index,
                                      scene, spacing, settings, rng, cfg)
            for arm, sample in updated.items():
                groups[arm].append(sample)
            observed.append({"scene": key, **info})
        base.write_result(out / path.with_suffix(".json").name, observed)
        rows.extend(observed)
        print(f"{len(rows)}/{len(real_names)} source scenes, eligible {sum(row['eligible'] for row in rows)}", flush=True)

    real = [base.METRICS.convert_data_to_unified_format(base.reference.read(
        ROOT / "scenario_dreamer_ae_preprocess_waymo/test" / name), "waymo_gt") for name in real_names]
    maps = {key: float(value) for key, value in base.METRICS.compute_lane_metrics(groups["E0_official"], real).items()}
    real_gap = np.concatenate([base.METRICS.get_nearest_dists(scene["vehicles"]) for scene in real
                               if len(scene["vehicles"]) > 1])
    static = {}
    for name, group in groups.items():
        gap = np.concatenate([base.METRICS.get_nearest_dists(scene["vehicles"]) for scene in group
                              if len(scene["vehicles"]) > 1])
        static[name] = {**maps, **{key: float(val) for key, val in base.evaluate(group, real).items()},
                        "nearest_gap_wasserstein_m": float(wasserstein_distance(gap, real_gap)),
                        "nearest_gap_std_m": float(gap.std())}
    result = {"source_count": len(rows), "real_count": len(real), **compare(rows, settings), "static": static,
              "elapsed_seconds": time.perf_counter() - start, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, "confirmation": False, "closed_loop": False,
              "rows": rows}
    base.write_result(out / "summary.json", result)
    base.write_result(out / "completion.json", {"complete": True, "source_count": len(rows),
                                                "summary_sha256": base.reference.sha(out / "summary.json")})
    print(f"Completed: {result['decision']}", flush=True)


if __name__ == "__main__":
    main()
