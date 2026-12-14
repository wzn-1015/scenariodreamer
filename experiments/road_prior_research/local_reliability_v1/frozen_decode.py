"""Development-only frozen AE consistency probe on a fixed 16-scene validation slice."""

import copy
import hashlib
import json
import os

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.data import Batch

from diagnose import (HERE, PROTOCOL, ROOT, extract, flatten_labels, load, perturb,
                      pool, predict, read, record_seed, save)
from datasets.waymo.dataset_autoencoder_waymo import WaymoDatasetAutoEncoder
from nn_modules.autoencoder import AutoEncoder
from utils.data_helpers import unnormalize_scene


def make_inputs(scene, raw, proposals, pairs, scores):
    lane, link, car = proposals
    a, b, c = scores
    changed = copy.deepcopy(raw)
    changed["road_points"] = scene.lane + a[:, None, None] * (lane - scene.lane)
    vehicles = raw["agent_types"].argmax(-1) == 0
    changed["agent_states"][vehicles] = scene.car + c[:, None] * (car - scene.car)
    src, dst, original_edges = pairs
    new_links = scene.succ.copy()
    new_links[src, dst] = original_edges | (link & (b >= .5))
    u, v = np.asarray(raw["edge_index_lane_to_lane"])
    cat = raw["road_connection_types"].argmax(-1).copy()
    cat[np.isin(cat, [1, 2])] = 0
    cat[new_links[u, v]] = 1
    cat[new_links[v, u]] = 2
    # Preserve road topology categories unrelated to the tested predecessor/successor relation.
    keep = np.isin(raw["road_connection_types"].argmax(-1), [3, 4, 5])
    cat[keep] = raw["road_connection_types"].argmax(-1)[keep]
    changed["road_connection_types"] = np.eye(6, dtype=raw["road_connection_types"].dtype)[cat]
    return changed


@torch.inference_mode()
def decode(model, dataset, raw):
    pyg = Batch.from_data_list([dataset.get_data(raw, 0)])
    a, l, _, _ = model.forward_encoder(pyg, return_stats=True)
    vehicles, lanes, types, _, _ = model.forward_decoder(a, l, pyg)
    cfg = dataset.cfg
    states, road = unnormalize_scene(*(x.detach().clone() for x in (vehicles, lanes)), cfg.fov,
                                    cfg.min_speed, cfg.max_speed, cfg.min_length, cfg.max_length,
                                    cfg.min_width, cfg.max_width, cfg.min_lane_x, cfg.max_lane_x,
                                    cfg.min_lane_y, cfg.max_lane_y)
    return states.numpy(), road.numpy(), types.numpy()


def main():
    torch.set_num_threads(2)
    for key in ("PROJECT_ROOT", "SCRATCH_ROOT", "DATASET_ROOT"):
        os.environ[key] = ROOT.as_posix()
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "cfgs")):
        cfg = compose(config_name="config", overrides=["dataset_name=waymo"])
    OmegaConf.resolve(cfg)
    checkpoint = ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt"
    with checkpoint.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
    if sha is None:
        checksum = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                checksum.update(block)
        sha = checksum.hexdigest()
    pretrained = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=False)
    model = AutoEncoder(cfg.ae.model)
    model.load_state_dict({k.removeprefix("model."): v for k, v in pretrained["state_dict"].items()}, strict=True)
    model.eval().requires_grad_(False)
    dataset = object.__new__(WaymoDatasetAutoEncoder)
    dataset.cfg, dataset.mode, dataset.preprocess = cfg.ae.dataset, "eval", True
    split = read(HERE / "split_manifest.json")
    protocol = read(PROTOCOL)
    params = read(HERE / "model_coefficients.json")
    local_fit, global_fit = ([tuple(np.asarray(p) for p in row) for row in params[k]] for k in ("local", "global"))
    rows = []
    for name in split["val"][:16]:
        clean, raw = load(name, "val")
        rng = np.random.default_rng(record_seed(name, protocol["seed"]))
        for level, criteria in protocol["levels"].items():
            noisy, marks, types, _ = perturb(clean, criteria, rng)
            if level == "medium":
                break
        feats, proposals, pairs, _ = extract(noisy)
        y, _ = flatten_labels(marks, types, pairs)
        P = np.concatenate([pool(x) for x in feats])[None]
        gp = [predict(g, P)[0] for g in global_fit]
        local = [predict(f, x) for f, x in zip(local_fit, feats)]
        rand = np.random.default_rng(record_seed(name + "medium", protocol["seed"]))
        scores = {
            "B1": [np.zeros_like(v, dtype=float) for v in y],
            "B2": [np.full(len(v), gp[0]) for v in y],
            "B3": [np.full(len(v), gp[1 if j < 2 else 2]) for j, v in enumerate(y)],
            "B4": [rand.permutation(p) for p in local], "B5": local,
            "B6": [v.astype(float) for v in y],
        }
        ref, lanes0, type0 = decode(model, dataset, copy.deepcopy(raw))
        mask = raw["agent_types"].argmax(-1) == 0
        scene = {}
        for arm, p in scores.items():
            agents, lanes, obj = decode(model, dataset, make_inputs(noisy, raw, proposals, pairs, p))
            scene[arm] = {"vehicle_xy_consistency_m": float(np.linalg.norm(agents[mask, :2] - ref[mask, :2], axis=-1).mean()),
                          "lane_xy_consistency_m": float(np.linalg.norm(lanes - lanes0, axis=-1).mean()),
                          "type_flip_fraction": float(np.mean(obj != type0))}
        rows.append({"source": name, "results": scene})
    fields = tuple(rows[0]["results"]["B1"])
    metrics = {arm: {key: float(np.mean([r["results"][arm][key] for r in rows])) for key in fields}
               for arm in rows[0]["results"]}
    ci = {}
    for field in fields:
        ci[field] = {}
        for control in ("B1", "B3", "B4", "B6"):
            diff = np.array([r["results"]["B5"][field] - r["results"][control][field] for r in rows])
            rng = np.random.default_rng(26121232)
            dist = rng.choice(diff, size=(2000, len(diff)), replace=True).mean(1)
            ci[field][f"B5-{control}"] = {"difference": float(diff.mean()),
                                           "ci95": np.quantile(dist, [.025, .975]).tolist()}
    save("frozen_decode_consistency.json", {"stage": "validation-only exploratory reconstruction consistency",
                                          "scenes": len(rows), "severity": "medium",
                                          "checkpoint_sha256": sha, "metrics": metrics, "bootstrap": ci, "rows": rows})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
