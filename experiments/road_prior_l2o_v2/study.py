"""Controlled decoder L2O replacement pilot; official source/checkpoints untouched.

The map prior follows channel pooling -> convolution -> sigmoid, and replaces
cross attention by A + sampled_map_prior * A. L2L, O2O, edge updates and output
heads retain their exact pretrained weights. This is an AE reconstruction pilot,
not a 50k diffusion-generation or closed-loop safety benchmark.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
import weakref

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for key in ("PROJECT_ROOT", "SCRATCH_ROOT", "DATASET_ROOT"):
    os.environ[key] = ROOT.as_posix()
os.environ.update(MPLBACKEND="Agg", WANDB_MODE="disabled", PYTHONUTF8="1")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from nn_modules.autoencoder import AutoEncoder
from datasets.waymo.dataset_autoencoder_waymo import WaymoDatasetAutoEncoder
from utils.data_container import get_edge_indices


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "cfgs")):
        cfg = compose(config_name="config", overrides=["dataset_name=waymo"])
    OmegaConf.resolve(cfg)
    ckpt = torch.load(str(ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt"),
                      map_location="cpu", mmap=True, weights_only=False)
    model = AutoEncoder(cfg.ae.model)
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.to("cuda").eval().requires_grad_(False), cfg


def group_id(name):
    # Last two components are graph partition flag and timestep, not scene ID.
    return name.rsplit("_", 2)[0]


def select_manifest(n_train, n_val, n_test):
    path = HERE / "manifest.json"
    sizes = {"train": n_train, "val": n_val, "test": n_test, "test_offset": 256}
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["requested_sizes"] != sizes:
            raise ValueError("Existing manifest has different sizes; use another output directory.")
        return manifest
    def candidates(split):
        groups = {}
        directory = ROOT / "scenario_dreamer_ae_preprocess_waymo" / split
        for entry in os.scandir(directory):
            if not entry.name.endswith(".pkl") or entry.name.rsplit("_", 2)[-2] != "0":
                continue
            key = group_id(entry.name)
            if key not in groups or entry.name < groups[key]:
                groups[key] = entry.name
        return sorted(groups.items(), key=lambda p: hashlib.sha256(("road_prior_v1/" + p[0]).encode()).hexdigest())
    train_groups = candidates("train")
    test_groups = candidates("test")
    if len(train_groups) < n_train + n_val or len(test_groups) < n_test + 256:
        raise RuntimeError("Not enough independent regular scenes for requested pilot.")
    val = [name for _, name in train_groups[:n_val]]
    train = [name for _, name in train_groups[n_val:n_val + n_train]]
    test = [name for _, name in test_groups[256:256 + n_test]]
    assert not set(map(group_id, train)) & set(map(group_id, val))
    manifest = {"requested_sizes": sizes, "train": train, "val": val, "test": test,
                "selection": "SHA256 rank; one regular/non-partitioned frame per original scene; validation from training split; test ranks 256:512 exclude round1 diagnostic scenes"}
    save_json(path, manifest)
    return manifest


def cache_data(model, cfg, manifest, batch_size):
    path = HERE / "encoded_cache.pt"
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if path.exists():
        cache = torch.load(str(path), weights_only=False)
        if cache["manifest_sha256"] != signature:
            raise RuntimeError("Encoded cache/manifest mismatch")
        return cache["splits"]
    # Use the official deterministic eval preprocessing, without globbing again.
    dataset = object.__new__(WaymoDatasetAutoEncoder)
    dataset.cfg = cfg.ae.dataset
    dataset.mode = "eval"
    dataset.preprocess = True
    splits = {}
    start = time.time()
    for split in ("train", "val", "test"):
        directory = ROOT / "scenario_dreamer_ae_preprocess_waymo" / ("test" if split == "test" else "train")
        samples = []
        for i, name in enumerate(manifest[split]):
            with (directory / name).open("rb") as handle:
                raw = pickle.load(handle)
            d = dataset.get_data(raw, i)
            d.filename = name
            samples.append(d)
        for start_i in range(0, len(samples), batch_size):
            chunk = samples[start_i:start_i + batch_size]
            batch = Batch.from_data_list(chunk).to("cuda")
            with torch.no_grad():
                am, lm, _, _ = model.forward_encoder(batch, return_stats=True)
            for j, sample in enumerate(chunk):
                sample["agent"].z = am[batch["agent"].batch == j].cpu()
                sample["lane"].z = lm[batch["lane"].batch == j].cpu()
            if start_i % 128 == 0:
                progress = {"stage": "encode", "split": split, "done": min(start_i + batch_size, len(samples)),
                            "total": len(samples), "seconds": time.time() - start}
                save_json(HERE / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        splits[split] = samples
    torch.save({"manifest_sha256": signature, "splits": splits}, path)
    return splits


class MapSpatialPrior(nn.Module):
    """Small dual-branch map encoder; mean-channel pooling + Conv + sigmoid.

    Our architecture/hyperparameters are adaptations, not a reproduction of the
    unspecified exact MapDiffuser DFE/SFE architecture. Inputs are 8 projected
    post-L2L channels plus centerline coverage and 2 tangent components.
    """
    def __init__(self, lane_dim, size=64):
        super().__init__()
        self.size = size
        self.lane_project = nn.Linear(lane_dim, 8)
        self.shallow = nn.Sequential(nn.Conv2d(11, 16, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.ReLU())
        self.deep = nn.Sequential(nn.Conv2d(11, 16, 3, stride=2, padding=1), nn.ReLU(),
                                  nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.prior_conv = nn.Conv2d(1, 1, 3, padding=1)
        nn.init.constant_(self.prior_conv.bias, -2.0)

    def rasterize(self, lane_features, points, lane_batch, batch_size):
        # Bilinear feature splatting; only geometry is detached. No GT road or
        # agent coordinates are ever consumed by this module.
        points = F.interpolate(points.detach().transpose(1, 2), size=80,
                               mode="linear", align_corners=True).transpose(1, 2)
        tangent = torch.cat([points[:, 1:] - points[:, :-1], points[:, -1:] - points[:, -2:-1]], dim=1)
        tangent = F.normalize(tangent, dim=-1, eps=1e-6)
        features = self.lane_project(lane_features)[:, None].expand(-1, points.shape[1], -1)
        values = torch.cat([features, torch.ones_like(points[..., :1]), tangent], dim=-1).reshape(-1, 11)
        xy = ((points.reshape(-1, 2) + 1) * (self.size - 1) / 2)
        scene = lane_batch[:, None].expand(-1, points.shape[1]).reshape(-1)
        lower = xy.floor().long()
        frac = xy - lower
        canvas = values.new_zeros(batch_size * self.size * self.size, 11)
        mass = values.new_zeros(batch_size * self.size * self.size, 1)
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = lower[:, 0] + dx, lower[:, 1] + dy
            valid = (x >= 0) & (x < self.size) & (y >= 0) & (y < self.size)
            weight = (frac[:, 0] if dx else 1 - frac[:, 0]) * (frac[:, 1] if dy else 1 - frac[:, 1])
            index = scene[valid] * self.size * self.size + y[valid] * self.size + x[valid]
            canvas.index_add_(0, index, values[valid] * weight[valid, None])
            mass.index_add_(0, index, weight[valid, None])
        canvas = canvas / mass.clamp_min(1e-6)
        # Coverage channel records splat mass, while projected features/tangents
        # are averaged at overlapping lane points.
        canvas = torch.cat([canvas[:, :8], mass.clamp(0, 1), canvas[:, 9:]], dim=-1)
        return canvas.reshape(batch_size, self.size, self.size, 11).permute(0, 3, 1, 2).contiguous()

    def forward(self, lane_features, lane_points, agent_xy, lane_batch, agent_batch):
        batch_size = int(lane_batch.max()) + 1
        raster = self.rasterize(lane_features, lane_points, lane_batch, batch_size)
        features = self.shallow(raster) + F.interpolate(self.deep(raster), size=(self.size, self.size),
                                                       mode="bilinear", align_corners=False)
        prior = torch.sigmoid(self.prior_conv(features.mean(dim=1, keepdim=True)))
        sampled = []
        # PyG nodes are ordered by scene. Zero padding outside the FOV gives no
        # enhancement rather than borrowing the weight of a border pixel.
        for scene in range(batch_size):
            xy = agent_xy[agent_batch == scene].detach()
            weight = F.grid_sample(prior[scene:scene+1], xy[None, :, None], align_corners=True,
                                   padding_mode="zeros", mode="bilinear")[0, 0, :, 0]
            sampled.append(weight)
        return torch.cat(sampled)[:, None]


class PriorFAB(nn.Module):
    def __init__(self, block, decoder):
        super().__init__()
        self.l2l_transformer_layer = block.l2l_transformer_layer
        self.downsample_lane_emb = block.downsample_lane_emb
        self.a2a_transformer_layer = block.a2a_transformer_layer
        self.update_edge_embeddings = block.update_edge_embeddings
        self.prior = MapSpatialPrior(block.lane_hidden_dim)
        # Retain the original L2O slot's feed-forward path; replace only its
        # cross-attention/residual update with the user's multiplicative rule.
        self.ff_mlp = block.l2a_transformer_layer.ff_mlp
        self.ff_prenorm = block.l2a_transformer_layer.ff_prenorm
        self.ff_postnorm = block.l2a_transformer_layer.ff_postnorm
        self.coarse_agent = nn.Sequential(nn.Linear(block.agent_hidden_dim, 128), nn.ReLU(), nn.Linear(128, 2))
        self.coarse_lane = nn.Sequential(nn.Linear(block.lane_hidden_dim, 128), nn.ReLU(),
                                         nn.Linear(128, decoder.cfg.num_points_per_lane * 2))
        object.__setattr__(self, "decoder_ref", weakref.ref(decoder))
        self.context = None
        self.last_weight_mean = 0.0

    def forward(self, agent_embeddings, lane_embeddings, lane_conn_embeddings,
                edge_emb, a2a_edge_index, l2l_edge_index, l2a_edge_index):
        lane_embeddings = self.l2l_transformer_layer(lane_embeddings, lane_conn_embeddings, l2l_edge_index)
        lane_down = self.downsample_lane_emb(lane_embeddings)
        decoder = self.decoder_ref()
        # Dedicated coarse heads are supervised during training, rather than
        # applying a pretrained FINAL head to an incompatible hidden layer.
        # Query/splat geometry is detached from the main reconstruction loss;
        # auxiliary coordinate losses train these heads explicitly.
        lane_points = self.coarse_lane(lane_embeddings).reshape(-1, decoder.cfg.num_points_per_lane, 2)
        agent_xy = self.coarse_agent(agent_embeddings)
        self.coarse_lane_prediction = lane_points
        self.coarse_agent_prediction = agent_xy
        lane_batch, agent_batch = self.context
        weight = self.prior(lane_embeddings, lane_points, agent_xy, lane_batch, agent_batch)
        self.last_weight_mean = float(weight.detach().mean())
        agent_embeddings = agent_embeddings + weight * agent_embeddings
        agent_embeddings = agent_embeddings + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(agent_embeddings)))
        agent_embeddings = self.a2a_transformer_layer(agent_embeddings, None, a2a_edge_index)
        lane_conn_embeddings = self.update_edge_embeddings(lane_down, l2l_edge_index, lane_conn_embeddings)
        return agent_embeddings, lane_embeddings, lane_conn_embeddings


def build_decoder(base, variant, seed):
    seed_all(seed)
    decoder = copy.deepcopy(base).eval().requires_grad_(False)
    if variant == "prior":
        decoder.decoder_transformer_blocks = nn.ModuleList([PriorFAB(block, decoder) for block in decoder.decoder_transformer_blocks])
        decoder.to("cuda")
        for block in decoder.decoder_transformer_blocks:
            for module in (block.prior, block.ff_mlp, block.ff_prenorm, block.ff_postnorm,
                           block.coarse_agent, block.coarse_lane):
                module.requires_grad_(True)
    elif variant == "control":
        for block in decoder.decoder_transformer_blocks:
            block.l2a_transformer_layer.requires_grad_(True)
    return decoder


def decode(decoder, batch, variant):
    if variant == "prior":
        for block in decoder.decoder_transformer_blocks:
            block.context = (batch["lane"].batch, batch["agent"].batch)
    a2a, l2l, l2a = get_edge_indices(batch)
    return decoder(batch["agent"].z, batch["lane"].z, a2a, l2l, l2a)


def scene_mean(values, batch):
    n = int(batch.max()) + 1
    total = values.new_zeros(n).index_add_(0, batch, values)
    count = values.new_zeros(n).index_add_(0, batch, torch.ones_like(values))
    return total / count.clamp_min(1)


def objective(output, batch, decoder, variant):
    pred, logits = output[:2]
    ab = batch["agent"].batch
    regression = scene_mean((pred - batch["agent"].x).abs().mean(-1), ab).mean()
    classification = scene_mean(F.cross_entropy(logits, batch["agent"].type.argmax(-1), reduction="none"), ab).mean()
    loss = regression + classification
    if variant == "prior":
        auxiliary = []
        for block in decoder.decoder_transformer_blocks:
            auxiliary.append(scene_mean((block.coarse_agent_prediction - batch["agent"].x[:, :2]).abs().mean(-1), ab).mean())
            auxiliary.append(scene_mean((block.coarse_lane_prediction - batch["lane"].x).abs().mean((1, 2)), batch["lane"].batch).mean())
        loss = loss + torch.stack(auxiliary).mean()
    return loss


def point_segment_dist(points, lanes):
    start = lanes[:, :-1].reshape(-1, 2)
    delta = (lanes[:, 1:] - lanes[:, :-1]).reshape(-1, 2)
    relative = points[:, None] - start[None]
    fraction = ((relative * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-10)).clamp(0, 1)
    return (relative - fraction[..., None] * delta).norm(dim=-1).min(dim=1).values


@torch.no_grad()
def evaluate(decoder, samples, variant, batch_size=4):
    decoder.eval()
    rows = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i:i + batch_size]
        batch = Batch.from_data_list(chunk).to("cuda")
        output = decode(decoder, batch, variant)
        pred, logits, types, lanes = output[:4]
        for j, sample in enumerate(chunk):
            mask = batch["agent"].batch == j
            lm = batch["lane"].batch == j
            target = batch["agent"].x[mask]
            predicted = pred[mask]
            vehicle = batch["agent"].type[mask].argmax(-1) == 0
            if not vehicle.any():
                raise RuntimeError("No vehicle in an evaluation scene")
            gt = target[vehicle]
            pv = predicted[vehicle]
            position_error = (pv[:, :2] - gt[:, :2]).norm(dim=-1) * 32
            heading = torch.atan2(pv[:, 4], pv[:, 3]) - torch.atan2(gt[:, 4], gt[:, 3])
            heading = torch.atan2(heading.sin(), heading.cos()).abs() * (180 / np.pi)
            road_distance = point_segment_dist(pv[:, :2] * 32, lanes[lm] * 32)
            row = {"scene": sample.filename, "n_vehicles": int(vehicle.sum()),
                   "vehicle_position_mae_m": float(position_error.mean()),
                   "vehicle_position_mse_m2": float(position_error.square().mean()),
                   "vehicle_heading_mae_deg": float(heading.mean()),
                   "vehicle_speed_mae_mps": float((pv[:, 2] - gt[:, 2]).abs().mean() * 57.044),
                   "vehicle_centerline_distance_m": float(road_distance.mean()),
                   "vehicle_centerline_over_1_5m_rate": float((road_distance > 1.5).float().mean()),
                   "agent_type_accuracy": float((types[mask] == batch["agent"].type[mask].argmax(-1)).float().mean()),
                   "lane_point_mae_m": float((lanes[lm] - batch["lane"].x[lm]).abs().mean() * 32),
                   "agent_normalized_l1": float((predicted - target).abs().mean()),
                   "type_ce": float(F.cross_entropy(logits[mask], batch["agent"].type[mask].argmax(-1)))}
            rows.append(row)
    metrics = {key: float(np.mean([row[key] for row in rows]))
               for key in rows[0] if key not in ("scene", "n_vehicles")}
    metrics["vehicle_position_rmse_m"] = float(np.sqrt(metrics["vehicle_position_mse_m2"]))
    metrics["selection_loss"] = metrics["agent_normalized_l1"] + metrics["type_ce"]
    metrics["n_scenes"] = len(rows)
    metrics["n_vehicles"] = sum(row["n_vehicles"] for row in rows)
    return metrics, rows


def frozen_digest(decoder):
    digest = hashlib.sha256()
    for name, p in decoder.named_parameters():
        if not p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_one(base, splits, variant, seed, args, baseline_rows):
    directory = HERE / f"{variant}_seed{seed}"
    directory.mkdir(exist_ok=True)
    decoder = build_decoder(base, variant, seed)
    before = frozen_digest(decoder)
    params = [p for p in decoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    initial, _ = evaluate(decoder, splits["val"], variant, args.batch_size)
    save_json(directory / "initial_validation.json", initial)
    best_loss = initial["selection_loss"]
    best = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
    best_step = 0
    history = []
    start = time.time()
    # Identical training batch orders in control/prior for each seed.
    order_rng = random.Random(10000 + seed)
    order = []
    for step in range(1, args.steps + 1):
        if len(order) < args.batch_size:
            order.extend(order_rng.sample(range(len(splits["train"])), len(splits["train"])))
        indices, order = order[:args.batch_size], order[args.batch_size:]
        batch = Batch.from_data_list([splits["train"][i] for i in indices]).to("cuda")
        decoder.train()
        optimizer.zero_grad(set_to_none=True)
        output = decode(decoder, batch, variant)
        loss = objective(output, batch, decoder, variant)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 10.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            validation, _ = evaluate(decoder, splits["val"], variant, args.batch_size)
            record = {"step": step, "train_loss": float(loss.detach()), "gradient_norm": float(norm),
                      "validation": validation, "elapsed_seconds": time.time() - start}
            history.append(record)
            if validation["selection_loss"] < best_loss:
                best_loss, best_step = validation["selection_loss"], step
                best = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
            save_json(directory / "history.json", history)
            save_json(HERE / "progress.json", {"stage": "train", "variant": variant, "seed": seed,
                      "step": step, "total_steps": args.steps, "validation_loss": validation["selection_loss"],
                      "elapsed_seconds": time.time() - start})
            print(variant, seed, step, "train", round(float(loss.detach()), 6), "val", round(validation["selection_loss"], 6),
                  "seconds", round(time.time() - start, 1), flush=True)
    decoder.load_state_dict(best, strict=True)
    if frozen_digest(decoder) != before:
        raise RuntimeError("A frozen parameter changed")
    test, rows = evaluate(decoder, splits["test"], variant, args.batch_size)
    # Both variants must reproduce the pretrained lane stream exactly.
    assert max(abs(a["lane_point_mae_m"] - b["lane_point_mae_m"]) for a, b in zip(rows, baseline_rows)) < 1e-6
    summary = {"variant": variant, "seed": seed, "trainable_parameters": sum(p.numel() for p in params),
               "best_step": best_step, "steps_run": args.steps, "seconds": time.time() - start,
               "frozen_parameters_unchanged": True, "lane_metrics_unchanged": True, "test": test}
    save_json(directory / "summary.json", summary)
    write_csv(directory / "test_scenes.csv", rows)
    torch.save({"variant": variant, "seed": seed, "decoder": best, "summary": summary}, directory / "best.pt")
    del decoder, optimizer, best
    torch.cuda.empty_cache()
    return summary


def report(baseline, results, args):
    keys = [("vehicle_position_mae_m", "车辆位置平均欧氏误差（m）"),
            ("vehicle_position_rmse_m", "车辆位置RMSE（m）"),
            ("vehicle_heading_mae_deg", "车辆朝向MAE（度）"),
            ("vehicle_speed_mae_mps", "车辆速度MAE（m/s）"),
            ("vehicle_centerline_distance_m", "车辆到生成中心线距离（m）"),
            ("vehicle_centerline_over_1_5m_rate", "距生成中心线>1.5m比例"),
            ("agent_type_accuracy", "对象类型准确率"),
            ("lane_point_mae_m", "车道坐标MAE（m）")]
    lines = ["# L2O道路空间先验替换：首轮对照实验", "",
             "仅替换解码器FAB中的车道→对象更新。L2L、对象→对象注意力、边更新、编码器与输出头保持官方权重不变。", "",
             "道路先验：L2L特征压缩并按粗预测车道坐标栅格化 → 双分支卷积 → 通道均值池化 → 卷积 → Sigmoid。",
             "专门训练中间粗车道/粗车辆位置预测头，以双线性采样先验；执行 A_new=A+S*A，然后保留L2O槽位原有FFN。",
             "粗位置预测头由训练集坐标辅助损失监督；重建损失不通过采样位置回传，以免位置查询偏离几何含义。",
             "所有粗位置和道路几何均从模型内部预测，不使用目标坐标或目标地图生成先验。", "",
             f"训练/验证/测试场景：{args.train_scenes}/{args.val_scenes}/{args.test_scenes}；每个原始场景只选一个非分区帧。",
             "测试集按同一SHA256排序取第257—512个场景，与第一轮诊断测试集完全分离；训练/验证划分不变。",
             f"随机种子：{args.seeds}；每组训练{args.steps}步，batch={args.batch_size}，lr={args.lr}；仅根据验证集选择检查点。",
             "编码器固定，训练及评估均使用后验均值潜变量；本轮是重建诊断，不能等同于从扩散先验生成场景的质量。", "",
             "| 指标 | 官方权重 | 原L2O微调（均值±种子标准差） | 道路先验替换（均值±种子标准差） |",
             "|---|---:|---:|---:|"]
    table = []
    for key, label in keys:
        item = {"metric": key, "baseline": baseline[key]}
        cells = []
        for variant in ("control", "prior"):
            values = [r["test"][key] for r in results if r["variant"] == variant]
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            item[variant + "_mean"] = mean
            item[variant + "_std"] = std
            cells.append(f"{mean:.6f} ± {std:.6f}")
        lines.append(f"| {label} | {baseline[key]:.6f} | {cells[0]} | {cells[1]} |")
        table.append(item)
    lines += ["", "## 实验边界与解释", "",
              "- 指标按场景等权汇总；位置/朝向/速度与中心线距离仅统计真实类别为车辆的对象。类型准确率统计所有对象。",
              "- 位置与速度按官方归一化比例换算为物理单位，不截断预测值来美化误差。位置RMSE基于场景等权平方欧氏误差。",
              "- 中心线距离使用点到线段的最短距离。1.5m阈值是诊断代理，不能等同于真实道路边界越界率或规则符合率。",
              "- 未把六类HD地图语义假装为已有输入；此版本使用车道几何、方向和L2L隐藏特征。",
              "- 深浅分支规模和中间粗位置查询是迁移设计，不是MapDiffuser整套MCDG或教师蒸馏的复现。",
              "- 对照组训练原L2O模块；替换组训练新先验分支、粗位置头和原L2O槽位FFN，并增加粗坐标监督。相同步数、数据顺序与学习率，参数量与目标函数不同，见JSON。",
              "- L2L/O2O的结构与权重未变，但O2O接收到的对象特征会因L2O替换而变化。",
              "- 冻结参数哈希检查通过，车道指标与官方基线逐场景一致。",
              "- 尚未执行50,000场景扩散生成评测或新生成环境的闭环危险交互评测。旧75场景闭环结果不能作为此改进的结果。", "",
              "## 各次训练", "", "| 组别 | seed | 可训练参数 | 验证最优步数 | 耗时（s） |", "|---|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['variant']} | {r['seed']} | {r['trainable_parameters']} | {r['best_step']} | {r['seconds']:.1f} |")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(HERE / "comparison.csv", table)
    save_json(HERE / "results.json", {"baseline": baseline, "runs": results, "comparison": table})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--train-scenes", type=int, default=1024)
    parser.add_argument("--val-scenes", type=int, default=128)
    parser.add_argument("--test-scenes", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    seed_all(0)
    save_json(HERE / "protocol.json", {**vars(args), "status": "running", "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0), "scope": "decoder-only AE posterior-mean reconstruction pilot",
              "selection": "validation selection_loss only", "original_source_modified": False})
    model, cfg = load_model()
    manifest = select_manifest(args.train_scenes, args.val_scenes, args.test_scenes)
    splits = cache_data(model, cfg, manifest, args.batch_size)
    baseline, baseline_rows = evaluate(model.decoder, splits["test"], "baseline", args.batch_size)
    save_json(HERE / "baseline.json", baseline)
    write_csv(HERE / "baseline_test_scenes.csv", baseline_rows)
    print("BASELINE", json.dumps(baseline), flush=True)
    # Cache keeps the input latent space fixed; release the encoder before training.
    base = copy.deepcopy(model.decoder).cpu()
    del model
    torch.cuda.empty_cache()
    results = []
    for seed in args.seeds:
        for variant in ("control", "prior"):
            summary_path = HERE / f"{variant}_seed{seed}/summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary["steps_run"] != args.steps:
                    raise RuntimeError("Completed run has different training budget")
            else:
                summary = train_one(base.to("cuda"), splits, variant, seed, args, baseline_rows)
            results.append(summary)
            report(baseline, results, args) if len(results) >= 2 else None
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    protocol["status"] = "completed"
    protocol["completed_runs"] = len(results)
    save_json(HERE / "protocol.json", protocol)
    save_json(HERE / "progress.json", {"stage": "completed", "runs": len(results), "report": str(HERE / "RESULTS.md")})
    print("COMPLETED", HERE / "RESULTS.md", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        save_json(HERE / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
        raise
