"""Identity-preserving road-prior screening with matched backbone adaptation.

No official source or checkpoint is overwritten. Imported v2 utilities provide
the official preprocessing/encoder and the previously documented physical-unit
metrics. v2.decode is replaced in this process only to pass graph batch context.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "road_prior_l2o_v2"))
sys.path.insert(0, str(ROOT))
import study as util
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from utils.data_container import get_edge_indices
from utils.layers import ResidualMLP

save = util.save_json
util.HERE = HERE


def decode(decoder, batch, variant="baseline"):
    for block in decoder.decoder_transformer_blocks:
        if isinstance(block, AugmentedFAB):
            block.context = (batch["lane"].batch, batch["agent"].batch)
    a2a, l2l, l2a = get_edge_indices(batch)
    return decoder(batch["agent"].z, batch["lane"].z, a2a, l2l, l2a)


util.decode = decode


def manifest(args):
    path = HERE / "manifest.json"
    expected = {"train": args.train_scenes, "val": args.val_scenes,
                "test": args.test_scenes, "test_offset": 512}
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["requested_sizes"] == expected
        return result
    def ranked(split):
        groups = {}
        for item in os.scandir(ROOT / "scenario_dreamer_ae_preprocess_waymo" / split):
            if item.name.endswith(".pkl") and item.name.rsplit("_", 2)[-2] == "0":
                group = util.group_id(item.name)
                groups[group] = min(item.name, groups.get(group, item.name))
        return sorted(groups.items(), key=lambda x: hashlib.sha256(("road_prior_v1/" + x[0]).encode()).hexdigest())
    train, test = ranked("train"), ranked("test")
    assert len(train) >= args.train_scenes + args.val_scenes and len(test) >= 512 + args.test_scenes
    result = {"requested_sizes": expected,
              "train": [name for _, name in train[args.val_scenes:args.val_scenes+args.train_scenes]],
              "val": [name for _, name in train[:args.val_scenes]],
              "test": [name for _, name in test[512:512+args.test_scenes]],
              "selection": "same SHA256 ranking; one regular frame per scene; new test ranks 512 onward"}
    sets = {s: set(map(util.group_id, result[s])) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    for previous in ("road_prior_l2o", "road_prior_l2o_v2"):
        old = json.loads((HERE.parent / previous / "manifest.json").read_text(encoding="utf-8"))
        assert not sets["test"] & set(map(util.group_id, old["test"]))
    save(path, result)
    return result


class AugmentedFAB(nn.Module):
    def __init__(self, block, mode):
        super().__init__()
        # Exact original modules and forward order, including full L2O FFN.
        for name in ("l2l_transformer_layer", "downsample_lane_emb", "l2a_transformer_layer",
                     "a2a_transformer_layer", "update_edge_embeddings"):
            setattr(self, name, getattr(block, name))
        self.mode = mode
        self.coarse_agent = ResidualMLP(256, 256, 2, 2)
        self.coarse_lane = ResidualMLP(512, 256, 2, 40)
        self.prior = util.MapSpatialPrior(512)
        self.gamma = nn.Parameter(torch.zeros(()))
        self.context = None
        self.capture_features = False
        self.last_u = None
        self.last_lane = None

    def forward(self, agent_embeddings, lane_embeddings, lane_conn_embeddings,
                edge_emb, a2a_edge_index, l2l_edge_index, l2a_edge_index):
        lane_embeddings = self.l2l_transformer_layer(lane_embeddings, lane_conn_embeddings, l2l_edge_index)
        lane_down = self.downsample_lane_emb(lane_embeddings)
        combined = torch.cat([lane_down, agent_embeddings], dim=0)
        combined = self.l2a_transformer_layer(combined, None, l2a_edge_index)
        u = combined[len(lane_embeddings):]
        if self.capture_features:
            self.last_u, self.last_lane = u.detach(), lane_embeddings.detach()
        if self.mode == "constant":
            u = u + self.gamma * 0.5 * u
        elif self.mode == "learned":
            with torch.no_grad():
                xy = self.coarse_agent(u.detach())
                points = self.coarse_lane(lane_embeddings.detach()).reshape(-1, 20, 2)
            lb, ab = self.context
            weight = self.prior(lane_embeddings.detach(), points, xy, lb, ab)
            u = u + self.gamma * weight * u
        agent_embeddings = self.a2a_transformer_layer(u, None, a2a_edge_index)
        lane_conn_embeddings = self.update_edge_embeddings(lane_down, l2l_edge_index, lane_conn_embeddings)
        return agent_embeddings, lane_embeddings, lane_conn_embeddings


def build(base, mode, seed, probes=None):
    util.seed_all(seed)
    decoder = copy.deepcopy(base).eval().requires_grad_(False)
    decoder.decoder_transformer_blocks = nn.ModuleList([AugmentedFAB(b, mode) for b in decoder.decoder_transformer_blocks])
    decoder.to("cuda").requires_grad_(False)
    if probes is not None:
        for index, block in enumerate(decoder.decoder_transformer_blocks):
            block.coarse_agent.load_state_dict(probes[index]["agent"])
            block.coarse_lane.load_state_dict(probes[index]["lane"])
    return decoder


def loss(output, batch):
    target = batch["agent"].x.float()
    ab = batch["agent"].batch
    regression = util.scene_mean((output[0] - target).abs().mean(-1), ab).mean()
    classification = util.scene_mean(F.cross_entropy(output[1], batch["agent"].type.argmax(-1), reduction="none"), ab).mean()
    return regression + classification


def collect_probe_features(base, splits):
    path = HERE / "probe_features.pt"
    if path.exists():
        return torch.load(str(path), weights_only=False)
    decoder = build(base, "control", 700)
    for block in decoder.decoder_transformer_blocks:
        block.capture_features = True
    result = {}
    for split in ("train", "val"):
        features = []
        for start in range(0, len(splits[split]), 4):
            chunk = splits[split][start:start+4]
            batch = Batch.from_data_list(chunk).to("cuda")
            with torch.no_grad():
                decode(decoder, batch)
            for j in range(len(chunk)):
                am, lm = batch["agent"].batch == j, batch["lane"].batch == j
                record = {"xy": batch["agent"].x[am, :2].float().cpu(),
                          "points": batch["lane"].x[lm].float().cpu()}
                for k, block in enumerate(decoder.decoder_transformer_blocks):
                    record[f"u{k}"] = block.last_u[am].half().cpu()
                    record[f"l{k}"] = block.last_lane[lm].half().cpu()
                features.append(record)
            if start % 512 == 0:
                print("probe_features", split, start, len(splits[split]), flush=True)
                save(HERE / "progress.json", {"stage": "probe_features", "split": split,
                     "done": start + len(chunk), "total": len(splits[split])})
        result[split] = features
    torch.save(result, path)
    del decoder
    torch.cuda.empty_cache()
    return result


def probe_batch(records):
    result = {name: torch.cat([r[name] for r in records]).to("cuda").float() for name in records[0]}
    result["ab"] = torch.cat([torch.full((len(r["xy"]),), i, dtype=torch.long) for i, r in enumerate(records)]).to("cuda")
    result["lb"] = torch.cat([torch.full((len(r["points"]),), i, dtype=torch.long) for i, r in enumerate(records)]).to("cuda")
    return result


@torch.no_grad()
def evaluate_probes(heads, features):
    rows = []
    for start in range(0, len(features), 8):
        batch = probe_batch(features[start:start+8])
        for index, pair in enumerate(heads):
            xy = pair["agent"](batch[f"u{index}"])
            points = pair["lane"](batch[f"l{index}"]).reshape(-1, 20, 2)
            rows.append([index, float(util.scene_mean((xy - batch["xy"]).norm(dim=-1) * 32, batch["ab"]).mean()),
                         float(util.scene_mean((points - batch["points"]).abs().mean((1, 2)) * 32, batch["lb"]).mean())])
    import numpy as np
    return {f"block{k}": {"agent_position_mae_m": float(np.mean([r[1] for r in rows if r[0] == k])),
                          "lane_coordinate_mae_m": float(np.mean([r[2] for r in rows if r[0] == k]))} for k in range(2)}


def train_probes(base, splits, args):
    path = HERE / "common_probes.pt"
    if path.exists():
        saved = torch.load(str(path), weights_only=False)
        return saved["heads"]
    features = collect_probe_features(base, splits)
    util.seed_all(700)
    heads = nn.ModuleList([nn.ModuleDict({"agent": ResidualMLP(256, 256, 2, 2),
                                         "lane": ResidualMLP(512, 256, 2, 40)}) for _ in range(2)]).to("cuda")
    optimizer = torch.optim.AdamW(heads.parameters(), lr=3e-4, weight_decay=1e-4)
    order_rng = random.Random(700)
    best_score = float("inf")
    best = None
    history = []
    started = time.time()
    for step in range(1, args.probe_steps + 1):
        records = [features["train"][i] for i in order_rng.sample(range(len(features["train"])), 8)]
        batch = probe_batch(records)
        objective = 0
        for index, pair in enumerate(heads):
            xy = pair["agent"](batch[f"u{index}"])
            points = pair["lane"](batch[f"l{index}"]).reshape(-1, 20, 2)
            objective = objective + util.scene_mean((xy - batch["xy"]).abs().mean(-1), batch["ab"]).mean()
            objective = objective + util.scene_mean((points - batch["points"]).abs().mean((1, 2)), batch["lb"]).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 10)
        optimizer.step()
        if step == 1 or step % 250 == 0 or step == args.probe_steps:
            val = evaluate_probes(heads, features["val"])
            score = sum(x["agent_position_mae_m"] + x["lane_coordinate_mae_m"] for x in val.values())
            history.append({"step": step, "validation": val, "seconds": time.time() - started})
            if score < best_score:
                best_score = score
                best = [{"agent": {k: v.detach().cpu().clone() for k, v in pair["agent"].state_dict().items()},
                         "lane": {k: v.detach().cpu().clone() for k, v in pair["lane"].state_dict().items()}} for pair in heads]
            save(HERE / "probe_history.json", history)
            save(HERE / "progress.json", {"stage": "probe_train", "step": step, "total": args.probe_steps,
                 "validation": val, "seconds": time.time() - started})
            print("probes", step, json.dumps(val), flush=True)
    torch.save({"heads": best, "best_validation_score": best_score, "history": history}, path)
    del heads, optimizer, features
    torch.cuda.empty_cache()
    return best


def configure_trainable(decoder, mode):
    backbone = []
    extra = []
    decoder.requires_grad_(False)
    for block in decoder.decoder_transformer_blocks:
        block.l2a_transformer_layer.requires_grad_(True)
        block.a2a_transformer_layer.requires_grad_(True)
        backbone.extend(block.l2a_transformer_layer.parameters())
        backbone.extend(block.a2a_transformer_layer.parameters())
        if mode in ("constant", "learned"):
            block.gamma.requires_grad_(True)
            extra.append(block.gamma)
        if mode == "learned":
            block.prior.requires_grad_(True)
            extra.extend(block.prior.parameters())
    for head in (decoder.pred_agent_states, decoder.pred_agent_types):
        head.requires_grad_(True)
        backbone.extend(head.parameters())
    return backbone, extra


def identity_check(base, splits, probes):
    batch = Batch.from_data_list(splits["val"][:4]).to("cuda")
    with torch.no_grad():
        expected = decode(base, batch)
    result = {}
    for mode in ("control", "constant", "learned"):
        decoder = build(base, mode, 0, probes)
        with torch.no_grad():
            actual = decode(decoder, batch)
        error = max(float((x - y).abs().max()) for x, y in zip(expected, actual) if x is not None and x.is_floating_point())
        result[mode] = {"max_error": error, "passes": error < 2e-5,
                        "gamma": [float(b.gamma) for b in decoder.decoder_transformer_blocks]}
        assert result[mode]["passes"], result
        del decoder
    save(HERE / "initial_identity.json", result)
    return result


def train_arm(base, splits, probes, mode, seed, args, baseline_val):
    folder = HERE / f"{mode}_seed{seed}"
    folder.mkdir(exist_ok=True)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    decoder = build(base, mode, seed, probes)
    backbone, extra = configure_trainable(decoder, mode)
    frozen_before = util.frozen_digest(decoder)
    backbone_names = [name for name, p in decoder.named_parameters() if p.requires_grad and ".prior." not in name and not name.endswith(".gamma")]
    save(folder / "trainable_scope.json", {"backbone_names": backbone_names,
         "backbone_parameters": sum(p.numel() for p in backbone), "extra_parameters": sum(p.numel() for p in extra)})
    groups = [{"params": backbone, "lr": args.backbone_lr}]
    if extra:
        groups.append({"params": extra, "lr": args.adapter_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    best_val = dict(baseline_val)
    best_step = 0
    best = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
    history = []
    order_rng = random.Random(10000 + seed)
    order = []
    started = time.time()
    last_improvement = 0
    actual_steps = 0
    for step in range(1, args.steps + 1):
        if len(order) < args.batch_size:
            order.extend(order_rng.sample(range(len(splits["train"])), len(splits["train"])))
        indices, order = order[:args.batch_size], order[args.batch_size:]
        batch = Batch.from_data_list([splits["train"][i] for i in indices]).to("cuda")
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * min(1.0, step / 100)
        decoder.train()
        optimizer.zero_grad(set_to_none=True)
        output = decode(decoder, batch)
        objective = loss(output, batch)
        if not torch.isfinite(objective):
            raise RuntimeError("Nonfinite loss")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(backbone + extra, 10)
        optimizer.step()
        actual_steps = step
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val, _ = util.evaluate(decoder, splits["val"], mode, args.batch_size)
            gamma = [float(b.gamma.detach()) for b in decoder.decoder_transformer_blocks]
            history.append({"step": step, "train_loss": float(objective.detach()), "validation": val,
                            "gamma": gamma, "seconds": time.time() - started})
            if val["selection_loss"] < best_val["selection_loss"]:
                # min_delta only affects patience, not exact best-checkpoint selection.
                if val["selection_loss"] < best_val["selection_loss"] * 0.999:
                    last_improvement = step
                best_val, best_step = val, step
                best = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
            save(folder / "history.json", history)
            save(HERE / "progress.json", {"stage": "train", "arm": mode, "seed": seed, "step": step,
                 "maximum_steps": args.steps, "best_step": best_step, "validation_loss": val["selection_loss"],
                 "gamma": gamma, "elapsed_seconds": time.time() - started})
            print(mode, seed, step, "val", round(val["selection_loss"], 7), "pos", round(val["vehicle_position_mae_m"], 5),
                  "gamma", [round(x, 6) for x in gamma], "seconds", round(time.time() - started, 1), flush=True)
            if step >= args.minimum_steps and step - last_improvement >= args.patience_steps:
                break
    assert util.frozen_digest(decoder) == frozen_before, "Frozen parameters changed"
    decoder.load_state_dict(best, strict=True)
    selected_val, rows = util.evaluate(decoder, splits["val"], mode, args.batch_size)
    summary = {"arm": mode, "seed": seed, "steps_run": actual_steps, "best_step": best_step,
               "validation": selected_val, "gamma": [float(b.gamma.detach()) for b in decoder.decoder_transformer_blocks],
               "backbone_parameters": sum(p.numel() for p in backbone), "extra_parameters": sum(p.numel() for p in extra),
               "frozen_parameters_unchanged": True, "seconds": time.time() - started}
    torch.save({"mode": mode, "seed": seed, "decoder": best, "summary": summary}, folder / "best.pt")
    save(summary_path, summary)
    util.write_csv(folder / "validation_scenes.csv", rows)
    del decoder, optimizer, best
    torch.cuda.empty_cache()
    return summary


def screening(summaries, baseline_val):
    by_arm = {s["arm"]: s for s in summaries if s["seed"] == 0}
    learned = by_arm["learned"]["validation"]
    reference_loss = min(baseline_val["selection_loss"], by_arm["control"]["validation"]["selection_loss"],
                         by_arm["constant"]["validation"]["selection_loss"])
    reference_position = min(baseline_val["vehicle_position_mae_m"], by_arm["control"]["validation"]["vehicle_position_mae_m"])
    passes = learned["selection_loss"] <= reference_loss * 0.99 and learned["vehicle_position_mae_m"] <= reference_position * 1.02
    return {"passes": passes, "validation_only": True,
            "criterion": "learned normalized agent L1+CE at least 1% better than baseline/control/constant; vehicle position <=1.02*best baseline/control",
            "reference_loss": reference_loss, "learned_loss": learned["selection_loss"],
            "reference_position_m": reference_position, "learned_position_m": learned["vehicle_position_mae_m"],
            "interpretation": "Engineering screening threshold, not a statistical significance claim."}


def test_selected(base, splits, probes, summaries, args):
    tests = []
    baseline, rows = util.evaluate(base, splits["test"], "baseline", args.batch_size)
    save(HERE / "baseline_test.json", baseline)
    util.write_csv(HERE / "baseline_test_scenes.csv", rows)
    for summary in summaries:
        folder = HERE / f"{summary['arm']}_seed{summary['seed']}"
        decoder = build(base, summary["arm"], summary["seed"], probes)
        checkpoint = torch.load(str(folder / "best.pt"), weights_only=False, map_location="cpu")
        decoder.load_state_dict(checkpoint["decoder"], strict=True)
        metrics, rows = util.evaluate(decoder, splits["test"], summary["arm"], args.batch_size)
        save(folder / "test.json", metrics)
        util.write_csv(folder / "test_scenes.csv", rows)
        tests.append({**summary, "test": metrics})
        del decoder, checkpoint
        torch.cuda.empty_cache()
    return baseline, tests


def write_report(baseline, summaries, gate, args):
    import numpy as np
    labels = [("vehicle_position_mae_m", "车辆位置平均误差（m）"), ("vehicle_heading_mae_deg", "朝向MAE（度）"),
              ("vehicle_speed_mae_mps", "速度MAE（m/s）"), ("vehicle_centerline_distance_m", "到生成中心线距离（m）"),
              ("vehicle_centerline_over_1_5m_rate", "中心线距离>1.5m比例"), ("agent_type_accuracy", "对象类型准确率"),
              ("lane_point_mae_m", "车道坐标MAE（m）")]
    lines = ["# 零初始化道路先验增强：四组筛选实验", "",
             "保留解码器原L2O，令 U_new=U+gamma*S*U，gamma从0开始。常数组S=0.5；学习组S由地图空间先验产生。",
             "L2L、车辆间注意力的结构未变。微调组共同训练原L2O、车辆间注意力和最终对象输出头；L2L/车道流、编码器及LDM冻结。",
             "三组骨干训练参数名称必须完全相同。学习组另训练地图CNN与gamma，常数组另训练gamma；参数量不同如实报告。",
             "粗位置头先在冻结原模型的中间特征上独立训练，按验证集选择后在三组微调中冻结；不把坐标辅助损失加入主比较。", "",
             f"训练/验证/测试：{args.train_scenes}/{args.val_scenes}/{args.test_scenes}个原始场景；后验均值重建，非扩散先验生成。",
             "测试集为新的SHA256排名第513个起，与前两轮测试集无原始场景重叠。", "",
             f"骨干lr={args.backbone_lr}，新增分支lr={args.adapter_lr}；100步线性warmup，batch={args.batch_size}。",
             f"共同上限{args.steps}步；至少{args.minimum_steps}步后，验证损失{args.patience_steps}步无实质改善则早停，规则相同但实际步数可不同。",
             "只根据验证集agent归一化L1+类型CE选择检查点，包含初始化第0步。测试集不参与筛选。", "",
             f"单种子筛选是否通过：**{gate['passes']}**。门槛为相对最强对照验证损失改善至少1%，且车辆位置误差不退化超过2%；这是工程门槛，不是显著性结论。", "",
             "| 指标 | 原始权重 | 原L2O微调 | 常数先验增强 | 学习道路先验增强 |", "|---|---:|---:|---:|---:|"]
    comparison = []
    for key, label in labels:
        row = {"metric": key, "baseline": baseline[key]}
        cells = []
        for arm in ("control", "constant", "learned"):
            values = [s["test"][key] for s in summaries if s["arm"] == arm]
            row[arm + "_mean"] = float(np.mean(values))
            row[arm + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            cells.append(f"{row[arm+'_mean']:.6f}" + (f" ± {row[arm+'_std']:.6f}" if len(values) > 1 else ""))
        lines.append(f"| {label} | {baseline[key]:.6f} | {' | '.join(cells)} |")
        comparison.append(row)
    lines += ["", "| 组别 | seed | 最优步 | 实际训练步 | 骨干参数 | 新增可训练参数 | gamma |", "|---|---:|---:|---:|---:|---:|---|"]
    for s in summaries:
        lines.append(f"| {s['arm']} | {s['seed']} | {s['best_step']} | {s['steps_run']} | {s['backbone_parameters']} | {s['extra_parameters']} | {s['gamma']} |")
    lines += ["", "## 解释边界", "",
              "- 先验由中心线几何、方向和L2L特征产生，不宣称有当前输入未提供的实虚线或通行权语义。",
              "- gamma可正可负，因此允许学习增强或减弱；gamma初始化为0时保持原模型输出。",
              "- 改进组最佳点若为0，表示训练未得到优于初始权重的验证检查点，不表示漏跑。",
              "- 中心线距离是代理诊断，不是道路边界越界率或交通规则违反率。",
              "- 未执行新的50,000场景生成或75场景闭环危险交互评测，不能用本轮重建误差代替这些结果。",
              "- 未过筛选时不扩展随机种子；单种子结果不能称为已验证的稳定改进。"]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    util.write_csv(HERE / "comparison.csv", comparison)
    save(HERE / "results.json", {"baseline": baseline, "runs": summaries, "screening": gate, "comparison": comparison})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-scenes", type=int, default=4096)
    parser.add_argument("--val-scenes", type=int, default=128)
    parser.add_argument("--test-scenes", type=int, default=256)
    parser.add_argument("--probe-steps", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--minimum-steps", type=int, default=1600)
    parser.add_argument("--patience-steps", type=int, default=1600)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--adapter-lr", type=float, default=1e-4)
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    previous_protocol = HERE / "protocol.json"
    if previous_protocol.exists():
        previous = json.loads(previous_protocol.read_text(encoding="utf-8"))
        mismatches = [key for key, value in vars(args).items() if previous.get(key) != value]
        if mismatches:
            raise RuntimeError(f"Existing run uses different settings: {mismatches}; use a separate experiment directory")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    util.seed_all(0)
    protocol = {**vars(args), "status": "running", "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0), "screening_seed": 0, "automatic_confirmation_seeds_if_pass": [1, 2],
                "selection": "validation only", "test_offset": 512, "objective": "scene-weighted normalized agent L1 + agent type CE",
                "main_auxiliary_coordinate_loss": False, "gamma_initialization": 0,
                "coarse_heads": "pretrain on fixed baseline intermediate features; frozen in main arms"}
    save(HERE / "protocol.json", protocol)
    model, cfg = util.load_model()
    selected = manifest(args)
    splits = util.cache_data(model, cfg, selected, args.batch_size)
    baseline_val, rows = util.evaluate(model.decoder, splits["val"], "baseline", args.batch_size)
    save(HERE / "baseline_validation.json", baseline_val)
    util.write_csv(HERE / "baseline_validation_scenes.csv", rows)
    base = copy.deepcopy(model.decoder).cpu()
    del model
    torch.cuda.empty_cache()
    base.to("cuda")
    probes = train_probes(base, splits, args)
    identity_check(base, splits, probes)
    results = []
    for arm in ("control", "constant", "learned"):
        results.append(train_arm(base, splits, probes, arm, 0, args, baseline_val))
    scopes = [json.loads((HERE / f"{a}_seed0/trainable_scope.json").read_text())["backbone_names"]
              for a in ("control", "constant", "learned")]
    assert scopes[0] == scopes[1] == scopes[2], "Backbone scopes differ"
    gate = screening(results, baseline_val)
    save(HERE / "screening.json", gate)
    if gate["passes"]:
        for seed in (1, 2):
            for arm in ("control", "constant", "learned"):
                results.append(train_arm(base, splits, probes, arm, seed, args, baseline_val))
    baseline_test, tested = test_selected(base, splits, probes, results, args)
    write_report(baseline_test, tested, gate, args)
    tracked_clean = subprocess.run(["git", "diff", "HEAD", "--quiet", "--exit-code"], cwd=ROOT).returncode == 0
    save(HERE / "verification.json", {"initial_identity_passed": True, "backbone_trainable_scopes_equal": True,
         "all_frozen_hash_checks_passed": all(s["frozen_parameters_unchanged"] for s in results),
         "new_test_excludes_prior_tests": True, "official_tracked_source_unchanged": tracked_clean,
         "test_not_used_for_screening": True})
    assert tracked_clean
    protocol.update(status="completed", completed_training_arms=len(results), screening_passed=gate["passes"])
    save(HERE / "protocol.json", protocol)
    save(HERE / "progress.json", {"stage": "completed", "trained_arms": len(results), "screening": gate})
    save(HERE / "code_manifest.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
    print("COMPLETED", HERE / "RESULTS.md", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        import traceback
        save(HERE / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
        raise
