"""Repeat the exact post-L2O, pre-O2O adapter comparison and audit its wiring."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "road_prior_l2o_v3"
sys.path.insert(0, str(PREVIOUS))
import run as v3
import torch
from torch_geometric.data import Batch

util = v3.util
save = util.save_json
ARMS = ("control", "constant", "learned")
SETTINGS = dict(steps=1600, minimum_steps=1600, patience_steps=1601,
                eval_every=200, batch_size=4, backbone_lr=1e-5, adapter_lr=1e-4)
METRICS = (
    ("vehicle_position_mae_m", "位置误差（m）"),
    ("vehicle_heading_mae_deg", "朝向误差（°）"),
    ("vehicle_speed_mae_mps", "速度误差（m/s）"),
    ("vehicle_centerline_distance_m", "到生成中心线距离（m）"),
    ("selection_loss", "归一化重建损失"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_splits(model, cfg):
    previous_manifest = read(PREVIOUS / "manifest.json")
    signature = hashlib.sha256(json.dumps(previous_manifest, sort_keys=True).encode()).hexdigest()
    cached = torch.load(str(PREVIOUS / "encoded_cache.pt"), map_location="cpu", weights_only=False)
    if cached["manifest_sha256"] != signature:
        raise ValueError("The v3 encoded data cache differs from the v3 manifest")
    seen = set()
    for folder in ("road_prior_l2o", "road_prior_l2o_v2", "road_prior_l2o_v3"):
        seen.update(map(util.group_id, read(HERE.parent / folder / "manifest.json")["test"]))
    groups = {}
    directory = v3.ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    for item in os.scandir(directory):
        if item.name.endswith(".pkl") and item.name.rsplit("_", 2)[-2] == "0":
            group = util.group_id(item.name)
            if group not in seen:
                groups[group] = min(item.name, groups.get(group, item.name))
    ranked_groups = sorted(groups, key=lambda name: hashlib.sha256(("road_prior_v1/" + name).encode()).hexdigest())
    test = [groups[group] for group in ranked_groups[:256]]
    train, val = previous_manifest["train"], previous_manifest["val"]
    group_sets = [set(map(util.group_id, names)) for names in (train, val, test)]
    assert [len(g) for g in group_sets] == [4096, 128, 256]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    assert not group_sets[2] & seen
    save(HERE / "manifest.json", {"train": train, "val": val, "test": test,
                                  "test_selection": "First 256 regular scenes by v3 SHA256 rank after excluding previous test scenes"})
    # Re-encode only the fresh test scenes. The empty splits are valid here.
    fresh = util.cache_data(model, cfg, {"train": [], "val": [], "test": test}, SETTINGS["batch_size"])
    return {**cached["splits"], "test": fresh["test"]}


def check_wiring(base, val, probes):
    """Check real FAB inputs with intentionally nonzero, nonuniform gates."""
    batch = Batch.from_data_list(val[:4]).to("cuda")
    decoder = v3.build(base, "learned", 1, probes)
    for block in decoder.decoder_transformer_blocks:
        block.capture_features = True
        block.gamma.data.fill_(0.25)
    captured = [{}, {}]
    handles = []
    for index, block in enumerate(decoder.decoder_transformer_blocks):
        def weight_hook(module, inputs, output, slot=captured[index]):
            slot["weight"] = output.detach()

        def input_hook(module, inputs, slot=captured[index]):
            slot["o2o_input"] = inputs[0].detach()

        handles.append(block.prior.register_forward_hook(weight_hook))
        handles.append(block.a2a_transformer_layer.register_forward_pre_hook(input_hook))
    with torch.no_grad():
        v3.decode(decoder, batch)
    per_block = []
    for block, slot in zip(decoder.decoder_transformer_blocks, captured):
        u, weight, actual = block.last_u, slot["weight"], slot["o2o_input"]
        assert weight.shape == (len(u), 1)
        assert torch.isfinite(weight).all() and ((0 <= weight) & (weight <= 1)).all()
        assert float(weight.std()) > 0
        expected = u + 0.25 * weight * u
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.equal(actual, u)
        per_block.append({"o2o_input_formula_max_error": float((actual - expected).abs().max()),
                          "o2o_input_change_max": float((actual - u).abs().max()),
                          "sampled_weight_std": float(weight.std())})
    for handle in handles:
        handle.remove()
    # At zero strength the map's gradient is zero by construction. This nonzero
    # diagnostic confirms the reconstruction objective reaches the map CNN.
    _, extra = v3.configure_trainable(decoder, "learned")
    v3.loss(v3.decode(decoder, batch), batch).backward()
    for block, result in zip(decoder.decoder_transformer_blocks, per_block):
        assert torch.isfinite(block.gamma.grad) and block.gamma.grad.abs() > 0
        grads = [p.grad for p in block.prior.parameters() if p.grad is not None]
        assert all(torch.isfinite(grad).all() for grad in grads)
        count = sum(int(torch.count_nonzero(grad)) for grad in grads)
        assert count > 0
        result["nonzero_map_parameter_gradients"] = count
        result["gamma_gradient"] = float(block.gamma.grad)
    assert all(p.grad is not None for p in extra)
    decoder.zero_grad(set_to_none=True)
    altered = batch.clone()
    altered["agent"].x.fill_(123)
    altered["lane"].x.fill_(-123)
    altered["agent"].type.zero_()
    with torch.no_grad():
        a = v3.decode(decoder, batch)
        b = v3.decode(decoder, altered)
    for lhs, rhs in zip(a, b):
        if lhs is not None:
            torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=3e-5)
    save(HERE / "implementation_checks.json", {"fabric_blocks": per_block,
         "targets_perturbed_with_gate_enabled": True, "forward_independent_of_targets_given_fixed_latents": True})


def check_identity(base, val, probes):
    # CPU reductions avoid stochastic GPU atomic accumulation in the attention
    # implementation. A separate GPU check still covers the training device.
    cpu_base = v3.copy.deepcopy(base).cpu()
    cpu_batch = Batch.from_data_list(val[:4])
    gpu_batch = cpu_batch.clone().to("cuda")
    with torch.no_grad():
        expected_cpu = v3.decode(cpu_base, cpu_batch)
        expected_gpu = v3.decode(base, gpu_batch)
        repeated_gpu = v3.decode(base, gpu_batch)

    def max_error(left, right):
        return max(float((a - b).abs().max()) for a, b in zip(left, right)
                   if a is not None and a.is_floating_point())

    result = {"gpu_same_model_repeat_max_error": max_error(expected_gpu, repeated_gpu), "arms": {}}
    for arm in ARMS:
        decoder = v3.build(base, arm, 1, probes)
        with torch.no_grad():
            actual_gpu = v3.decode(decoder, gpu_batch)
            actual_cpu = v3.decode(decoder.cpu(), cpu_batch)
        for expected, actual in zip(expected_cpu, actual_cpu):
            if expected is not None:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for expected, actual in zip(expected_gpu, actual_gpu):
            if expected is not None:
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=4e-5)
        result["arms"][arm] = {"cpu_max_error": max_error(expected_cpu, actual_cpu),
                               "gpu_max_error": max_error(expected_gpu, actual_gpu)}
    save(HERE / "initial_identity.json", result)


@contextmanager
def intervene(decoder, mode):
    handles = []
    blocks = decoder.decoder_transformer_blocks
    original = [block.gamma.detach().clone() for block in blocks]
    if mode == "off":
        for block in blocks:
            block.gamma.data.zero_()
    if mode == "scene_mean":
        def average(module, inputs, weights):
            lane_batch, agent_batch = inputs[3:5]
            n = int(lane_batch.max()) + 1
            means = weights.new_zeros(n).index_add_(0, agent_batch, weights[:, 0])
            counts = torch.bincount(agent_batch, minlength=n).clamp_min(1)
            return (means / counts)[agent_batch, None]

        for block in blocks:
            handles.append(block.prior.register_forward_hook(average))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for block, gamma in zip(blocks, original):
            block.gamma.data.copy_(gamma)


def diagnostic(base, samples, probes, checkpoint, seed, folder):
    folder.mkdir(exist_ok=True)
    decoder = v3.build(base, "learned", seed, probes)
    weights = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    decoder.load_state_dict(weights["decoder"], strict=True)
    results = {}
    for mode in ("on", "off", "scene_mean"):
        with intervene(decoder, mode):
            metrics, rows = util.evaluate(decoder, samples, "learned", SETTINGS["batch_size"])
        results[mode] = metrics
        util.write_csv(folder / f"{mode}_scenes.csv", rows)
    save(folder / "metrics.json", results)
    return results


def paired_position_deltas(folder):
    import csv

    def rows(file):
        with file.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    reference = rows(folder / "learned_seed1/test_scenes.csv")
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(reference), size=(5000, len(reference)))
    results = {}
    for label, path in {
        "control": "control_seed1/test_scenes.csv",
        "constant": "constant_seed1/test_scenes.csv",
        "off": "interventions_seed1/off_scenes.csv",
        "scene_mean": "interventions_seed1/scene_mean_scenes.csv",
    }.items():
        other = rows(folder / path)
        assert len(reference) == 256 and [r["scene"] for r in reference] == [r["scene"] for r in other]
        delta = np.array([float(a["vehicle_position_mae_m"]) - float(b["vehicle_position_mae_m"])
                          for a, b in zip(reference, other)])
        results[label] = {"difference_m": float(delta.mean()),
                          "paired_scene_ci95_m": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist()}
    return results


def report(results):
    trained = {entry["arm"]: entry for entry in results["runs"]}
    arms = ("baseline", *ARMS)
    values = {"baseline": results["baseline"], **{a: trained[a]["test"] for a in ARMS}}
    lines = ["# L2O之后、O2O之前加入道路先验", "",
             "复验沿用上一轮的插入位置。每个解码器 FAB 先执行 L2L 和原 L2O，再把道路先验更新后的对象特征送入 O2O。",
             r"原 L2O（含 FFN）输出 $U$。学习组把 $U+gamma S U$ 送入 O2O，常数组使用 $S=0.5$。",
             "道路分支沿用已有空间先验和粗坐标头。三个微调组采用相同的骨干参数范围、批次顺序和训练步数。", "",
             "新训练种子为 1。训练、验证和独立测试分别使用 4096、128 和 256 个原始场景。每组训练 1600 步，按验证重建损失选检查点，包含第 0 步。",
             "采用 1600 步做固定预算复验，上一轮训练预算为 3200 至 4000 步，因此不直接合并两轮的绝对误差。",
             "继续使用冻结编码器的后验均值测初始场景重建，测试集与之前三轮隔离。", "",
             "| 测试指标 | 官方权重 | 原 L2O 微调 | 常数先验 | 道路先验 |", "|---|---:|---:|---:|---:|"]
    for key, label in METRICS:
        lines.append("| " + label + " | " + " | ".join(f"{values[arm][key]:.6f}" for arm in arms) + " |")
    lines += ["", "| 微调组 | 实际步数 | 验证选中步数 | 骨干参数量 | 新分支可训练参数量 |",
              "|---|---:|---:|---:|---:|"]
    for a in ARMS:
        r = trained[a]
        lines.append(f"| {a} | {r['steps_run']} | {r['best_step']} | {r['backbone_parameters']} | {r['extra_parameters']} |")
    lines += ["", "同一学习组检查点的推理干预，沿用该检查点的所有训练权重。",
              "场景均值模式把每个对象的权重替换成同一场景内的平均值，保留每个场景的平均缩放量。",
              "这项诊断另在上一轮 seed=0 检查点的既有验证集上执行。", "",
              "| 检查点与数据 | 原道路先验 | 关闭先验 | 场景均值先验 |", "|---|---:|---:|---:|"]
    for name, label in (("seed1_test", "seed=1 新测试集"), ("seed0_validation", "seed=0 原验证集")):
        m = results["interventions"][name]
        lines.append(f"| {label}，位置误差（m） | " + " | ".join(f"{m[mode]['vehicle_position_mae_m']:.6f}" for mode in ("on", "off", "scene_mean")) + " |")
    lines += ["", "以下差值为道路先验减去对应方案，单位为米。区间来自对相同测试场景的配对重采样，仅反映场景抽样波动。", "",
              "| 对应方案 | 位置误差差值 | 95%区间 |", "|---|---:|---:|"]
    for name, result in results["paired_test_position"].items():
        lo, hi = result["paired_scene_ci95_m"]
        lines.append(f"| {name} | {result['difference_m']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines += ["", "逐块检查了 O2O 的实际输入、先验权重的广播维度以及地图分支的梯度。",
              "使用非零分支测得抹掉目标对象类型、平移目标车道及车辆坐标都不改变给定潜变量的前向输出。",
              "本报告的中心线距离是几何代理指标。实验范围为初始状态重建。"]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    v3.HERE = util.HERE = HERE
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    util.seed_all(0)
    save(HERE / "protocol.json", {**SETTINGS, "training_seed": 1, "status": "running",
         "placement": "after original L2O including FFN, before existing O2O", "fixed_budget": True})
    model, cfg = util.load_model()
    splits = load_splits(model, cfg)
    base = model.decoder
    probes = torch.load(str(PREVIOUS / "common_probes.pt"), map_location="cpu", weights_only=False)["heads"]
    check_wiring(base, splits["val"], probes)
    check_identity(base, splits["val"], probes)
    print("Passed module wiring, gradient, target independence and initialization checks.", flush=True)
    baseline_val, _ = util.evaluate(base, splits["val"], "baseline", SETTINGS["batch_size"])
    resolved_args = SimpleNamespace(**SETTINGS)
    previous_diagnostics = diagnostic(base, splits["val"], probes, PREVIOUS / "learned_seed0/best.pt", 0,
                                      HERE / "interventions_seed0_validation")
    print("Seed 0 checkpoint intervention completed.", flush=True)
    runs = [v3.train_arm(base, splits, probes, arm, 1, resolved_args, baseline_val) for arm in ARMS]
    scopes = [read(HERE / f"{arm}_seed1/trainable_scope.json")["backbone_names"] for arm in ARMS]
    assert scopes[0] == scopes[1] == scopes[2]
    assert all(r["steps_run"] == SETTINGS["steps"] and r["frozen_parameters_unchanged"] for r in runs)
    baseline, tested = v3.test_selected(base, splits, probes, runs, resolved_args)
    assert all(abs(r["test"]["lane_point_mae_m"] - baseline["lane_point_mae_m"]) < 1e-6 for r in tested)
    interventions = diagnostic(base, splits["test"], probes, HERE / "learned_seed1/best.pt", 1,
                               HERE / "interventions_seed1")
    assert abs(interventions["on"]["vehicle_position_mae_m"] - tested[-1]["test"]["vehicle_position_mae_m"]) < 1e-6
    results = {"baseline": baseline, "runs": tested, "implementation_checks": read(HERE / "implementation_checks.json"),
               "initial_identity": read(HERE / "initial_identity.json"),
               "interventions": {"seed1_test": interventions, "seed0_validation": previous_diagnostics},
               "paired_test_position": paired_position_deltas(HERE)}
    git_clean = subprocess.run(["git", "diff", "HEAD", "--quiet", "--exit-code"], cwd=v3.ROOT).returncode == 0
    assert git_clean, "Tracked sources changed"
    save(HERE / "results.json", results)
    report(results)
    protocol = read(HERE / "protocol.json")
    save(HERE / "protocol.json", {**protocol, "status": "completed"})
    save(HERE / "progress.json", {"stage": "completed", "trained_arms": len(runs)})
    print("COMPLETED", HERE / "RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
