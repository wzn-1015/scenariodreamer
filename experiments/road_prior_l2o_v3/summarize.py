"""Attach paired held-out uncertainty and a bounded interpretation."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    folder = Path(__file__).resolve().parent
    results = json.loads((folder / "results.json").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    assert protocol["status"] == "completed"
    seeds = sorted({r["seed"] for r in results["runs"]})
    fields = ["vehicle_position_mae_m", "vehicle_heading_mae_deg", "vehicle_speed_mae_mps", "vehicle_centerline_distance_m"]
    rng = np.random.default_rng(20261201)
    uncertainty = []
    for other in ("control", "constant"):
        for field in fields:
            pairs = []
            for seed in seeds:
                learned = read_rows(folder / f"learned_seed{seed}/test_scenes.csv")
                reference = read_rows(folder / f"{other}_seed{seed}/test_scenes.csv")
                assert [r["scene"] for r in learned] == [r["scene"] for r in reference]
                pairs.append([float(a[field]) - float(b[field]) for a, b in zip(learned, reference)])
            pairs = np.asarray(pairs)
            estimates = []
            for _ in range(5000):
                seed_draw = rng.integers(0, len(seeds), len(seeds))
                scene_draw = rng.integers(0, pairs.shape[1], pairs.shape[1])
                estimates.append(pairs[seed_draw][:, scene_draw].mean())
            low, high = np.quantile(estimates, [0.025, 0.975])
            uncertainty.append({"comparison": f"learned_minus_{other}", "metric": field,
                                "difference": float(pairs.mean()), "ci95_low": float(low), "ci95_high": float(high)})
    artifact = {"seeds": seeds, "bootstrap_samples": 5000,
                "unit": "paired original scene; resample seed then scene",
                "warning": "A one-seed interval captures scene variability only, not training-seed uncertainty.",
                "comparisons": uncertainty}
    (folder / "paired_test_uncertainty.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    text = (folder / "RESULTS.md").read_text(encoding="utf-8").split("\n## 完成后的核验与判断")[0]
    gate = results["screening"]
    extra = ["", "## 完成后的核验与判断", "",
             f"本轮完成{len(results['runs'])}组微调，随机种子为{seeds}。所有组均从浮点容差内一致的原模型输出开始。"]
    if not gate["passes"]:
        extra += ["", "学习道路先验组没有达到预先设定的验证集筛选门槛，因此没有扩展到三个种子。",
                  "这轮可用于判断训练稳定性及是否值得扩大实验，尚无充分证据认定道路空间先验带来独立收益。"]
    else:
        extra += ["", "学习道路先验组达到了预先设定的验证集筛选门槛，已完成三个种子的确认对照；测试集比较及不确定性如下。"]
    extra += ["", f"验证筛选：学习组损失={gate['learned_loss']:.8f}，最强对照损失={gate['reference_loss']:.8f}。",
              "", "测试集配对位置误差差值（学习先验减去对照；负值更好）：", "",
              "| 对照 | 平均差值（m） | 配对bootstrap 95%区间（m） |", "|---|---:|---:|"]
    for row in uncertainty:
        if row["metric"] == "vehicle_position_mae_m":
            extra.append(f"| {row['comparison']} | {row['difference']:+.6f} | [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] |")
    if len(seeds) == 1:
        extra += ["", "上述区间仅反映测试场景抽样波动，未覆盖训练种子波动，不能据此宣称稳定的多种子提升。"]
    audit_path = folder / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        extra += ["", f"原权重SHA-256匹配：{audit['original_checkpoint_sha256_matches_official']}；原源码未改：{audit['official_source_unchanged']}；",
                  f"骨干解冻范围一致：{audit['backbone_scopes_equal']}；车道指标不变：{audit['lane_metrics_unchanged']}；",
                  f"强制非零分支后目标坐标/类型扰动独立性：{audit['no_target_coordinate_or_type_leakage']}。"]
    extra += ["", "本轮没有删除原L2O，也没有验证完全替换的最终性能；没有生成新的5万场景或进行新的闭环危险交互评测。"]
    (folder / "RESULTS.md").write_text(text + "\n".join(extra) + "\n", encoding="utf-8")
    (folder / "code_manifest.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in folder.glob("*.py")}, indent=2), encoding="utf-8")
    print(json.dumps({"screening": gate, "paired_position": [x for x in uncertainty if x["metric"] == fields[0]]}))


if __name__ == "__main__":
    main()
