"""Attach evidence-based conclusions/verification to an already completed run."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory.resolve()
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    assert progress["stage"] == "completed" and len(data["runs"]) == 6
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    protocol.update(status="completed", completed_runs=6)
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    metrics = {row["metric"]: row for row in data["comparison"]}
    position = metrics["vehicle_position_mae_m"]
    text = (folder / "RESULTS.md").read_text(encoding="utf-8").split("\n## 实测结论与核验")[0]
    conclusion = ["", "## 实测结论与核验", "",
                  f"三次替换实验的位置平均误差为 {position['prior_mean']:.4f} m；原权重为 {position['baseline']:.4f} m；同预算原L2O对照为 {position['control_mean']:.4f} m。"]
    if position["prior_mean"] > position["control_mean"]:
        conclusion += ["", "这次直接替换方案在本轮冻结骨干、有限步数的重建实验中出现明显退化，不能宣称改进有效，也不应覆盖原基线。",
                       "该结论只适用于本次实现与训练设置，不能据此否定充分适配训练后的地图先验思想。"]
    steps = {r["seed"]: r["best_step"] for r in data["runs"] if r["variant"] == "control"}
    if all(step == 0 for step in steps.values()):
        conclusion += ["", "原L2O对照组确实执行了全部训练步，但验证集最优点均为第0步，因此其测试指标与原权重一致；不是漏跑训练。"]
    verification_path = folder / "verification.json"
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        conclusion += ["", f"目标坐标/类型扰动独立性检查：{verification['no_target_coordinate_or_type_leakage']}；",
                       f"同场景单独与批量推理最大误差：{verification['same_scene_alone_vs_batched_max_error']:.3g}；",
                       f"原始场景训练/验证/测试无重叠：{verification['splits_have_no_original_scene_overlap']}；",
                       f"原官方AE权重SHA-256保持匹配：{verification['original_ae_checkpoint_sha256_matches_official']}。", "",
                       "32个测试场景的先验查询诊断（所有对象，非仅车辆）：", "",
                       "| 解码器块 | 粗查询位置误差（m） | 查询超出FOV比例 | 采样先验均值 |", "|---|---:|---:|---:|"]
        for name, value in verification["prior_diagnostics"].items():
            conclusion.append(f"| {name} | {value['coarse_query_position_mae_m_all_agents']:.3f} | {100 * value['coarse_queries_outside_fov_fraction']:.2f}% | {value['sampled_weight_mean']:.4f} |")
        if any(x["coarse_queries_outside_fov_fraction"] > 0.3 for x in verification["prior_diagnostics"].values()):
            conclusion += ["", "诊断发现较多中间粗位置查询越界；这会影响空间先验采样，是本实现的已测局限。它与移除原注意力、冻结其余网络、训练预算等影响尚未通过消融分离。"]
        elif any(x["coarse_query_position_mae_m_all_agents"] > 1.5 for x in verification["prior_diagnostics"].values()):
            conclusion += ["", "查询越界问题已大幅缓解，但粗查询仍有数米定位误差，因此先验采样仍可能偏离目标区域。不能将最终重建退化单独归因于乘法融合公式；粗定位、移除原注意力、冻结其余网络和有限训练预算尚未通过消融分离。"]
    (folder / "RESULTS.md").write_text(text + "\n".join(conclusion) + "\n", encoding="utf-8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in folder.glob("*.py")}
    (folder / "code_manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(json.dumps({"directory": str(folder), "position": position, "control_selected_steps": steps}))


if __name__ == "__main__":
    main()
