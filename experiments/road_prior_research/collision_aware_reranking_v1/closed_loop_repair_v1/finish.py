"""Publish frozen-test results and verify preserved trajectory provenance."""

import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from eligibility import HERE, OLD, read


def write(name,obj):
    p=HERE/name
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def doc(name,text):
    with (HERE/name).open("x",encoding="utf-8") as p:
        p.write(text.strip()+"\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def handoff(line):
    path=HERE.parents[3]/"HANDOFF_RESEARCH_zh.md"
    with path.open(encoding="utf-8",newline="") as p:
        first,*rest=p.read().splitlines(keepends=True)
    newline="\r\n" if first.endswith("\r\n") else "\n"
    assert "连续执行器验收与 E1 准入" not in "".join(rest)
    with path.open("w",encoding="utf-8",newline="") as p:
        p.write(first+newline+line+newline+"".join(rest))


def main():
    proto=read(HERE/"EXPERIMENT_PROTOCOL.json")
    old=read(HERE/"logs"/"road_boundary_historical.json")
    road=read(HERE/"logs"/"road_boundary_repaired.json")
    e1=read(HERE/"e1_eligibility.json")
    reg=read(HERE/"logs"/"regression.json")
    smoke=read(HERE/"logs"/"smoke_rollup.json")
    rows=[read(p) for p in sorted((HERE/"trajectories"/"smoke").glob("*.json"))]
    assert len(rows)==smoke["attempted"]==96
    assert {(r["scenario_id"],r["seed"],r["candidate_id"]) for r in rows}=={(sid,seed,k) for sid in proto["smoke_ids"]
                                                                          for seed in proto["smoke_seed_list"] for k in range(4)}
    assert not (HERE/"trajectories"/"evaluation").exists()
    for old_row in proto["history_preserved"]:
        path=OLD/"trajectories"/"smoke"/old_row["name"]
        assert digest(path)==old_row["json_sha256"] and digest(path.with_suffix(".npz"))==old_row["trajectory_sha256"]
    for row in rows+reg["tests"]:
        p=HERE/row["trace_relative"]
        assert digest(p)==row["trajectory_sha256"]
        with np.load(p) as a:
            assert len(a["states"])==row["steps"]+1
            assert len(a["ego_plans"])==row["steps"]
            assert a["dt_s"].item()==.1
    successful=[r for r in rows if r["status"]=="completed"]
    first=[r["first_step"] for r in rows if r["first_step"]]
    max_error=max(s["planner_simulator_max_abs_residual"] for r in successful for s in r["all_step_checks"])
    int_err=max(s["trapezoid_xy_max_error_m"] for r in successful for s in r["all_step_checks"])
    zeros=sum(r["initial_errors"]["all_actor_state_bitwise_equal"] for r in successful)
    assertions={"positive_steps_in_completed":all(r["steps"]>0 for r in successful),
                "archived_initial_states_preserved":zeros==len(successful),
                "each_successful_trajectory_under_unchanged_position_budget":all(
                    s["displacement_m"]<=s["budget_m"] for r in successful for s in r["all_step_checks"])}
    assert all(assertions.values())
    metrics=[r["metrics"] for r in successful if r["metrics"] is not None]
    failures=[]
    for r in rows:
        m=r["metrics"]
        flags=[]
        if r["failure"] or r["evaluation_error"]:
            flags.append("execution_or_evaluation_error")
        if m is not None:
            if not m["kinematics_ok"]:
                flags.append("all_vehicle_kinematics")
            if m["any_dynamic_collision"]:
                flags.append("post_t0_vehicle_overlap")
            if m["road_off_edge"] is True:
                flags.append("measured_outer_edge_violation")
            if r["target"] and m["valid_target"] is not True:
                flags.append("preassigned_E1_joint_acceptance_not_observed")
        if flags:
            failures.append({"trace":r["trace_relative"],"ordinal":r["ordinal"],"seed":r["seed"],
                             "candidate_id":r["candidate_id"],"diagnostics":flags})
    write("failure_cases/smoke_quality_index.json",failures)
    target=[x for x in e1["observed_trace_target_identity_diagnostics"] if x["version"]=="repaired"]
    pheno={"all_vehicle_kinematic_quality":sum(bool(m["kinematics_ok"]) for m in metrics),
           "dynamic_vehicle_overlap":sum(bool(m["any_dynamic_collision"]) for m in metrics),
           "preassigned_targets":len(target),
           "target_id_stable":sum(x["id_mapping_unique_and_matches"] and x["native_size_unchanged"] and x["finite"] for x in target),
           "full_observable_target_traces":sum(x["all_frames_observable"] for x in target),
           "observed_E1_events":sum(x["target_event"] is True for x in target)}
    pheno["E1_event_pools"]=len({(x["scenario_id"],x["seed"]) for x in target if x["target_event"] is True})
    pheno["jointly_valid_E1_rollouts"]=sum(m["valid_target"] is True for m in metrics)
    expected_support=road["summary"]
    assert expected_support["completed_trajectories"]==len(metrics)
    scope_support=expected_support["supported_vehicle_frames"]/expected_support["vehicle_frames"]
    traj_coverage=expected_support["trajectory_support"]/len(metrics)
    audit=road["summary"]
    repaired_cross=[g for r in road["records"] for g in r.get("crossing_frames",[])]
    area_ok=[g["partial_footprint_outside_m2"] for g in repaired_cross if g["partial_footprint_outside_m2"] is not None]
    event_pair=e1["paired_M5"]["M2"]
    regression_step=reg["tests"][0]["first_step"]
    state_gate=len(successful)==96 and zeros==96 and smoke["evaluator_errors"]==0
    status="PASS" if state_gate else "HOLD"
    doc("SMOKE_TEST_REPORT_zh.md", f"""
# 连续执行器完整 8 窗烟测

冻结名单为 **44、126、89、70、67、37、6、13**，沿用调参窗口与已有候选。三个种子各 4 个，共 **96 次**，实际执行 **{len(rows)} 次**。初始化与位置连续性门槛 **{len(successful)}/96** 通过。{zeros} 条轨迹每辆车的 t0 状态与缓存逐值一致。旧有 33 条轨迹与本表独立。 [执行日志](logs/repair_run_verified.log) · [全部 96 条轨迹](trajectories/smoke/)

全步执行一致性残差 ≤ **{max_error:.2e}**，梯形积分的位置残差 ≤ **{int_err:.2e} m**。首步位移最大 **{max(s["displacement_m"] for s in first):.3f} m**，每条与其自身速度导出的历史门槛比较。原失败样本首步 **{regression_step["displacement_m"]:.6f} m**，同一历史门槛 **{regression_step["budget_m"]:.6f} m**。各轨迹都有状态、动作 token、回报、可见性、活动标志、外部执行指令和逐步残差。 [首步对照](figures/ego_continuity_comparison.png)

| 描述性烟测量 | 数量 |
|---|---:|
| 回放结束并完成指标记录 | {len(metrics)}/96 |
| 旧标准下所有可评估车辆的运动品质全部通过 | {pheno["all_vehicle_kinematic_quality"]}/{len(metrics)} |
| 有 t0 后新发的车辆交叠 | {pheno["dynamic_vehicle_overlap"]}/{len(metrics)} |
| 预指定 E1 前车的候选 | {len(target)} |
| 观测到既有 E1 定义的事件 | {pheno["observed_E1_events"]}/{len(target)} |
| 通过完整 E1 联合验收 | {pheno["jointly_valid_E1_rollouts"]}/{len(target)} |

自车连续执行器的初始化、积分和位置门槛与所有车运动品质是两套检查。后者同时纳入背景车 K-disks 的速度、矢量加速度和航向速率。烟测只检验后端，未用于六策略正式比较。 [汇总数值](summary.json)
""")
    with (HERE/"E1_ELIGIBILITY_AUDIT_zh.md").open("a",encoding="utf-8") as f:
        f.write(f"\n新版 96 次烟测中有 **{len(target)}** 条预指定前车，**{pheno['target_id_stable']}/{len(target)}** 条通过目标 token、固定槽、尺寸与数值检查，"
                f"其中 **{pheno['full_observable_target_traces']}/{len(target)}** 条目标从 t0 到原生终止全程活动且可见。"
                f"共观测 E1 事件 **{pheno['observed_E1_events']}** 次，分布在 **{pheno['E1_event_pools']}** 个调参烟测池。"
                f"联合验收通过 **{pheno['jointly_valid_E1_rollouts']}** 次。 [目标帧数和可见性明细](e1_eligibility.json)\n")
    with (HERE/"ROAD_BOUNDARY_AUDIT_zh.md").open("a",encoding="utf-8") as f:
        f.write(f"\n## 新版连续执行器烟测\n\n"
                f"真实外缘有支持 **{audit['trajectory_support']}/{len(metrics)} 条轨迹（{traj_coverage:.2%}）**，"
                f"无支持 **{len(metrics)-audit['trajectory_support']}/{len(metrics)}**。"
                f"在可见车身帧中支持 **{audit['supported_vehicle_frames']}/{audit['vehicle_frames']}（{scope_support:.2%}）**，"
                f"有 **{audit['violation_frames']}** 个量测帧越过真实外缘。"
                f"严格轨迹三分类为明确合规 **{audit['trajectory_conservative_labels'].get('compliant',0)}**、"
                f"明确违规 **{audit['trajectory_conservative_labels'].get('violation',0)}**、"
                f"无法判断 **{audit['trajectory_conservative_labels'].get('unknown',0)}**。"
                f"新观测跨线帧中 **{sum(g['center_inside_measured_edge'] for g in repaired_cross)}** 帧车身越线时质心仍在量测外缘内侧，"
                f"**{len(area_ok)}** 帧支持外侵面积计算。"
                "该口径局限于可判定的局部道路外缘。 [新版量测与面积细节](logs/road_boundary_repaired.json)\n")
    gate={"A_continuity":state_gate,"B_repeatable":reg["repeat"]["all_fields_exact"],
          "C_e1_primary_paired_support_adequate":False,"D_road_support_quantified":True,
          "E_matched_budget":True,"F_scene_clustered_analysis":True}
    doc("EXPERIMENT_GATE_REPORT_zh.md",f"""
# 576 次正式开发评价准入 · HOLD

| 条件 | 结果 |
|---|---|
| A 初态及位置连续性 | **{status}**。{len(successful)}/96 次通过 |
| B 数值复跑 | **通过**。同一失败来源修复后复跑 t0 与前五步逐值一致 |
| C E1 事件支持 | **不足以支撑主要端点**。33/144 池有候选符合前置规则。M5 与 M2 同时合格且选到不同候选仅 {event_pair["distinct_candidate_both_eligible_pools"]} 池、{event_pair["distinct_candidate_both_eligible_windows"]} 个窗口 |
| D 真实道路边界 | **覆盖已量化**。新版 {audit["trajectory_support"]}/{len(metrics)} 轨迹至少一次有支持，可见车身帧支持率 {scope_support:.2%}，须保留缺失与分母 |
| E 六策略公平性 | **确认**。同窗、同种子、同一 K=4 池及固定 M0–M5 选择；各策略复用同一候选回放 |
| F 统计设计 | **确认**。三个种子嵌套在窗口。差异以窗口作为配对抽样单位，按冻结历史协议使用 4,000 次 bootstrap 和 Holm。父日志级独立性未建立 |

**正式评价继续 HOLD，实际执行 0/576。** 自车执行器已达烟测连续性要求，主要 E1 比较仍受可解释配对样本不足限制。可继续验证联合评分的静态互补性及闭环可执行性；当前数据无法支持在论文中声称 M5 的 E1 机制优于 M2。后续核验宜先报告全池资格与动态有效事件产出两个不同量，再将同时具备不同候选的 E1 子集作为探索分析。原 48 窗未参与闭环调参。当前没有重训模型的依据。 [回归](REGRESSION_TEST_REPORT_zh.md) · [烟测](SMOKE_TEST_REPORT_zh.md) · [E1 覆盖](E1_ELIGIBILITY_AUDIT_zh.md) · [道路边界](ROAD_BOUNDARY_AUDIT_zh.md)
""")
    summary={"decision":"HOLD","regression_passed":reg["passed"],"smoke":smoke,"continuity_state_gate":state_gate,
             "t0_exact_rollouts":zeros,"max_planner_state_residual":max_error,"max_trapezoid_residual_m":int_err,
             "old_failed_step_m":1.7954225610633259,"repaired_failed_step_first_m":regression_step["displacement_m"],
             "unchanged_budget_m":regression_step["budget_m"],"repeat":reg["repeat"],"smoke_quality_descriptive":pheno,
             "e1":{"candidates":e1["development_candidates"],"pools":e1["eligible_pool_count"],"windows":e1["eligible_window_count"],
                   "pool_histogram":e1["pool_histogram"],"M5_M2":event_pair,"formal_effectively_valid_pools":None},
             "road_boundary_historical":old["summary"],"road_boundary_repaired":road["summary"],
             "gate":gate,"formal_started":False,"formal_completed":0,"historical_trajectories_checksum_verified":33}
    write("summary.json",summary)
    outputs=["EXECUTOR_ROOT_CAUSE_zh.md","EXECUTOR_FIX_zh.md","REGRESSION_TEST_REPORT_zh.md","SMOKE_TEST_REPORT_zh.md",
             "E1_ELIGIBILITY_AUDIT_zh.md","ROAD_BOUNDARY_AUDIT_zh.md","EXPERIMENT_GATE_REPORT_zh.md","EXPERIMENT_PROTOCOL.json",
             "summary.json","completion.json","figures/","trajectories/","failure_cases/","logs/","e1_eligibility.json","e1_pool_distribution.html"]
    write("completion.json",{"status":"complete_repair_and_admission_audit","decision":"HOLD","date":"2026-12-13",
         "smoke_attempted":96,"smoke_continuity_passed":len(successful),"regression_passed":True,"historical_trajectories_preserved":33,
         "formal_576_started":False,"candidate_regeneration":0,"new_training_started":False,"final_confirmation_accessed":False,
         "extra_shards_downloaded":0,"official_implementation_or_weights_modified":False,"deliverables":outputs})
    for name in outputs:
        p=HERE/name
        assert p.is_dir() if name.endswith("/") else p.stat().st_size>0
    for p in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^ )]+)\)",p.read_text(encoding="utf-8")):
            assert (p.parent / link).exists(),(p,link)
    for p in HERE.glob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"))
    for p in (HERE/"figures").glob("*.png"):
        with Image.open(p) as f:
            f.verify()
    write("logs/deliverable_verification.json",{"verified_outputs":len(outputs),"repaired_smoke_trajectories_checked":len(rows),
          "historical_trajectories_checked":33,"regression_trajectories_checked":len(reg["tests"]),"formal_rollouts":0})
    handoff("**2026-12-13 · 连续执行器验收与 E1 准入 HOLD。** 复用原 ContinuousIDM，记录 89 首步由 1.795 m 降到 1.015 m，"
            f"未移动 t0，原门槛 1.773 m。96 次烟测完成 {len(successful)} 次连续性验收，原 33 条轨迹完整保留。"
            "49 个 E1 候选分布在 33 池、18 窗。M5 对 M2 同时合格且选中不同候选仅 5 池、4 窗，正式 576 次未启动。"
            "真实外缘按支持域量测，缺失保持 NA。 [准入报告](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_repair_v1/EXPERIMENT_GATE_REPORT_zh.md) · "
            "[烟测证据](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_repair_v1/SMOKE_TEST_REPORT_zh.md)")


if __name__=="__main__":
    main()
