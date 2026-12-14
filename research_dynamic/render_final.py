"""Render final analysis and handoff after rollout processing."""



from prepare_cohort import HERE, ROOT, read

OUT=HERE/"experiment_results/controller_complementarity"


def fmt(value,digits=3):
    return "缺测" if value is None else f"{value:.{digits}f}"


def main():
    summary=read(HERE/"summary.json")
    evidence=read(HERE/"audit/pilot_lineage_v2.json")
    guard=read(HERE/"failure_cases/kinematic_guard_decomposition.json")
    lines=["# 动态控制策略互补性实验","",
           f'**决策 {summary["decision"]}。** 完成 {summary["completed_trial_count"]}/{summary["expected_trial_count"]} 次闭环回放。阶段 5–8 中的重复预算曲线、配对见证、预算路由及相应效率对照尚未执行。',
           "", "## 可执行性与来源","",
           "本机 CUDA 运行项目 Simulator，原 IDM 自车和 CtRL-Sim 共享固定权重。冒烟逐对检查初态一致，三类 B 均实际重选指定目标车的动作。运行保存原始运动学全状态、可见掩码、动作 token、回报 token、终止原因、运行时间和 SHA-256，按场景、种子和方法恢复。",
           "",
           f'历史数据用于开发探索。冻结队列为 {evidence["sources_selected"]["E1"]} 个跟驰、{evidence["sources_selected"]["E2"]} 个汇入式切入和 {evidence["sources_selected"]["E3"]} 个交叉口来源。筛选时初始 WOMD 汇入快照不满足严格切入条件，补充已用 INTERACTION taper 档案，事件门槛未变化。选定源按可追踪的原始录制标识和初态 SHA 去重。原始 WOMD protobuf 和完整车辆 ID 缺失，不能宣称已证明历史全局独立，也不能推断跨域泛化。最终确认源访问计数为 0。',
           "", "## 配对结果", "",
           "| 事件 | 独立来源组 | 组内种子配对 | 原始目标事件 A/B | 原始仅 A/仅 B | 联合代理 双成功/仅 A/仅 B/均失败 | B−A 及 95% 区间 | Holm p |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for event,d in summary["event_results"].items():
        j,r=d["joint"],d["event"]
        if not j:
            continue
        c, raw=j["counts"],r["counts"]
        l,u=j["ci95"]["B_minus_A"]
        p=j["source_average"]["B_minus_A"]
        lines.append(f'| {event} | {j["source_count"]} | {j["pair_count"]} | {raw["both"]+raw["A_only"]}/{raw["both"]+raw["B_only"]} | {raw["A_only"]}/{raw["B_only"]} | {c["both"]}/{c["A_only"]}/{c["B_only"]}/{c["neither"]} | {100*p:+.1f} [{100*l:+.1f}, {100*u:+.1f}] pp | {j["p_adjusted_holm"]:.3f} |')
    lines+=["","置信区间使用 4,000 次按来源组重采样，同一来源的不同种子先聚合。Holm 校正覆盖总体和三类事件的配对差。零事件端点得到的退化区间描述当前回放，不提供总体等效性或总体零成功的上界。",
            "", "## 代价与验收失败","",
            "| 策略 | 回放数 | 平均实际耗时 s | 同步 CUDA 时间窗 s | 非目标碰撞回放 | 道路代理失败 | 运动连续性代理失败 | 首次有效成功耗时 s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,row in summary["rollup"].items():
        lines.append(f'| {arm} | {row["n"]} | {fmt(row["wall_s"])} | {fmt(row["cuda_stream_elapsed_s"])} | {row["n_non_target_collision_runs"]} | {row["n_road_proxy_failures"]} | {row["n_kinematic_proxy_failures"]} | {fmt(row["joint_success_first_attempt_time_s_conditional"])} |')
    raw_j=summary["event_results"]["ALL"]["joint"]
    if raw_j:
        lines+=["",f'在已冻结的联合代理口径下，仅 A 成功的来源组 {raw_j["distinct_A_only_sources"]} 个，仅 B 成功的来源组 {raw_j["distinct_B_only_sources"]} 个。首个互补性门槛评估使用来源组作为独立单位。联合端点与原始目标标签的差异单独保留在上表。']
    lines+=["","实际耗时包含同步后的重置、控制和独立验收，排除模型一次性加载。CUDA 时间窗包含 CPU 等待与空闲间隔，无法用来声称 GPU 忙时或同预算胜负。现有快照无完整路界，真实越界缺测。联合验收使用中心线走廊和运动连续性代理。E3 观测通过次序与 PET，真实交通让行优先权未标注。无配对真实未来时，ADE/FDE 是 A/B 间第三方轨迹差，不能当作相对真值的误差。"]
    bg=summary["background_paired_motion"]
    lines+=["",f'共同可见的第三方轨迹覆盖 {summary["n_background_motion_pairs"]} 个配对。A/B 背景 ADE/FDE 分别为 {fmt(bg["background_ade_m"])} m、{fmt(bg["background_fde_m"])} m，速度、加速度、航向角速度 W1 组均值为 {fmt(bg["speed_w1_mps"])} m/s、{fmt(bg["accel_w1_mps2"])} m/s²、{fmt(bg["yaw_w1_rad_s"])} rad/s。对真实分布偏移未建立证据。']
    if guard["counts"]:
        lines+=["","运动约束的失败由保存轨迹事后分解，验收阈值完全复用预登记。下表按回放计数，同一回放可同时出现在多行。","",
                "| 策略 | 约束 | 车辆角色 | 回放数 |","|---|---|---|---:|"]
        for row in guard["counts"]:
            lines.append(f'| {row["arm"]} | {row["guard"]} | {row["actor_role"]} | {row["trials"]} |')
    lines+=["","## 研究结论","",
            "当前结果只约束测试的原生采样、已有事件条件几何重选和可用历史开发源。要重开动态方法主张，前置条件是有独立原始未来和道路边界的来源、在同一后端与统一 Ego 下能通过真实性检查的控制器，以及可重复观察到的双向补救。当前未获得配对见证的独立预测价值、同预算胜出或顶会级增量证据。"]
    (HERE/"EXPERIMENT_REPORT_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    output=[f'**2026-12-11 · 动态控制策略互补性 pilot {summary["decision"]}。**',
            f'三场景冒烟通过。固定原生 Simulator、IDM 和 CtRL-Sim，A 为原生回报条件动作采样，B 为既有几何引导的指定车重选。已在 15 个历史开发源两种子运行 {summary["completed_trial_count"]} 次回放。']
    if raw_j:
        c=raw_j["counts"]
        output.append(f'联合代理双成功 {c["both"]}、仅 A {c["A_only"]}、仅 B {c["B_only"]}、双失败 {c["neither"]}，统计按来源分组。')
    output.append("未启动尝试预算、正式见证记录器或路由消融。道路真边界、独立记录未来和法定让行条件未核实。最终确认源未访问，历史基线未重跑。[动态实验报告](research_dynamic/EXPERIMENT_REPORT_zh.md) · [协议](research_dynamic/EXPERIMENT_PROTOCOL.json) · [结果](research_dynamic/summary.json) · [来源](research_dynamic/audit/DATA_PROVENANCE_zh.md)。")
    handoff=ROOT/"HANDOFF_RESEARCH_zh.md"
    contents=handoff.read_bytes()
    if "动态控制策略互补性 pilot".encode() not in contents:
        first,rest=contents.split(b"\n",1)
        handoff.write_bytes(first+b"\n\n"+" ".join(output).encode()+b"\n"+rest)
    print("Saved final report and handoff",flush=True)

if __name__=="__main__":
    main()
