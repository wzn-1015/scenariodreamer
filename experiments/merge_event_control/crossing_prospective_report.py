"""Assemble completed prospective crossing outcomes and their realism diagnostics."""

import argparse
import json
from pathlib import Path


ARM_NAMES = {
    "original": "原版 CtRL-Sim",
    "risk_distance": "平面风险引导",
    "risk_distance_corridor_lookahead": "同预算平面路线筛选",
    "crossing_swept_short_opportunity_guard": "1.6 秒接触机会",
    "crossing_swept_qualified_window_opportunity_guard": "1.6 秒窄窗口",
    "crossing_swept_turn_recovery_opportunity_guard": "1.6 秒窄窗口加转向恢复",
    "risk_distance_corridor_heading_proposals": "航向候选加平面筛选",
    "crossing_swept_qualified_window_heading_proposals": "航向候选加窄窗口",
    "crossing_swept_short_startup_turn_guard": "启动航向限制",
    "crossing_swept_qualified_window_startup_turn_guard": "窄窗口加启动航向限制",
    "crossing_swept_short_startup_turn_rank": "启动航向软排序",
}
STRONG = "risk_distance_corridor_lookahead"
MOTION_METRICS = {"speed_m_s": "速度 (m/s)", "abs_yaw_rate_rad_s": "角速度 (rad/s)",
                  "abs_angular_acceleration_rad_s2": "角加速度 (rad/s²)"}


def bounds(values):
    return "—" if values is None else f"[{values[0]:+.2f}, {values[1]:+.2f}]"


def detailed_fidelity(load, candidate, n):
    def fmt(value):
        return "无有限估计" if value is None else f"{value:+.3f}"

    lines = ["", "### 首秒运动误差及缺失值敏感性", "",
             "| 基线 | 角色 | 指标 | 全部录像可比 | 全部录像误差中位差 | "
             "全部录像上界 | 合格事件录像可比 | 事件误差中位差 | 事件录像上界 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for reference in ("original", STRONG):
        for role in ("target", "ego"):
            suffix = "_ego" if role == "ego" else ""
            name = f"motion_censoring_{reference}_vs_{candidate}_position{suffix}_angular_bounds.json"
            audit = load(name)
            groups = audit["groups"]
            if (audit["reference"] != reference or audit["candidate"] != candidate
                    or audit["role"] != role or audit["speed_source"] != "position differences"
                    or groups["all_pairs"]["pairs"] != n):
                raise ValueError(f"Fixed-window bounds do not match the frozen grid: {name}")
            for metric, label in MOTION_METRICS.items():
                full = groups["all_pairs"]["endpoints"]["10"]["metrics"][metric]
                event_group = groups.get("event_pairs")
                event = event_group["endpoints"]["10"]["metrics"][metric] if event_group else None
                event_n = f"{event['matched_pairs']}/{event_group['pairs']}" if event else "0/0"
                event_delta = fmt(event["matched_median_delta"]) if event else "—"
                upper = fmt(event["censoring_worst_case_cluster_bootstrap_95pct_upper"]) if event else "—"
                overall_upper = fmt(full["censoring_worst_case_cluster_bootstrap_95pct_upper"])
                lines.append(f"| {ARM_NAMES[reference]} | {'自车' if role == 'ego' else '目标车'} | {label} | "
                             f"{full['matched_pairs']}/{n} | {fmt(full['matched_median_delta'])} | "
                             f"{overall_upper} | {event_n} | {event_delta} | {upper} |")
    lines += ["", "角速度和角加速度以接触前相同固定窗计算。两列上界均为按同城路口分组重采样的单侧 "
              "95% 上界，并按误差最不利方向排列缺失窗。", "",
              "| 可行驶区域 | 基线 | 共同窗录像 | 实测 | 基线方法 | 候选方法 |",
              "|---|---|---:|---:|---:|---:|"]
    for role in ("target", "ego"):
        suffix = "_ego" if role == "ego" else ""
        audit = load(f"road_footprint_coverage{suffix}_80steps.json")
        if audit["candidate"] != candidate or audit["role"] != role or audit["map_source"] != "AV2 drivable areas":
            raise ValueError("The road audit must use the same arm, role, and original AV2 map")
        for reference in ("original", STRONG):
            row = audit["summary"][reference]
            count = row["pairs"]
            if not 0 <= count <= n:
                raise ValueError("The road audit contains unexpected repeated pairs")
            values = row["ever_uncovered_counts_real_reference_candidate"] if count else ["—"] * 3
            lines.append(f"| {'自车' if role == 'ego' else '目标车'} | {ARM_NAMES[reference]} | {count}/{n} | "
                         + " | ".join(map(str, values)) + " |")
    lines += ["", "地图计数对应共同窗内至少一帧车身超过 5% 面积离开原始 AV2 可行驶区域。"]
    lines += ["", "### 相同车道位置的复核", "",
              "| 基线 | 角色 | 合格事件录像可比 | 航向误差中位差 (°) | 曲率误差中位差 (°/m) | "
              "最不利缺失排序的航向上界 (°) |",
              "|---|---|---:|---:|---:|---:|"]
    for reference in ("original", STRONG):
        for role in ("target", "ego"):
            suffix = "_ego" if role == "ego" else ""
            audit = load(f"progress_motion_vs_{reference}{suffix}.json")
            if (audit["reference"] != reference or audit["candidate"] != candidate or audit["role"] != role
                    or audit["summary"]["all"]["pairs"] != n):
                raise ValueError("The position-aligned motion audit describes a different run")
            event = audit["summary"]["qualified_in_either_arm"]
            errors = event.get("median_error_delta", {})
            uncertainty = event.get("spatially_grouped_motion_bounds", {}).get("heading_mae_deg", {})
            upper = uncertainty.get("censoring_worst_case_cluster_bootstrap_95pct_upper")
            lines.append(f"| {ARM_NAMES[reference]} | {'自车' if role == 'ego' else '目标车'} | "
                         f"{event['matched']}/{event['pairs']} | {fmt(errors.get('heading_mae_deg'))} | "
                         f"{fmt(errors.get('signed_curvature_mae_deg_m'))} | {fmt(upper)} |")
    lines += ["", "按车道每 1 米匹配实测与两组闭环轨迹，只使用双方均未接触且仍在指定进路内的位置。"
              "可比数量和空间上界同时保留，以显示提前接触或偏离造成的缺失。"]
    return lines


def render(round_dir, *, detailed=False, partition_reports=()):
    def load(name):
        return json.loads((round_dir / name).read_text(encoding="utf-8-sig"))

    plan = load("plan.json")
    arms = plan["arms"]
    candidate = arms[-1]
    results = load("crossing_comparisons.json")["0.5"]
    paired = load("crossing_paired_evidence.json")
    spatial = load("crossing_spatial_dependence.json")
    subset = load("crossing_paired_spatial_subset.json")
    corridor = load("crossing_corridor_audit.json")
    sampled = load("contact_sampling_qualified.json")["summary"]
    budget = load("crossing_budget_audit.json")
    totals, = load("collision_summary.json")
    n = results["pairs"]
    if (plan.get("ego_policy") not in {"idm", "rl"} or len(plan["seeds"]) != 1
            or "original" not in arms or STRONG not in arms
            or any(report["candidate"] != candidate for report in (results, paired, spatial, subset, corridor))
            or n != paired["recordings"] or n != spatial["recordings"] or n != totals["pairs_per_arm"]
            or budget["reference"] != STRONG or budget["candidate"] != candidate
            or budget["summary"]["pairs"] != n or budget["summary"]["candidate_caps"] != [32]
            or not 0 < subset["recordings"] <= n
            or spatial["roster_sha256"] != subset["spatial_roster_sha256"]):
        raise ValueError("The report inputs do not describe one complete frozen experiment")

    counts = results["counts"]
    policy = "IDM" if plan["ego_policy"] == "idm" else "GPUDrive"
    lines = [
        "# AV2 独立横向交叉闭环对照" if detailed else "# AV2 首批独立横向交叉闭环对照",
        "",
        f"{n} 条事先冻结的录像，{policy} 自车，种子 {plan['seeds'][0]}。完成 {n * len(arms)} 次闭环。"
        "逐录像核对了候选与强基线均为 32 个动作的候选上限。合格碰撞要求指定车对在启动至少 0.5 秒、"
        "位于各自交叉路径交点前后 8 米内接触，并满足接触前的进路和第三方条件。",
        "",
        "| 方法 | 合格目标碰撞 | 原帧目标车对接触 | 第三方碰撞 | 目标车全程进路偏离 | 10 ms 插值后合格 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        row = counts[arm]
        qualified = row["qualified_crossing_collision"]
        if sampled[arm]["frame_qualified"] != qualified:
            raise ValueError(f"Sampling and primary event counts disagree for {arm}")
        fields = [qualified, totals["counts"][arm]["target_collision"], row["unrelated_collision"],
                  row["target_left_corridor"], sampled[arm]["interpolated_qualified"]]
        lines.append(f"| {ARM_NAMES.get(arm, arm)} | " + " | ".join(f"{value}/{n}" for value in fields) + " |")

    lines += ["", "## 合格碰撞的配对差异", "",
              "| 基线 | 新增 | 丢失 | 净差，百分点 | 保守 95% 区间 | 双侧 p | 空间分组重采样 95% 区间 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for reference in arms[:-1]:
        outcome = paired["comparisons"][reference]
        effect = spatial["comparisons"][reference]["qualified_contact"]
        added, lost = outcome["added"], outcome["lost"]
        if (100 * (added - lost) / n != effect["recording_weighted_delta_pp"]
                or outcome["qualified"] != [counts[x]["qualified_crossing_collision"] for x in (reference, candidate)]):
            raise ValueError(f"Paired primary event counts disagree for {reference}")
        lines.append(f"| {ARM_NAMES.get(reference, reference)} | {added} | {lost} | {100 * (added-lost)/n:+.2f} | "
                     f"{bounds(outcome['single_pair_per_recording_ci95_pp']['qualified'])} | "
                     f"{outcome['recording_sign_flip_p_two_sided']:.4g} | "
                     f"{bounds(effect['spatial_bootstrap95_pp'])} |")
    strong_subset = subset["comparisons"][STRONG]
    route = corridor["matched_prefix"][STRONG]
    third = paired["comparisons"][STRONG]["single_pair_per_recording_ci95_pp"]["third_party"]
    lines += ["", f"完整队列按同城 100 米连通关系分为 {spatial['clusters']} 组。预先冻结的 "
              f"{subset['recordings']} 条地理子集代表中，同预算基线与候选的合格碰撞分别为 "
              f"{strong_subset['qualified'][0]} 次和 {strong_subset['qualified'][1]} 次。",
              "", "## 真实性核验", "",
              f"同预算对照的第三方碰撞差的保守 95% 区间为 {bounds(third)} 个百分点。"
              f"两组共同可见且未接触的时间窗内，目标车进路偏离分别为 "
              f"{route['reference_departures']}/{n} 与 {route['treatment_departures']}/{n}。",
              "",
              "| 基线 | 角色 | 1 秒可比事件录像 | 2.4 秒可比事件录像 | 1 秒速度误差中位差 (m/s) | 1 秒角速度误差中位差 (rad/s) |",
              "|---|---|---:|---:|---:|---:|"]
    for reference in ("original", STRONG):
        for role in ("target", "ego"):
            suffix = "_ego" if role == "ego" else ""
            if detailed:
                suffix += "_angular"
            motion = load(f"motion_censoring_{reference}_vs_{candidate}_position{suffix}.json")
            if motion["role"] != role or motion["candidate"] != candidate or len(motion["rows"]) != n:
                raise ValueError("The fixed-window audit describes a different cohort or arm")
            early = motion["endpoints"]["10"]["event_pairs"]
            late = motion["endpoints"]["24"]["event_pairs"]
            values = [early.get(k, {}).get("matched_median_error_change") for k in
                      ("speed_m_s", "abs_yaw_rate_rad_s")]
            speed, yaw = ("—" if value is None else f"{value:+.3f}" for value in values)
            lines.append(f"| {ARM_NAMES[reference]} | {'自车' if role == 'ego' else '目标车'} | "
                         f"{early['matched']}/{early['pairs']} | {late['matched']}/{late['pairs']} | {speed} | {yaw} |")
    if detailed:
        lines += detailed_fidelity(load, candidate, n)
        sensitivity = load("contact_threshold_sensitivity.json")
        if sensitivity["candidate"] != candidate or sensitivity["recordings"] != n:
            raise ValueError("Contact qualification sensitivity describes a different frozen grid")
        lines += ["", "### 接触位置的敏感性", "",
                  "| 交点前后范围 | 同预算强基线 | 候选方法 | 配对差，百分点 | 双侧 p |",
                  "|---|---:|---:|---:|---:|"]
        for row in sensitivity["thresholds"]:
            if row["minimum_time_s"] != .5:
                continue
            if row["frozen_primary"] and any(row["counts"][arm] != counts[arm]["qualified_crossing_collision"]
                                             for arm in arms):
                raise ValueError("The sensitivity analysis did not reproduce the primary event counts")
            comparison = row["comparisons"][STRONG]
            lines.append(f"| {row['radius_m']:g} 米 | {row['counts'][STRONG]}/{n} | "
                         f"{row['counts'][candidate]}/{n} | {comparison['delta_pp']:+.2f} | "
                         f"{comparison['paired_two_sided_p']:.4g} |")
        lines += ["", "主指标仍使用前后各 8 米和最早 0.5 秒的条件。其他范围和时间用于描述敏感性。"
                  "[完整阈值核验](contact_threshold_sensitivity.json)"]
    if partition_reports:
        partitions = [load(name) for name in partition_reports]
        used = set()
        for part in partitions:
            datasets = set(part["datasets"])
            if part["candidate"] != candidate or not datasets or datasets & used:
                raise ValueError("Partition reports must describe distinct frozen datasets")
            used.update(datasets)
        if sum(part["recordings"] for part in partitions) != n:
            raise ValueError("Partition reports do not cover the full recording grid")
        lines += ["", "### 数据分区", "",
                  "| 分区清单 | 基线 | 合格碰撞，基线与候选 | 新增 | 丢失 |",
                  "|---|---|---:|---:|---:|"]
        for reference in ("original", STRONG):
            grouped = [part["comparisons"][reference] for part in partitions]
            for key in ("pairs", "added", "lost"):
                if sum(row[key] for row in grouped) != paired["comparisons"][reference][key]:
                    raise ValueError("Dataset partition counts disagree with the complete comparison")
            if [sum(row["qualified"][i] for row in grouped) for i in (0, 1)] != paired["comparisons"][reference]["qualified"]:
                raise ValueError("Qualified counts do not sum across source datasets")
            for name, row in zip(partition_reports, grouped, strict=True):
                before, after = row["qualified"]
                pairs = row["pairs"]
                lines.append(f"| [{Path(name).stem}]({name}) | {ARM_NAMES[reference]} | "
                             f"{before}/{pairs} 与 {after}/{pairs} | {row['added']} | {row['lost']} |")
    lines += ["", "固定窗比较覆盖任一对照方法检出合格碰撞的场景。不同基线的事件并集可能不同。"
              "碰撞和可见性决定可比较窗口的长度。空间重采样、10 ms 插值和固定窗口是敏感性核验；"
              "总体真实性非劣还需要和预先认可的实际容许差异作比较。",
              "",
              "[冻结计划](plan.json) · [配对结果](crossing_paired_evidence.json) · "
              "[空间分组](crossing_spatial_dependence.json) · [地理子集](crossing_paired_spatial_subset.json) · "
              "[原帧与插值](contact_sampling_qualified.json) · [共同进路窗口](crossing_corridor_audit.json) · "
              "[动作预算](crossing_budget_audit.json)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--detailed", action="store_true")
    parser.add_argument("--partition-reports", nargs="+", default=())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.round / "RESULTS.md"
    result = render(args.round, detailed=args.detailed, partition_reports=args.partition_reports)
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text(result, encoding="utf-8")
    temporary.replace(output)
    print(output)
