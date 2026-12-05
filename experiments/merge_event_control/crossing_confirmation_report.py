"""Assemble the AV2 report only after the complete paired evidence is present."""

import argparse
import json
from pathlib import Path


BASELINES = ("original", "risk_distance", "crossing_eta")
NAMES = {
    "original": "原版 CtRL-Sim",
    "risk_distance": "平面距离",
    "crossing_eta": "到达时间差",
    "crossing_eta_guard": "到达时间差＋进路筛选",
    "risk_distance_corridor_lookahead": "平面距离＋进路筛选",
}


def report(round_dir):
    def load(name):
        return json.loads((round_dir / name).read_text(encoding="utf-8-sig"))

    plan = load("plan.json")
    arms = plan["arms"]
    policy = "GPUDrive" if plan.get("ego_policy") == "rl" else "IDM"
    events = load("crossing_comparisons.json")["0.5"]
    paired = load("crossing_paired_evidence.json")
    route = load("crossing_corridor_audit.json")
    coverage = load("motion_window_coverage.json")["windows"]["24"]
    motion = load("common_prefix_motion_factors_80steps.json")
    budget = load("crossing_budget_audit.json")
    candidate = arms[-1]
    entries = events["counts"]
    n = events["pairs"]
    raw = load("collision_summary.json")[0]
    if (not all(key in arms for key in BASELINES) or candidate != events["candidate"]
            or candidate != paired["candidate"] or candidate != route["candidate"]
            or paired["recordings"] != n or budget["summary"]["pairs"] != n
            or raw["pairs_per_arm"] != n or coverage["recording_seed_pairs"] != n):
        raise ValueError("Reports do not agree on the single-seed frozen comparison grid")
    lines = [
        f"# AV2 横向交叉闭环对照 · {policy}",
        "",
        f"全部 {n} 个录像初态已完成 {n * len(arms)} 条闭环回放。"
        "合格接触发生于仿真启动至少 0.5 秒后，且两车都位于各自交点前后 8 米内，"
        "并满足接触前的可见性、进路及第三方接触条件。",
        "",
        "| 方法 | 原始指定车对接触 | 合格碰撞 | 第三方碰撞 | 目标车全程偏离 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in arms:
        counts = entries[arm]
        columns = (raw["counts"][arm]["target_collision"], counts["qualified_crossing_collision"],
                   counts["unrelated_collision"], counts["target_left_corridor"])
        lines.append("| " + NAMES.get(arm, arm) + " | " + " | ".join(f"{k}/{n}" for k in columns) + " |")

    lines += ["", "## 配对碰撞比较", "", "| 基线 | 新增 | 丢失 | 配对差，百分点 | 保守 95% 区间 | 双侧 p |",
              "|---|---:|---:|---:|---:|---:|"]
    compares = paired["comparisons"]
    for ref in arms[:-1]:
        pair = compares[ref]
        if pair["qualified"] != [entries[ref]["qualified_crossing_collision"],
                                  entries[candidate]["qualified_crossing_collision"]]:
            raise ValueError(f"Primary event counts disagree for {ref}")
        delta = 100 * (pair["added"] - pair["lost"]) / n
        low, high = pair["single_pair_per_recording_ci95_pp"]["qualified"]
        p = pair["recording_sign_flip_p_two_sided"]
        lines.append(f"| {NAMES.get(ref, ref)} | {pair['added']} | {pair['lost']} | {delta:+.2f} | "
                     f"[{low:+.2f}, {high:+.2f}] | {p:.4g} |")
    passes = all(compares[ref]["added"] > compares[ref]["lost"]
                 and compares[ref]["recording_sign_flip_p_two_sided"] < 0.05 for ref in BASELINES)
    lines += ["", ("达到预登记的三组碰撞优效门槛。" if passes else "三组碰撞优效门槛尚未达到。"),
              "", "## 进路与实测运动", "",
              "| 基线 | 共同接触前窗口偏离，基线与筛选 | 配对差，百分点 | 95% 区间 |",
              "|---|---:|---:|---:|"]
    for ref in arms[:-1]:
        row = route["matched_prefix"][ref]
        low, high = row["ci95_pp"]
        lines.append(f"| {NAMES.get(ref, ref)} | {row['reference_departures']}/{n} 与 {row['treatment_departures']}/{n} | "
                     f"{row['effect_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    lines += ["", f"全部方法共同的 2.4 秒实测窗口覆盖 {coverage['all_arm_coverage']}/{n} 个初态。"
              f"至少一组检出合格碰撞的 {coverage['qualified_in_any_arm']} 个初态中，"
              f"共同窗口覆盖 {coverage['all_arm_coverage_with_qualified_in_any_arm']} 个。"
              f"最长 8 秒的共同可见窗口纳入 {motion['pairs']} 个初态，"
              f"实际中位时长 {motion['median_common_duration_s']:.2f} 秒。"
              "总体真实性非劣仍需要独立实质界值及相应验证。",
              "", "[冻结方案](plan.json) · [原始碰撞与第三方事件](collision_rows.json) · "
              "[分城市配对](crossing_paired_evidence.json) · [窗口覆盖](motion_window_coverage.json) · "
              "[实测运动误差](common_prefix_motion_factors_80steps.json) · [候选预算](crossing_budget_audit.json)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    output = args.round / "PAIRED_RESULTS.md"
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text(report(args.round), encoding="utf-8")
    temporary.replace(output)
    print(output, flush=True)
