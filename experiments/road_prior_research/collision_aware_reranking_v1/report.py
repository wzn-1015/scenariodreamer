"""Publish only recorded results and distinguish cohort completeness."""

from html import escape
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trace import OUT, load, save

LABEL = {"C0": "Native first", "C1": "Random", "D": "Max gap", "C2": "Min area",
         "C3": "Collision gate", "B": "Boundary only", "C4": "Joint", "pool": "All candidates"}


def figures(s):
    path = OUT / "figures"
    path.mkdir(exist_ok=True)
    names = list(s["methods"])
    w = [r for r in s["results_by_window"] if r["partition"] == "development_evaluation"]
    fig, a = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, key, title in zip(a, ("collision", "total_area"), ("Scene overlap rate", "Mean summed overlap (m²)")):
        vals = [s["methods"][k]["window_means"][key] for k in names]
        ax.bar(range(len(vals)), vals, color=["#146f82" if k in ("C3", "C4") else "#8797a7" for k in names])
        ax.set(xticks=range(len(vals)), xticklabels=[LABEL[k] for k in names], ylabel=title)
        ax.tick_params(axis="x", rotation=34)
        ax.grid(axis="y", alpha=.22)
    fig.suptitle(f"Shared pool comparison · {len(w)} evaluation windows", fontsize=15, weight="bold")
    fig.savefig(path / "reranking_collision.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for k in ("pool", "C0", "C1", "C3", "B", "C4"):
        v = sorted(float(m["total_area"]) for z in w for m in z[k])
        ax.step(v, np.arange(1, len(v) + 1) / len(v), label=LABEL[k], where="post")
    ax.set(xlabel="Summed OBB intersection area per candidate (m²)", ylabel="Empirical cumulative fraction",
           title="All generated candidates and final selections")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(path / "area_distributions.png", dpi=180)
    plt.close(fig)


def table(s, paired):
    def fmt(x):
        return "NA" if x is None else f"{x:.4f}"
    rows = []
    for key, q in s["methods"].items():
        m = q["window_means"]
        vals = [LABEL[key], *[fmt(m[k]) for k in ("collision", "pair_rate", "total_area", "max_area", "gap", "crossing",
                                                "left", "right", "boundary_support")],
                fmt(q["occupancy_variation_across_seeds_or_pool"]), fmt(q["static_danger_retention"])]
        rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in vals) + "</tr>")
    hist_rows = []
    for key, q in s["methods"].items():
        vals = [LABEL[key], *[fmt(r["jsd_bits"]) for r in q["pooled_hist_jsd_vs_matched_observed"].values()]]
        hist_rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in vals) + "</tr>")
    paired_rows = []
    for comparison, per in paired.items():
        for metric, q in per.items():
            ci = q["ci95"]
            vals = [comparison, metric, str(q["n"]), fmt(q["delta"]), "NA" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"]
            paired_rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in vals) + "</tr>")
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>共享候选池重排</title>
<style>body{font:15px system-ui,sans-serif;color:#203344;margin:36px}table{border-collapse:collapse;border-block:2px solid;margin-bottom:36px}thead{border-bottom:1px solid}td,th{padding:7px 13px;text-align:right}th:first-child,td:first-child{text-align:left}caption{text-align:left;font-weight:600;font-size:19px;padding-bottom:11px}p{max-width:840px}</style>
<h1>同图候选重排开发结果</h1>"""
    html += f"<p>开发评价窗口 {s['heldout_development_windows']} 个，总候选 {s['candidate_count']} 个，边界评分适用 {s['boundary_comparable_pools']}/{s['eval_pools']} 池。</p>"
    for cap, headings, data in [
        ("场景宏平均和分布保持", ("选择", "场景交叠率", "车对比例", "总面积", "最大面积", "最小车距", "跨线", "左净距", "右净距", "边界支持", "空间多样性", "危险代理保留"), rows),
        ("选择结果与真车的 JSD（bits）", ("选择", "车辆数", "速度", "航向", "最近邻", "横偏", "中心线距"), hist_rows),
        ("窗口级配对区间", ("对照", "指标", "配对窗口", "差", "95% CI"), paired_rows),
    ]:
        html += "<table><caption>" + cap + "</caption><thead><tr>" + "".join(f"<th>{x}</th>" for x in headings)
        html += "</tr></thead><tbody>" + "\n".join(data) + "</tbody></table>"
    return html + "</html>"


def results_text(s, p):
    m = s["methods"]
    w = {k: m[k]["window_means"] for k in m}
    choice = s["independent_boundary_choice_diagnostics"]
    lines = [
        "", "## 64 窗开发结果", "",
        f"完整生成 **{s['candidate_count']}** 个候选，包含 16 个调参窗口和 {s['heldout_development_windows']} 个开发评价窗口。"
        f"联合权重为 **{s['weight']:g}**，边界评分适用 {s['boundary_comparable_pools']}/{s['eval_pools']} 个评价池。"
        "开发窗来自一个分片，父日志级独立性仍未知。 [完整结果](summary.json) · [配对区间](paired_bootstrap.json)", "",
        "| 选择器 | 场景交叠率 | 交叠总面积均值（m²／次） | 有支持车身跨线率 | 平均空间多样性 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, title in LABEL.items():
        v = w[k]
        lines.append(f"| {title} | {v['collision']:.2%} | {v['total_area']:.4f} | {v['crossing']:.2%} | {m[k]['occupancy_variation_across_seeds_or_pool']:.4f} |")
    lines.extend(["", "配对差为各方法在同一窗口内平均可比较种子后的差，区间用窗口整组重抽。"
                   "上表比例指标各自保留分母，边界缺失保留 NA。 [三线表](three_line_table.html) · [全部候选与选中分布](figures/area_distributions.png)", ""])
    for pair, key, label in [("C3-C0", "collision", "碰撞优先 vs 原生首候选的场景交叠率"),
                            ("C3-C1", "collision", "碰撞优先 vs 随机候选的场景交叠率"),
                            ("C3-D", "collision", "碰撞优先 vs 最大净距的场景交叠率"),
                            ("C3-D", "total_area", "碰撞优先 vs 最大净距的总交叠面积"),
                            ("C4-C3", "crossing", "联合 vs 碰撞单项的有支持车身跨线率"),
                            ("C4-B", "collision", "联合 vs 边界单项的场景交叠率")]:
        r = p[pair][key]
        factor, unit = (100, "个百分点") if key != "total_area" else (1, "m²")
        if r["ci95"] is not None:
            lo, hi = [v * factor for v in r["ci95"]]
            lines.append(f"- {label}，差 {factor*r['delta']:+.3f} {unit}，配对 95% 区间 [{lo:+.3f}, {hi:+.3f}]，"
                         f"纳入 {r['n']} 窗、{r['paired_seeds']} 对种子。")
    lines.extend(["", f"边界独立选样证据来自 {choice.get('multiple_collision_free_candidates_with_distinct_boundary_scores',0)} 个既有多个无碰撞候选、"
                   f"又存在不同边界分数的评价池。联合评分在 {choice.get('joint_switch_without_changing_collision_indicator',0)} 个池更换了碰撞优先的候选且保持碰撞判定。"
                   "是否有稳定增量按 C4–C3 跨线区间和分布保持门槛判定。", "",
                  f"静态危险互动代理在候选池中的覆盖率为 {s['static_danger_pool_coverage']:.2%}。"
                  + "选中候选保留率为 " + "、".join(f"{k} {m[k]['static_danger_retention']:.2%}" for k in ("C0","C1","D","C3","B","C4")
                                                    if m[k]["static_danger_retention"] is not None) + "。闭环可达性待验证。", "",
                  f"严格去留结果为碰撞重排 {'保留' if s['retention']['C3']['retain'] else '未达到保留门槛'}，"
                  f"联合评分 {'保留' if s['retention']['C4']['retain'] else '未达到保留门槛'}。"
                  "统计结论限定在当前开发窗口，闭环实验尚未启动。 [失败和缺支持样本](failure_cases/index_full.json)", ""])
    return "\n".join(lines)


def handoff(s):
    path = OUT.parents[2] / "HANDOFF_RESEARCH_zh.md"
    with path.open(encoding="utf-8", newline="") as f:
        original = f.read()
    first, *rest = original.splitlines(keepends=True)
    eol = "\r\n" if first.endswith("\r\n") else "\n"
    line = ("**2026-12-13 · 原生复现数值验收通过，64 窗共享候选重排完成。** "
            "6 次逐阶段记录确认首个误差来自 AE 图注意力消息或聚合，世界坐标最大差 2.365×10⁻⁵ m，且碰撞和跨线判定一致。"
            "64 窗使用 3 种子、每池 4 个候选，共 768 个，16 窗调参和 48 窗开发评价。"
            f"碰撞重排{'达到' if s['retention']['C3']['retain'] else '未达到'}保留门槛，"
            f"联合道路评分{'达到' if s['retention']['C4']['retain'] else '未达到'}保留门槛。闭环未启动。 "
            "[数值审计](experiments/road_prior_research/collision_aware_reranking_v1/DETERMINISM_AUDIT_zh.md) · "
            "[重排报告](experiments/road_prior_research/collision_aware_reranking_v1/RERANKING_METHOD_zh.md) · "
            "[结果三线表](experiments/road_prior_research/collision_aware_reranking_v1/three_line_table.html)")
    assert "64 窗共享候选重排完成" not in original
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(first + eol + line + eol + "".join(rest))


def main():
    mode = sys.argv[1]
    suffix = "" if mode == "full" else f"_{mode}"
    s = load(OUT / f"summary{suffix}.json")
    p = load(OUT / f"paired_bootstrap{suffix}.json")
    (OUT / f"three_line_table{suffix}.html").write_text(table(s, p), encoding="utf-8")
    if mode != "full":
        return
    figures(s)
    gate = load(OUT / "logs" / "trace_comparison.json")
    outputs = ["DETERMINISM_AUDIT_zh.md", "PILOT_REANALYSIS_zh.md", "RERANKING_METHOD_zh.md",
               "EXPERIMENT_PROTOCOL.json", "three_line_table.html", "paired_bootstrap.json", "summary.json",
               "figures/", "candidate_cache/", "failure_cases/", "logs/", "completion.json"]
    assert gate["passed_numeric_gate"] and s["windows"] == 64 and s["candidate_count"] == 768
    d = {"date": "2026-12-13", "status": "complete_64_window_development", "trace_numeric_gate_passed": True,
         "native_trace_count": 3, "deterministic_trace_count": 3, "old_pilot_draws_reused": 24,
         "new_development_windows": s["windows"], "evaluation_windows": s["heldout_development_windows"],
         "generated_candidates": s["candidate_count"], "candidate_pools": s["windows"]*3,
         "candidate_reranking_retained": s["retention"]["C3"]["retain"], "joint_retained": s["retention"]["C4"]["retain"],
         "closed_loop_started": False, "official_weights_or_model_modified": False, "confirmation_accessed": False,
         "parent_log_independence_verified": False, "extra_shards_downloaded": 0, "deliverables": outputs}
    method = OUT / "RERANKING_METHOD_zh.md"
    assert "## 64 窗开发结果" not in method.read_text(encoding="utf-8")
    with method.open("a", encoding="utf-8") as f:
        f.write(results_text(s, p))
    handoff(s)
    save(OUT / "completion.json", d)


if __name__ == "__main__":
    main()
