"""Render pilot tables and figures from completed source summaries."""
from collections import Counter
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "new_research"
FIG = TARGET / "figures"
LOCAL = HERE / "pilot_v3"
TOPO = HERE / "topology_v1"
ARM_NAMES = {
    "E0_official": "E0 官方", "E2_spacing": "E2 精确间距",
    "E4_target": "E4 目标 token", "E4_local": "E4 三车无保护",
    "E4_protected": "E4 三车保护", "E7_random": "E7 范数匹配随机", "E4_direct": "E4 直接位置",
}
SHORT = {
    "E0_official": "Official", "E2_spacing": "Spacing", "E4_target": "Target-only",
    "E4_local": "Local", "E4_protected": "Protected", "E7_random": "Random", "E4_direct": "Direct XY",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def interval(value, factor=1., digits=3):
    return "[" + ", ".join(f"{x * factor:.{digits}f}" for x in value) + "]"


def table(caption, heading, rows):
    cells = "".join("<th>" + escape(str(name)) + "</th>" for name in heading)
    body = "".join("<tr>" + "".join("<td>" + escape(str(value)) + "</td>" for value in row) + "</tr>"
                   for row in rows)
    return f"<table><caption>{escape(caption)}</caption><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"


def architecture():
    figure, axes = plt.subplots(figsize=(12, 4.6))
    axes.set(xlim=(0, 12), ylim=(0, 4.6))
    axes.axis("off")
    boxes = [
        (0.30, 3.15, 2.55, "WOMD snapshots\nLane graph + agent states", "#eaf0f7"),
        (3.25, 3.15, 2.45, "Vector AE encoder\nL2L → L2A → A2A", "#eaf0f7"),
        (6.1, 3.15, 2.45, "Latent diffusion\nA2L → L2L → L2A → A2A", "#eaf0f7"),
        (8.95, 3.15, 2.7, "Cached final latents\nAgents × 8 / Lanes × 24", "#eaf0f7"),
        (8.95, 1.25, 2.7, "Local latent edit\nTarget and up to 2 neighbors", "#ebf5ef"),
        (6.1, 1.25, 2.45, "Frozen AE decoder\nL2L → L2A → A2A", "#eaf0f7"),
        (3.25, 1.25, 2.45, "Full decoded state\nFixed map + agent states", "#eaf0f7"),
        (0.30, 1.25, 2.55, "Matched evaluation\nTarget error + spillover", "#ebf5ef"),
    ]
    for x, y, width, label, color in boxes:
        axes.add_patch(FancyBboxPatch((x, y), width, .86, boxstyle="round,pad=.045,rounding_size=.08",
                                      linewidth=1, facecolor=color, edgecolor="#384c60"))
        axes.text(x + width/2, y + .43, label, ha="center", va="center", fontsize=9.4, color="#182b3b")
    for left, right in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]:
        x0, y0, w0, _, _ = boxes[left]
        x1, y1, w1, _, _ = boxes[right]
        if y0 == y1 and x0 < x1:
            a, b = (x0 + w0 + .05, y0 + .43), (x1 - .055, y1 + .43)
        elif y0 == y1:
            a, b = (x0 - .05, y0 + .43), (x1 + w1 + .05, y1 + .43)
        else:
            a, b = (x0 + w0/2, y0 - .06), (x1 + w1/2, y1 + .92)
        axes.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#384c60"))
    axes.annotate("Decoder Jacobian at the anchor", xy=(10.3, 1.19), xytext=(7.33, .57),
                  arrowprops={"arrowstyle": "->", "color": "#37674c", "connectionstyle": "arc3,rad=.15"},
                  ha="center", va="center", color="#37674c", fontsize=10)
    axes.text(0.30, 4.33, "Scenario Dreamer · static initial-scene pilot", weight="bold", fontsize=15, color="#182b3b")
    for suffix in ("png", "pdf"):
        figure.savefig(FIG / f"architecture.{suffix}", dpi=200, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)


def outcome_figure(results):
    arms = [arm for arm in ARM_NAMES if arm not in ("E0_official", "E2_spacing")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    palette = ["#4d759e", "#75889b", "#30805e", "#958678", "#3c505b"]
    specs = [("eligible_success_fraction", "Joint success (%)", 100),
             ("background_max_m", "Mean maximum background displacement (mm)", 1000)]
    for ax, (metric, label, factor) in zip(axes, specs, strict=True):
        for i, (arm, color) in enumerate(zip(arms, palette, strict=True)):
            arm_stats = results["arms"][arm]
            if isinstance(arm_stats[metric], dict):
                value, ci = arm_stats[metric]["mean"], arm_stats[metric]["ci95"]
            else:
                value, ci = arm_stats[metric], arm_stats["eligible_success_ci95"]
            ax.errorbar(value * factor, i, xerr=[[max(0., value-ci[0])*factor], [max(0., ci[1]-value)*factor]],
                        color=color, fmt="o", capsize=3.5, markersize=5)
        ax.set_yticks(range(len(arms)), [SHORT[arm] for arm in arms])
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.set_xlabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xscale("symlog", linthresh=2)
    axes[1].set_xlim(-.25, 720)
    axes[1].set_xticks([0, 1, 5, 20, 100, 500], ["0", "1", "5", "20", "100", "500"])
    fig.suptitle("Local edit pilot · 48 eligible development scenes · pointwise 95% intervals", fontsize=12)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"pilot_outcomes.{suffix}", dpi=200)
    plt.close(fig)


def main():
    loc = read(LOCAL / "summary.json")
    topo = read(TOPO / "summary.json")
    config = read(TARGET / "EXPERIMENT_PROTOCOL.json")
    eligible = [row for row in loc["rows"] if row["eligible"]]
    cp = config["optimization"]
    rng = np.random.default_rng(cp["bootstrap_seed"])
    draw = rng.integers(len(eligible), size=(cp["bootstrap_replicates"], len(eligible)))
    comparisons = {}
    for control in ("E4_target", "E4_local"):
        comparisons[control] = {}
        for metric in ("target_error_m", "background_max_m", "background_rms_m", "latent_l2"):
            x = np.array([row["arms"]["E4_protected"][metric] - row["arms"][control][metric] for row in eligible])
            comparisons[control][metric] = {"mean_difference": float(x.mean()),
                                            "ci95": np.quantile(x[draw].mean(1), [.025, .975]).tolist()}
    exclusions = dict(Counter(row["reason"] for row in loc["rows"] if not row["eligible"]))
    counts = {arm: dict(Counter(cause for row in eligible for cause in row["arms"][arm]["failed"]))
              for arm in ARM_NAMES}
    grad = np.array([row["gradient_relative_error"] for row in eligible])
    summary = {
        "completed_main_experiments": 2, "completed_smoke_checks": 2,
        "confirmation_used": False, "new_model_training_runs": 0, "cloud_runs": 0,
        "recommendation": "topology support with pre-edit geometry-matched control; GO for gate design only",
        "locality": {**{key: value for key, value in loc.items() if key != "rows"},
                     "raw_data": "../topology_relational_intervention/pilot_v3/summary.json",
                     "input_hashes": read(LOCAL / "inputs.json"),
                     "failed_guard_counts": counts, "not_eligible": exclusions,
                     "finite_difference_relative_error": {"mean": float(grad.mean()), "max": float(grad.max())},
                     "paired_secondary_exploratory": comparisons},
        "topology": {**{key: value for key, value in topo.items() if key != "rows"},
                     "raw_data": "../topology_relational_intervention/topology_v1/summary.json"},
    }
    write(TARGET / "summary.json", summary)
    write(TARGET / "failure_cases/locality.json", {
        "ineligible": [row for row in loc["rows"] if not row["eligible"]],
        "failed_edits": [{**row, "arms": {arm: item for arm, item in row["arms"].items() if not item["success"]}}
                         for row in eligible if any(not item["success"] for item in row["arms"].values())],
    })
    write(TARGET / "failure_cases/topology.json", {
        "unsupported": [row for row in topo["rows"] if not row["pairs"]],
        "negative_vs_context": [row for row in topo["rows"] if row["pairs"]
                                and row["score"]["topology"] < row["score"]["context"]],
    })
    ctrl_rows = []
    for arm, name in ARM_NAMES.items():
        line = loc["arms"][arm]
        ctrl_rows.append((name, f"{line['successes']}/{loc['eligible']}",
                          f"{line['eligible_success_fraction']*100:.1f}",
                          interval(line["eligible_success_ci95"], 100, 1),
                          f"{line['all_source_success_fraction']*100:.1f}",
                          f"{line['target_error_m']['mean']:.5f}",
                          f"{line['background_max_m']['mean']:.5f}",
                          f"{line['latent_l2']['mean']:.5f}" if "latent_l2" in line else "—",
                          line["new_vehicle_collision_pairs"]))
    metric_cols = list(loc["static"]["E0_official"])
    metrics = [(col, *(f"{loc['static'][arm][col]:.6f}" for arm in ARM_NAMES)) for col in metric_cols]
    pair_rows = [(SHORT[arm], f"{test['delta_pp']:.2f}", interval(test["ci95_pp"], digits=2),
                  f"{test['holm_p']:.5g}") for arm, test in loc["contrasts"].items()]
    topo_rows = [(name, f"{test['gain_nat_per_pair']:.5f}", interval(test["ci95"], digits=5),
                  f"{test['holm_p']:.4g}" if "holm_p" in test else "探索诊断")
                 for name, test in topo["contrasts"].items()]
    reason_rows = [(ARM_NAMES[arm], *(stats.get(key, 0) for key in
                  ("target", "background", "speed", "heading", "box", "type", "map", "collision")))
                   for arm, stats in counts.items()]
    continuous_rows = [(SHORT[arm], key, f"{test['mean_difference']:.6f}", interval(test["ci95"], digits=6))
                       for arm, metrics_for_arm in comparisons.items() for key, test in metrics_for_arm.items()]
    sections = [
        table("表 1 · 静态编辑主终点", ["方法", "联合成功", "可编辑成功 %", "95% CI", "全部源成功 %",
              "平均目标误差 m", "平均最大背景位移 m", "平均 Δz L2", "新增碰撞对"], ctrl_rows),
        table("表 2 · 保护版减无保护对照", ["对照", "联合成功差 pp", "配对 95% CI", "Holm p"], pair_rows),
        table("表 3 · 连续差值的探索性配对区间", ["对照", "误差/单位", "保护版 − 对照", "配对 95% CI"], continuous_rows),
        table("表 4 · E3 真实车对 log-score", ["对照", "拓扑模型减对照 nat/pair", "配对 95% CI", "Holm p"], topo_rows),
        table("表 5 · 静态分布读数", ["指标", *ARM_NAMES.values()], metrics),
        table("表 6 · 各守卫失败数（可重叠）", ["方法", "目标", "背景", "速度", "航向", "尺寸", "类型", "地图", "碰撞"], reason_rows),
    ]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Scenario Dreamer · 开发实验三线表</title>
<style>body{font:16px system-ui,sans-serif;max-width:1260px;margin:2rem auto;padding:0 1rem;color:#182b3b}
table{width:100%;border-collapse:collapse;border-top:2px solid;border-bottom:2px solid;margin:1.4rem 0 2rem}
thead{border-bottom:1px solid}caption{text-align:left;font-weight:650;margin-bottom:.6rem}
th,td{text-align:right;font-size:.86rem;padding:.5rem .4rem}td:first-child,th:first-child{text-align:left}
section{overflow-x:auto}a{color:#245980}</style>
<h1>Scenario Dreamer 开发实验</h1>
<p>初始场景静态编辑 64 源，48 个满足条件。E3 为 448 真值拟合场景和 64 个开发参考，其中 53 个有支持车对。
统计与指标定义见 <a href="EXPERIMENT_REPORT_zh.md">实验报告</a>。</p>
"""
    (TARGET / "three_line_table.html").write_text(html + "".join(f"<section>{content}</section>" for content in sections)
                                                  + "</html>\n", encoding="utf-8")
    architecture()
    outcome_figure(loc)


if __name__ == "__main__":
    main()
