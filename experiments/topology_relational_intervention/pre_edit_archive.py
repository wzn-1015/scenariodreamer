"""Archive and visualize a Phase 1 no-go without starting generation."""
from collections import Counter, defaultdict
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pre_edit_audit import HERE, OUT, digest, read, write

NAMES = {"G0": "Geometry", "G1": "Geometry + true topology", "G2": "Geometry + conditional shuffle",
         "G3": "Geometry + Exact Spacing", "G4": "Lateral magnitude only"}


def table(caption, header, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(val))}</{tag}>" for val in values)
    body = "".join("<tr>" + cells(row, "td") + "</tr>" for row in rows)
    return f"<table><caption>{escape(caption)}</caption><thead><tr>{cells(header, 'th')}</tr></thead><tbody>{body}</tbody></table>"


def render_figures(result):
    figure, (axes, null_ax) = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
    for row, (name, stats) in enumerate(result["contrasts"].items()):
        point = stats["macro_gain_nat"]
        low, high = stats["ci95"]
        axes.errorbar(point, row, xerr=[[point - low], [high - point]], fmt="o", color="#306988", capsize=4)
    axes.axvline(0, color="#58636b", lw=1)
    axes.axvline(.02, color="#ac6653", lw=1, dashes=[3, 2], label="Minimum meaningful gain")
    axes.set_yticks(range(3), ["G1 − geometry", "G1 − shuffle", "G1 − Exact Spacing"])
    axes.invert_yaxis()
    axes.set_xlabel("Paired change (nat per choice)")
    axes.set_title("Recording-macro scores and 95% intervals", loc="left", fontsize=11)
    axes.legend(loc="lower right", frameon=False, fontsize=8)
    null = [x["macro_score_nat"] for x in result["g2_placebo_distribution"]]
    null_ax.hist(null, bins=15, color="#a8c0cd", edgecolor="white")
    null_ax.axvline(result["scores"]["G1"]["macro_score_nat"], color="#306988", label="True topology", linewidth=1.8)
    null_ax.axvline(result["permutation_95th_percentile_nat"], color="#ac6653", dashes=[3, 2],
                    label="Shuffle 95th percentile", linewidth=1.4)
    null_ax.set_title("99 geometry-stratified placebo fits", loc="left", fontsize=11)
    null_ax.set_xlabel("Recording-macro log-score (nat per choice)")
    null_ax.set_ylabel("Permutation fits")
    null_ax.legend(frameon=False, fontsize=8)
    for ax in (axes, null_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.18)
    figure.suptitle("Pre-edit topology increment · development gate", fontsize=14, weight="bold")
    for ext in ("png", "pdf"):
        figure.savefig(OUT / f"figures/stage1_gate.{ext}", dpi=210)
    plt.close(figure)


def main():
    result = read(OUT / "topology_incremental_value.json")
    if result["decision"] != "NO-GO":
        raise SystemExit("Phase 1 passed: this no-go archive is inapplicable")
    audit = read(OUT / "stage0_audit.json")
    frozen = read(OUT / "frozen_topology_labels.json")
    pair = read(OUT / "candidate_scores.json")
    figures = OUT / "figures"
    failures = OUT / "failure_cases"
    figures.mkdir(exist_ok=True)
    failures.mkdir(exist_ok=True)
    stops = {"status": "stopped_at_phase1_gate", "generation": False, "editor_calls": 0,
             "selection_scores": None, "joint_success": None, "target_success": None,
             "background_max_displacement": None, "background_mean_displacement": None,
             "candidate_abstention": None, "reason": "No required paired contrast passed the preregistered gate."}
    write(OUT / "candidate_bank_manifest.json", {
        **stops, "candidate_count_K": None, "new_candidates": [], "historical_bank_available": False,
        "historical_anchor_audit": "stage0_audit.json", "historical_anchor_count": len(audit["historical_sources"]),
        "phase1_real_hypotheses": "frozen_topology_labels.json",
        "scope": "No shared generated K-candidate bank was built; previously decoded anchors were audited.",
    })
    write(OUT / "selection_results.json", {
        **stops, "arms": {arm: {"status": "not_run", "chosen_ids": None} for arm in ("E0", "E1", "E2", "E3", "E4")},
        "metrics": {"edit_norm": None, "target_error": None, "centerline_distance": None, "lateral_jsd": None,
                    "conditional_distance_coverage": None, "relative_speed_difference": None,
                    "seconds_per_success": None, "failure_attribution_candidate_vs_editor": None},
        "phase1_scores": "candidate_scores.json", "generated_candidate_results": None,
    })
    paired = defaultdict(list)
    for row in pair["rows"]:
        paired[row["scene"]].append(row)
    low_score_pairs, low_score_scenes = {}, {}
    for baseline in ("G0", "G2", "G3"):
        low_score_pairs[baseline] = [
            {"scene": row["scene"], "pair": row["pair"], "observed_side": row["observed_side"],
             "paired_log_score_difference_nat": row["log_scores_nat"]["G1"] - row["log_scores_nat"][baseline]}
            for row in pair["rows"] if row["log_scores_nat"]["G1"] < row["log_scores_nat"][baseline]
        ]
        low_score_scenes[baseline] = [
            {"scene": scene, "pair_count": len(rows), "mean_difference_nat": delta} for scene, rows in paired.items()
            if (delta := float(np.mean([x["log_scores_nat"]["G1"] - x["log_scores_nat"][baseline] for x in rows]))) < 0
        ]
    write(failures / "stage1.json", {
        "unsupported": [{key: row[key] for key in ("scene", "excluded")}
                        for row in frozen["recordings"]["test"] if not row["probes"]],
        "lower_log_score_pair_rows": low_score_pairs, "lower_log_score_scenes": low_score_scenes,
        "generated_editor_failures": None,
    })
    rel_headers = ("关系", "训练镜像位置数", "开发镜像位置数")
    relation = result["relations_across_both_alternatives"]
    relations = [(key, relation["train"].get(key, 0), relation["test"].get(key, 0)) for key in relation["train"]]
    score_rows = [(name, NAMES[name], f"{result['scores'][name]['macro_score_nat']:.6f}",
                   f"{result['scores'][name]['pair_score_nat']:.6f}") for name in NAMES]
    diffs = [(name, f"{stats['macro_gain_nat']:+.6f}", f"{stats['pair_weighted_gain_nat']:+.6f}",
              f"[{stats['ci95'][0]:+.6f}, {stats['ci95'][1]:+.6f}]", f"{stats['holm_p']:.4f}", "未通过")
             for name, stats in result["contrasts"].items()]
    null = result["g2_placebo_distribution"]
    quantiles = np.quantile([r["macro_score_nat"] for r in null], [0, .05, .5, .95, 1])
    status_rows = [("开发场景支持", f"{result['development_supported_recordings']}/{result['development_scene_count']}"),
                   ("开发车对", result["development_pair_count"]),
                   ("G2 分布 min / p05 / p50 / p95 / max", " / ".join(f"{val:.6f}" for val in quantiles)),
                   ("G1 置乱尾概率", f"{result['monte_carlo_tail_p_descriptive']:.2f}"),
                   ("生成候选与冻结编辑器", "阶段 1 未过门，未执行")]
    sections = [
        table("表 1 · 静态侧别对数得分（越高越好）", ("组", "输入", "记录宏平均 nat", "逐车对等权 nat"), score_rows),
        table("表 2 · 预登记的三项配对比较", ("对照", "记录宏平均差 nat", "逐车对均值差 nat", "95% CI",
                                               "Holm p", "门槛"), diffs),
        table("表 3 · 两个镜像备选位置的拓扑关系", rel_headers, relations),
        table("表 4 · 样本、置乱与执行状态", ("核查项", "结果"), status_rows),
    ]
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>拓扑感知编辑前筛选三线表</title><style>
body{font:16px system-ui,sans-serif;margin:2rem auto;max-width:1120px;padding:0 1rem;color:#152c3c}
table{border-collapse:collapse;width:100%;border-top:2px solid;border-bottom:2px solid;margin-bottom:2.2rem}
thead{border-bottom:1px solid}caption{text-align:left;font-weight:650;margin:.8rem 0}
th,td{padding:.6rem;text-align:right}th:first-child,td:first-child{text-align:left}
section{overflow:auto}a{color:#306988}</style><h1>编辑前拓扑增量验证</h1>
<p>阶段 1 结论为 NO-GO。候选筛选及编辑未执行。<a href="experiment_report_zh.md">方法及统计口径</a></p>
"""
    (OUT / "three_line_table.html").write_text(page + "".join(f"<section>{x}</section>" for x in sections) + "</html>\n",
                                               encoding="utf-8")
    render_figures(result)
    print("Archived pair scores, negative cases, three-line tables, and two plot formats.", flush=True)


if __name__ == "__main__":
    main()
