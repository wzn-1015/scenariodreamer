"""Build the no-go archive from completed diagnostics and historical readouts."""
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "topology_relational_intervention/pilot_v3"
OLD = HERE.parent / "new_research"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def table(caption, headers, rows):
    def cells(items, tag):
        return "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in items)
    body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows)
    return f"<table><caption>{caption}</caption><thead><tr>{cells(headers, 'th')}</tr></thead><tbody>{body}</tbody></table>"


def figures(diag):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.1, 4.1), layout="constrained")
    colors = ["#3b769a", "#649776", "#ab5d50"]
    for row, color in zip(diag["rows"], colors, strict=True):
        foo = row["finite_difference"]
        a.plot([x["h"] for x in foo], [x["max_relative_error"] * 100 for x in foo],
               marker="o", label=row["scene"], color=color)
        vehicles = row["effects"]["vehicles"]
        b.scatter([x["distance_m"] for x in vehicles], [x["probe_actual_m"] * 1000 for x in vehicles],
                  label=row["scene"], color=color, edgecolor="white", s=33, alpha=.9)
    a.axhline(5., color="#505b65", linestyle=":", label="5% gate at h=0.005")
    a.axvline(.005, color="#505b65", linestyle=":")
    b.axvline(12., color="#505b65", linestyle=":")
    b.axhline(1., color="#505b65", linestyle=":")
    a.set(xscale="log", yscale="log", xlabel="Target latent perturbation h (AE L2)",
          ylabel="Worst direction relative error (%)", title="Autograd vs central differences")
    b.set(yscale="log", xlabel="Distance from target (m)", ylabel="Measured centered response (mm)",
          title="Other vehicles at h=0.08")
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.17)
    fig.suptitle("Frozen Scenario Dreamer decoder · three development scenes", fontsize=14, weight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/sensitivity_diagnostic.{ext}", dpi=200)
    plt.close(fig)


def main():
    diag_path = HERE / "diagnostic/summary.json"
    diag = read(diag_path)
    assert diag["gate"] == "NO-GO" and not (HERE / "development").exists()
    assert read(HERE / "diagnostic/completion.json")["summary_sha256"] == sha(diag_path)
    assert read(HERE / "diagnostic/inputs.json")["code_sha256"] == sha(HERE / "run.py")
    assert read(HERE / "diagnostic/inputs.json")["protocol_sha256"] == sha(HERE / "EXPERIMENT_PROTOCOL.json")
    (HERE / "failure_cases").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    historical = read(PILOT / "summary.json")
    assert read(PILOT / "completion.json")["summary_sha256"] == sha(PILOT / "summary.json")
    old_failures = read(OLD / "failure_cases/locality.json")
    old_topology = read(OLD / "failure_cases/topology.json")
    pre_edit = PILOT.parent / "experiment_results/pre_edit_selection_v1"
    closure = read(pre_edit / "completion.json")
    assert all(sha(pre_edit / name) == expected for name, expected in closure["sha256"].items())
    original = [row for row in historical["rows"] if row["eligible"]]
    assert len(original) == 48
    sample = np.random.default_rng(88243).integers(len(original), size=(10000, len(original)))
    historic = {}
    for arm in ("E4_target", "E4_protected", "E4_direct"):
        values = [row["arms"][arm] for row in original]
        failed = [value for value in values if "target" in value["failed"]]
        historic[arm] = {
            "joint_success": sum(value["success"] for value in values),
            "target_success": len(values) - len(failed),
            "mean_background_max_m": float(np.mean([value["background_max_m"] for value in values])),
            "failure_counts": dict(Counter(k for value in values for k in value["failed"])),
            "target_failures_at_radius": sum((value["latent_l2"] or 0.) >= .159999 for value in failed),
            "background_argmax_vehicle_archived": False,
        }
    compares = {}
    for metric in ("target_success", "success", "background_max_m"):
        def extract(data):
            return float("target" not in data["failed"] if metric == "target_success" else data[metric])
        diff = np.array([extract(row["arms"]["E4_protected"]) - extract(row["arms"]["E4_target"])
                         for row in original])
        wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
        compares[metric] = {"delta": float(diff.mean()), "ci95": np.quantile(diff[sample].mean(1), [.025, .975]).tolist(),
                            "positive": wins, "negative": losses,
                            "p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.}
    previous = 0.
    for i, row in enumerate(sorted(compares.values(), key=lambda x: x["p"])):
        previous = max(previous, min(1., row["p"] * (len(compares) - i)))
        row["holm_p"] = previous
    write(HERE / "paired_bootstrap.json", {
        "new_edit_comparisons": None, "reason": "three-scene gate failed; E0-E5 experiment not run",
        "archived_pilot_only_exploratory": compares, "repetitions": 10000, "seed": 88243,
        "pairing_unit": "historical generated development scene",
        "diagnostic_population_confidence_intervals": None,
    })
    cases = []
    effects = []
    originals = {row["scene"]: row for row in original}
    for row in diag["rows"]:
        nums = row["finite_difference"]
        gate = next(q["max_relative_error"] for q in nums if q["h"] == .005)
        if gate > .05:
            cases.append({"scene": row["scene"], "reason": "0.005 AE finite-difference error >5%",
                          "observed": gate, "threshold": .05, "diagnostic_file": f"diagnostic/scene_{row['scene']}.json"})
        details = row["effects"]
        max_actual = max(details["vehicles"], key=lambda x: x["probe_actual_m"])
        largest_predicted = max(details["vehicles"], key=lambda x: x["archived_single_linear_pred_m"])
        effects.append({"scene": row["scene"], "target_token": row["target_token"],
                        "actual_max_probe": max_actual,
                        "largest_archived_single_linear_prediction": largest_predicted,
                        "archived_single_actual_max_m": originals[row["scene"]]["arms"]["E4_target"]["background_max_m"],
                        "far_above_1mm": [x for x in details["vehicles"] if x["distance_m"] >= 12. and x["probe_actual_m"] > .001],
                        "within_scene_spearman": details["spearman"]})
    write(HERE / "failure_cases/diagnostic.json", {
        "numeric_gate_failures": cases, "historical_target_failures": {
            arm: [r for r in original if "target" in r["arms"][arm]["failed"]]
            for arm in ("E4_target", "E4_protected")},
        "historical_archives": {"locality_no_candidate": len(old_failures["ineligible"]),
                                "locality_eligible_with_failure_in_some_arm": len(old_failures["failed_edits"]),
                                "old_topology_sections": list(old_topology),
                                "pre_edit_selection_completion_sha256": sha(pre_edit / "completion.json")},
    })
    total = {"decision": "NO-GO", "rerun_old_baseline": False, "diagnostic_scenes": len(diag["rows"]),
             "archived_eligible_scenes": 48, "new_editor_comparisons": 0, "new_generated_scenes": 0,
             "confirmation_used": False, "closed_loop": False, "diagnostic": "diagnostic/summary.json",
             "figures": "figures/sensitivity_diagnostic.png",
             "gpu_peak_allocated_mib": diag["peak_allocated_mib"], "gpu_peak_reserved_mib": diag["peak_reserved_mib"],
             "elapsed_seconds": diag["elapsed_seconds"], "historic": historic, "diagnostic_effects": effects,
             "role_selection_stage": "not_run_due_to_failed_numeric_gate", "diagnostic_input_hashes": read(HERE / "diagnostic/inputs.json")}
    write(HERE / "summary.json", total)
    rows = [(row["scene"], row["target_token"], row["vehicle_count"] - 1, f"{row['non_target_max_xy_jacobian']:.5f}",
             *[f"{100*v['max_relative_error']:.2f}%" for v in row["finite_difference"]],
             f"{row['effects']['spearman']:.3f}") for row in diag["rows"]]
    assets = [
        table("三场景梯度诊断", ["场景","目标 token","其它车辆","最大非目标 Jacobian m/AE","h=.001","h=.005",
                                  "h=.02","h=.08","h=.16","位移排序 ρ"], rows),
        table("历史对照（仅复用旧结果）", ["方法","目标成功","联合成功","平均最大背景 mm","目标失败",
                                           "其中达到半径"], [
            (k, v["target_success"], v["joint_success"], f"{v['mean_background_max_m']*1000:.2f}",
             v["failure_counts"].get("target", 0), v["target_failures_at_radius"]) for k, v in historic.items()
        ]),
        table("历史配对保护版减单 Token", ["指标","差值（比例或 m）","95% CI","Holm p"], [
            (k, f"{v['delta']:.6f}", f"[{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}]", f"{v['holm_p']:.4g}")
            for k,v in compares.items()
        ]),
    ]
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>选择性反事实响应</title>
<style>body{font:16px system-ui,sans-serif;color:#183142;margin:2rem auto;max-width:1150px;padding:0 1rem}
table{width:100%;border-collapse:collapse;border-top:2px solid;border-bottom:2px solid;margin:1.4rem 0 2rem}
thead{border-bottom:1px solid}caption{text-align:left;font-weight:650;margin-bottom:.6rem}
th,td{text-align:right;padding:.6rem}td:first-child,th:first-child{text-align:left}section{overflow:auto}</style>
<h1>选择性反事实响应 · NO-GO</h1><p>数值前置门槛未通过，E0–E5 未运行。梯度误差为每场八个方向的最大相对误差。</p>
"""
    (HERE / "three_line_table.html").write_text(head + "".join(f"<section>{x}</section>" for x in assets) + "</html>\n",
                                                encoding="utf-8")
    figures(diag)


if __name__ == "__main__":
    main()
