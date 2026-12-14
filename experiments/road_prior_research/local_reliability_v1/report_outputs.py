"""Render three-line tables and audit the support of the topology ranking."""

from collections import Counter, defaultdict
from html import escape
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnose import HERE, ARMS, PROTOCOL, Scene, auc_ap, extract, predict, read, save


def table(title, fields, entries):
    def cells(tag, values):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"

    return f"<h2>{escape(title)}</h2><table><thead>" + cells("th", fields) + "</thead><tbody>" + "".join(
        cells("td", row) for row in entries) + "</tbody></table>"


def fmt(value):
    return "NA" if value is None else f"{value:.6g}"


def write_tables(result, intervals, counts, kind):
    sections = []
    for split, metrics in result.items():
        sections.append(table(f"{split} · {counts[split]} 个场景，四种输入", ["指标", *ARMS], (
            (field, *(fmt(arms[m]["overall"]) for m in ARMS)) for field, arms in metrics.items()
        )))
    sections.append(table("测试队列按扰动强度的 B5 校准", ["指标", "clean", "low", "medium", "high"], (
        (field, *(fmt(arms["B5"][l]) for l in ("clean", "low", "medium", "high")))
        for field, arms in result["test"].items() if field.endswith((".brier", ".ece"))
    )))
    rows = []
    for field, comparisons in intervals["test"].items():
        for contrast, row in comparisons.items():
            rows.append((field, contrast, row["n"], fmt(row["difference"]),
                         "[" + ", ".join(fmt(v) for v in row["ci95"]) + "]"))
    sections.append(table("测试队列 2000 次场景配对 Bootstrap", ["指标", "比较", "n", "差", "95% CI"], rows))
    sections.append(table("测试队列按实际扰动类型分组", ["扰动", "配对副本", "AUROC", "AUPRC"], (
        (label, val["variants"], fmt(val["auroc"]), fmt(val["auprc"])) for label, val in kind.items()
    )))
    downstream = HERE / "frozen_decode_consistency.json"
    if downstream.exists():
        check = read(downstream)
        arms = list(check["metrics"])
        sections.append(table("附加验证 · 16 场冻结 AE 重建一致性", ["指标", *arms],
                              ((key, *(fmt(check["metrics"][arm][key]) for arm in arms))
                               for key in check["metrics"]["B1"])))
    template = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>局部可靠性场景诊断</title>
<style>
body{font:15px system-ui,sans-serif;margin:1.5rem;color:#15232a}
table{border-collapse:collapse;border-block:2px solid;margin:1rem 0 2rem}
thead{border-bottom:1px solid} td,th{padding:.45rem .65rem;text-align:right}
td:first-child,th:first-child{text-align:left}
</style><h1>局部可靠性场景诊断</h1>
<p>真实快照上的合成局部扰动。B0 是未扰动参照。B6 使用扰动标签和相同修复建议。</p>"""
    (HERE / "three_line_table.html").write_text(template + "\n".join(sections) + "</html>", encoding="utf-8")


def summarize_kinds(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"]].append(row)
    output = {}
    for kind, records in sorted(groups.items()):
        block = output[kind] = {"variants": len(records)}
        for field in ("auroc", "auprc", "brier", "ece"):
            by_source = defaultdict(list)
            for row in records:
                if row[field] is not None:
                    by_source[row["source"]].append(row[field])
            if by_source:
                vals = np.array([np.mean(v) for v in by_source.values()])
                rng = np.random.default_rng(26121232)
                boot = rng.choice(vals, (2000, len(vals)), replace=True).mean(1)
                block[field] = float(vals.mean())
                block[f"{field}_ci95"] = np.quantile(boot, [.025, .975]).tolist()
                block[f"{field}_scenes"] = len(vals)
    return output


def support_audit():
    protocol = read(PROTOCOL)
    coeffs = read(HERE / "model_coefficients.json")["local"][1]
    model = tuple(np.asarray(part) for part in coeffs)
    counts = Counter()
    scores, aucs, approximated_max = [], [], []
    with (HERE / "perturbation_ledger.jsonl").open(encoding="utf-8") as stream:
        entries = [item for line in stream if (item := json.loads(line))["split"] == "test"
                   and item["severity"] != "clean"]
    with np.load(HERE / "clean_samples.npz") as archive:
        for scene in entries:
            tag = f"test/{scene['source']}"
            clean = Scene(*(archive[f"{tag}/{column}"].copy() for column in ("lane", "succ", "car")))
            y = np.zeros_like(clean.succ)
            for edit in scene["edits"]:
                if edit["kind"] == "delete_successor":
                    a, b = edit["src"], edit["dst"]
                    y[a, b] = True
                    clean.succ[a, b] = False
                elif edit["kind"] in {"lane_shift", "lane_jitter"}:
                    clean.lane[edit["index"]] += edit["delta_xy"]
            x, (_, candidate, _), (src, dst, _), _ = extract(clean)
            p = predict(model, x[1])
            target = y[src, dst]
            counts["perturbed_variants"] += 1
            counts["deleted_links"] += int(target.sum())
            counts["proposed_candidate_links"] += int(candidate.sum())
            counts["proposed_deleted_links"] += int(target[candidate].sum())
            counts["proposed_false_links"] += int((candidate & ~target).sum())
            counts["variants_with_zero_competing_false_proposals"] += int(target[candidate].any()
                                                                         and not (candidate & ~target).any())
            auc, ap = auc_ap(target[candidate], p[candidate])
            if auc is not None:
                aucs.append((auc, ap))
            if len(p[candidate]):
                approximated_max.append(float(p[candidate].max()))
            scores.extend(p[candidate & target])
    return {"scope": "Post-hoc candidate-support audit, unchanged fitted models and same measured corrupted snapshots.",
            "proposal_rule": "Observed absent directed edge, endpoint separation <1 m and tangent dot >0.9",
            "registered_repair_probability_threshold": .5,
            "protocol_seed": protocol["seed"], **counts,
            "variants_with_both_labels": len(aucs),
            "candidate_only_macro_auroc": float(np.mean([v[0] for v in aucs])) if aucs else None,
            "candidate_only_macro_auprc": float(np.mean([v[1] for v in aucs])) if aucs else None,
            "probability_of_deleted_proposals_quantiles": np.quantile(scores, [.05, .5, .95]).tolist(),
            "highest_suggested_probability": max(approximated_max)}


def figure(metrics):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    arms = ("B3", "B4", "B5", "B6")
    markers = np.arange(4)
    for i, arm in enumerate(arms):
        vals = [metrics[f"{d}.auroc"][arm]["overall"] for d in ("lane", "link", "vehicle", "near_pair")]
        axes[0].bar(markers + (i - 1.5) * .19, vals, .19, label=arm)
    axes[0].set(xticks=markers, xticklabels=["Lane", "Directed link", "Vehicle", "Pair"],
                ylim=(.4, 1.05), ylabel="Scene-macro AUROC")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fields = ("geometry_m", "position_m", "speed_mps", "yaw_deg", "relative_velocity_mps")
    markers = np.arange(len(fields))
    for i, arm in enumerate(("B3", "B4", "B5", "B6")):
        rel = [metrics[f][arm]["overall"] / metrics[f]["B1"]["overall"] for f in fields]
        axes[1].bar(markers + (i - 1.5) * .19, rel, .19, label=arm)
    axes[1].axhline(1, color="#111111", linewidth=1)
    axes[1].set(xticks=markers, xticklabels=["Geometry", "Position", "Speed", "Yaw", "Relative\nvelocity"],
                ylabel="Recovery error / untouched corruption")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Real WOMD snapshots with synthetic perturbations · 254 test scenarios")
    fig.savefig(folder / "diagnostic.png", dpi=170)


def main():
    s = read(HERE / "summary.json")
    deltas = read(HERE / "paired_bootstrap.json")
    kinds = summarize_kinds(read(HERE / "kind_metrics.json")["test"])
    write_tables(s["metrics"], deltas["splits"], s["counts"], kinds)
    save("kind_summary.json", kinds)
    support = support_audit()
    save("topology_support_audit.json", support)
    figure(s["metrics"]["test"])
    rows = read(HERE / "record_metrics.json")["test"]
    worst = sorted((row for row in rows if row["severity"] == "clean" and
                    row["methods"]["B5"]["recovery"]["relative_velocity_mps"] is not None),
                   key=lambda r: r["methods"]["B5"]["recovery"]["relative_velocity_mps"], reverse=True)[:12]
    save("failure_cases/clean_drift_top12.json", worst)
    print(json.dumps(support, indent=2))


if __name__ == "__main__":
    main()
