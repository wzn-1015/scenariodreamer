"""Run a grouped, centerline-only interaction probe and plot static distributions."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from diagnose import cluster, save_html, table


HERE = Path(__file__).resolve().parent


def interaction_probe(rows, arm):
    # Front gap is defined partly through the target's lane assignment and heading.
    # This measures conditional association only and excludes its missingness.
    keys = ("same_polyline_front_gap_m", "lateral_offset_m", "speed_mps", "length_m", "width_m")
    data = [r for r in rows if r["arm"] == arm and all(r[k] for k in keys)]
    fgap, offset, speed, length, width = np.array([[float(r[k]) for k in keys] for r in data]).T
    source = [cluster(r["source"]) if arm == "real" else r["source"] for r in data]
    unique, groups = np.unique(source, return_inverse=True)
    target = (np.abs(offset) > 0.5).astype(float)
    branch = ["branch_or_merge" in r["topology"].split("|") for r in data]
    common = np.column_stack((np.ones(len(data)), speed / 10, length / 5, width / 2, branch))
    gap = np.column_stack((np.log1p(np.maximum(fgap, 0)), fgap < 0))
    features = (common, np.column_stack((common, gap)))
    losses = np.empty((len(target), 2))
    rng = np.random.default_rng(421)
    group_fold = rng.permutation(len(unique)) % 5
    for fold in range(5):
        test = group_fold[groups] == fold
        train = ~test
        for i, x in enumerate(features):
            train_x, train_y = x[train], target[train]

            def objective(beta):
                z = train_x @ beta
                regularized = beta.copy()
                regularized[0] = 0
                value = (np.logaddexp(0, z) - train_y * z).sum() + (regularized @ regularized) / 2
                gradient = train_x.T @ (expit(z) - train_y) + regularized
                return value, gradient

            model = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
            assert model.success, model.message
            z = x[test] @ model.x
            losses[test, i] = np.logaddexp(0, z) - target[test] * z
    cluster_means = np.array([losses[groups == j].mean(axis=0) for j in range(len(unique))])
    change = np.diff(cluster_means, axis=1).ravel()
    rng = np.random.default_rng(421)
    draws = rng.choice(change, (2000, len(change)), replace=True).mean(axis=1)
    return {"vehicles_with_front_gap": len(data), "clusters": len(change),
            "tail_definition_m": 0.5, "positive_vehicle_fraction": float(target.mean()),
            "without_gap_log_loss": float(cluster_means[:, 0].mean()),
            "with_gap_log_loss": float(cluster_means[:, 1].mean()),
            "delta_log_loss": float(change.mean()), "delta_ci95": np.quantile(draws, [.025, .975]).tolist()}


def plot(result):
    real = result["real"]["groups"]["all"]
    all_arms = result["families"]["geometry"]["0"]
    data = {
        "WOMD reference": real,
        "Official": all_arms["official"]["groups"]["all"]["metrics"],
        "Geometry gate + loss": all_arms["geometry_loss"]["groups"]["all"]["metrics"],
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharey=True)
    panels = (
        ("lateral_offset_m", "Signed lateral offset (m)", (-2, 2)),
        ("footprint_left_extent_m", "Left footprint extent from centerline (m)", (-0.5, 3.5)),
        ("same_polyline_front_gap_m", "Same-polyline front gap (m)", (-5, 35)),
        ("speed_mps", "Vehicle speed (m/s)", (0, 30)),
    )
    for ax, (metric, title, limits) in zip(axes.flat, panels):
        for label, fields in data.items():
            field = fields[metric]
            counts = np.asarray(field["hist_counts"], dtype=float)
            ax.stairs(counts / counts.sum(), field["hist_edges"], label=label, linewidth=1.8)
        ax.set(xlabel=title, xlim=limits)
        ax.grid(alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction per bin")
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("Archived development cohort, 500 scenes per arm")
    fig.savefig(HERE / "distributions.png", dpi=180)


def main():
    with (HERE / "vehicle_observations.csv").open(newline="", encoding="utf-8") as stream:
        data = [r for r in csv.DictReader(stream) if r["arm"] in {"real", "official"}]
    output = {name: interaction_probe(data, name) for name in ("real", "official")}
    (HERE / "interaction_probe.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    panels = []
    table(panels, "分组验证中的间距增量 · 固定前车可配样本",
          ("数据", "车辆", "原始源分组", "基线 log loss", "加间距 log loss", "差", "95% CI"),
          ((arm, r["vehicles_with_front_gap"], r["clusters"], f'{r["without_gap_log_loss"]:.5f}',
            f'{r["with_gap_log_loss"]:.5f}', f'{r["delta_log_loss"]:.5f}',
            f'[{r["delta_ci95"][0]:.5f}, {r["delta_ci95"][1]:.5f}]') for arm, r in output.items()))
    save_html(HERE / "interaction_three_line.html", "中心线交互特征诊断", panels)
    plot(json.loads((HERE / "results.json").read_text(encoding="utf-8")))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
