"""Create the relative endpoint error and matched gain figure."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def error_change(label, summary, color):
    result = summary["comparisons"]["centerline_cv_minus_planar_cv"]
    return label + f" ({summary['scenes']})", result["delta_m"], result["shard_ci95_m"], color


def gain_change(label, result, color):
    return label + f" ({result['observed']})", result["sim_gain_minus_real_gain_m"], result["scene_ci95_m"], color


def forest(ax, label, xlabel, rows, extent):
    ax.set_title(label, loc="left", weight="semibold", pad=12)
    ax.axvline(0, color="#697680", linewidth=1, linestyle=(0, (3, 3)))
    for y, (_, estimate, bounds, color) in enumerate(rows):
        ax.errorbar(estimate, y, xerr=[[estimate - bounds[0]], [bounds[1] - estimate]],
                    fmt="o", markersize=5, color=color, linewidth=1.35, capsize=2.8, zorder=3)
    ax.set_yticks(range(len(rows)), [entry[0] for entry in rows])
    ax.set_xlim(extent)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E1E6E9", linewidth=0.65)
    ax.tick_params(axis="y", length=0, pad=8)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#AEB9C0")


def extended_range(rows, default):
    return (
        min(default[0], *(limits[0] - 0.5 for _, _, limits, _ in rows)),
        max(default[1], *(limits[1] + 0.5 for _, _, limits, _ in rows)),
    )


def plot(folder, output):
    blue, amber, teal = "#25598A", "#A95918", "#007C72"
    idm = read(folder, "holdout_idm.json")["results"][-1]["summary"]
    rl = read(folder, "holdout_rl.json")["results"][-1]["summary"]
    av2 = read(folder, "av2_validation.json")["metrics"]["2.4"]
    extended = read(folder, "av2_route_support.json")["combined"]
    matched = folder / "matched_sim_validation"
    initial = read(matched, "summary.json")
    planar = read(matched, "seed_replication_planar.json")["new_seeds_complete"]
    turn_rate = read(matched, "seed_replication_turn_rate.json")["new_seeds_complete"]
    navigation = read(folder / "navigation_anchor_sensitivity", "summary.json")["alternative_vs_recorded"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.labelcolor": "#25323B",
                         "text.color": "#172832", "xtick.color": "#25323B", "ytick.color": "#25323B"})
    unmatched = [
        error_change("WOMD simulation, IDM", idm, blue),
        error_change("WOMD simulation, GPUDrive", rl, blue),
        error_change("AV2 recordings", av2, amber),
        error_change("AV2 with extended map support", extended, amber),
    ]
    matched_rows = [
        gain_change("Planar, seed 0", initial, blue),
        gain_change("Planar, seeds 1–2", planar, blue),
        gain_change("Turn rate, seeds 1–2", turn_rate, teal),
        gain_change("Planar, alternative navigation", navigation, amber),
    ]
    confirm = folder / "confirmation"
    if (confirm / "matched_turn_rate.json").is_file():
        unmatched.append(error_change("New AV2 recordings", read(confirm, "av2_confirmation.json")["metrics"]["2.4"], amber))
        unmatched.append(error_change("New AV2 with extended map", read(confirm, "route_support.json")["combined"], amber))
        new_planar = read(confirm, "matched_planar.json")["all_seeds_complete"]
        new_turn_rate = read(confirm, "matched_turn_rate.json")["all_seeds_complete"]
        matched_rows.extend([gain_change("New AV2, planar", new_planar, blue),
                             gain_change("New AV2, turn rate", new_turn_rate, teal)])
    height = 3.15 + 0.33 * (max(len(unmatched), len(matched_rows)) - 4)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, height), layout="constrained")
    forest(axes[0], "A  Unmatched cohorts", "Centerline error minus planar error (m)",
           unmatched, extended_range(unmatched, (-8.7, 3.0)))
    forest(axes[1], "B  Same AV2 maps and initial states", "Centerline gain in simulation minus recordings (m)",
           matched_rows, extended_range(matched_rows, (-1.8, 7.0)))
    fig.get_layout_engine().set(w_pad=0.13, wspace=0.12)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results_dir, args.output)
