"""Plot the completed single-seed IDM crossing cohorts without pooling them."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crossing_paired_evidence import paired_difference_interval


COHORTS = [
    ("AV2 · initial", "av2_crossing_observed_cohort/rounds/planar_guard_seed15"),
    ("AV2 · confirmation", "av2_crossing_confirmatory/rounds/seed16"),
    ("INTERACTION · roundabout", "interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14"),
]
BASELINES = [
    ("original", "Original CtRL-Sim", "#264653", "s", -0.15),
    ("risk_distance", "Planar distance", "#AC4500", "o", 0.15),
]


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8-sig"))


def draw(destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.1), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.23, top=0.79, wspace=0.16)
    labels = []
    for index, (label, relative_path) in enumerate(COHORTS):
        directory = ROOT / relative_path
        paired = load(directory, "crossing_paired_evidence.json")
        corridor = load(directory, "crossing_corridor_audit.json")
        candidate = "risk_distance_corridor_lookahead"
        if paired["candidate"] != candidate or corridor["candidate"] != candidate:
            raise ValueError(f"Incompatible candidate in {directory}")
        count = paired["recordings"]
        labels.append(f"{label}\n$n$ = {count}")
        for arm, _, color, marker, offset in BASELINES:
            comparison = paired["comparisons"][arm]
            if comparison["pairs"] != count:
                raise ValueError("Expected exactly one pair per recording")
            added, lost = comparison["added"], comparison["lost"]
            risk_diff = 100 * (added - lost) / count
            event_ci = paired_difference_interval(added, lost, count)
            departures = corridor["matched_prefix"][arm]
            for axis, estimate, (low, high) in (
                (axes[0], risk_diff, event_ci),
                (axes[1], departures["effect_pp"], departures["ci95_pp"]),
            ):
                y = index + offset
                axis.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]],
                              fmt=marker, color=color, markersize=5.0, capsize=2.5,
                              linewidth=1.4, capthick=1, zorder=3)
    for axis, title, xlim in zip(axes, ("Qualified contact", "Pre-contact route departure"),
                                 [(-20, 47), (-58, 19)], strict=True):
        axis.set_title(title, pad=8)
        axis.set_xlim(*xlim)
        axis.grid(axis="x", color="#e0e4e7", linewidth=0.65)
        axis.axvline(0, color="#4b5054", linewidth=0.9, linestyle=(0, (3, 3)))
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_color("#bec6cd")
        axis.tick_params(axis="y", length=0, pad=7)
        axis.tick_params(axis="x", length=3, color="#75818a")
    axes[0].set_ylim(len(labels) - 0.46, -0.54)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8.7)
    legend = [Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.4, label=name)
              for _, name, c, m, _ in BASELINES]
    fig.legend(handles=legend, title="Reference method", title_fontsize=8.5, fontsize=8.5,
               loc="upper center", bbox_to_anchor=(0.595, 1.0), ncol=2, frameon=False,
               handlelength=1.8, columnspacing=1.5)
    fig.text(0.61, 0.105, "Planar distance with corridor filtering minus reference (percentage points)",
             ha="center", fontsize=8.5)
    fig.text(0.61, 0.038, "95% intervals · exact conservative (left), recording bootstrap (right)",
             ha="center", fontsize=8, color="#3e4851")
    destination.mkdir(parents=True, exist_ok=True)
    stem = destination / "crossing_paired_effects"
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    draw(parser.parse_args().output)
