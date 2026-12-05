"""Plot every externally observed replay pair with a qualified collision."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    report = json.loads(source.read_bytes())
    selected = sorted((row for row in report["rows"] if any(row["qualified"])),
                      key=lambda row: (row["scene"], row["seed"]))
    if not selected:
        raise ValueError("No replay pair contains a qualified collision")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 240})
    height = 2 * ((len(selected) + 1) // 2) + .65
    figure, axes = plt.subplots((len(selected) + 1) // 2, 2, figsize=(7.2, height),
                               sharex=True, sharey=True, squeeze=False, layout="constrained")
    series = [("recorded_speed_m_s", "Recorded", "#24262B", "-"),
              ("reference_speed_m_s", "Planar + route filter", "#0072B2", "--"),
              ("candidate_speed_m_s", "Gated ETA + route filter", "#BC4D20", "-")]
    for axis, row in zip(axes.flat, selected):
        seconds = np.arange(row["frames"]) * report["dt_s"]
        for field, label, color, style in series:
            axis.plot(seconds, row[field], label=label, color=color, linestyle=style, linewidth=1.4,
                      zorder=4 if field == "reference_speed_m_s" else 3)
        axis.set_title(f"{row['scene'].removeprefix('DR_USA_Intersection_')} · seed {row['seed']}", loc="left")
        axis.grid(axis="y", color="#EBECF0", linewidth=.6)
    peak_speed = max(max(row[field]) for row in selected if row["frames"] for field, *_ in series)
    last_sample = max(row["frames"] - 1 for row in selected) * report["dt_s"]
    axes[0, 0].set_ylim(0, 1.06 * peak_speed)
    axes[0, 0].set_xlim(0, 1.02 * last_sample)
    for axis in list(axes.flat)[len(selected):]:
        axis.set_visible(False)
    figure.supxlabel("Time from initial state (s)")
    figure.supylabel("Target speed (m/s)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside upper center", ncols=3, frameon=False)
    for suffix in (".pdf", ".png"):
        figure.savefig(output.with_suffix(suffix))
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
