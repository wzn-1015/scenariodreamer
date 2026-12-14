"""Plot descriptive paired-cohort comparisons using the common motion subset."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from bounded_audit import F, load


def main():
    summary = {row["arm"]: row for row in load(F / "summary.json")["summary"]}
    motion = load(F / "motion.json")["same_window"]
    styles = {
        "native": ("CtRL-Sim", "#526173", "o"),
        "long": ("Fixed braking + guard", "#956229", "s"),
        "extend": ("Extended braking + guard", "#ba802e", "s"),
        "bounded_fixed": ("Fixed reference, bounded tilt", "#7775a1", "D"),
        "bounded_adaptive": ("Adaptive reference, bounded tilt", "#007e83", "D"),
        "mass_gated_adaptive": ("Adaptive tilt + prior-mass gate", "#375cad", "^"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(9.7, 4.4), sharex=True)
    for arm, (label, color, marker) in styles.items():
        x = motion["results"][arm]["acc"]["jsd"]
        row = summary[arm]
        for ax, key in zip(axes, ("low_ttc", "event_yield")):
            ax.scatter(x, 100 * row[key] / row["n"], color=color, marker=marker,
                       label=label, s=70, zorder=3, edgecolor="white", linewidth=.6)
    for ax, label in zip(axes, ("Target TTC ≤ 1.5 s (%)", "E1 rate (%)")):
        ax.set_ylabel(label)
        ax.set_xlabel("Lead acceleration JSD (bits) ↓")
        ax.set_ylim(-3, 67)
        ax.grid(True, alpha=.2, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=2, loc="lower center", frameon=False, fontsize=9)
    figure.suptitle(f"Closed-loop stress tests on 35 development windows · {len(motion['matches'])} matched motion references",
                    x=.07, y=.99, ha="left", fontsize=11)
    figure.tight_layout(rect=(0, .15, 1, .93))
    figure.savefig(F / "tradeoff.pdf", bbox_inches="tight")
    figure.savefig(F / "tradeoff.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
