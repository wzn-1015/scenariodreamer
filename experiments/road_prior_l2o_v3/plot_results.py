"""Render exact validation curves and test metrics from completed JSON records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parent
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    baseline_val = json.loads((folder / "baseline_validation.json").read_text())
    colors = {"control": "#3875ad", "constant": "#b28535", "learned": "#24917b"}
    labels = {"control": "Fine-tuned L2O", "constant": "Constant prior", "learned": "Learned road prior"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for arm in colors:
        history = json.loads((folder / f"{arm}_seed0/history.json").read_text())
        steps = [0] + [x["step"] for x in history]
        selection = [baseline_val["selection_loss"]] + [x["validation"]["selection_loss"] for x in history]
        position = [baseline_val["vehicle_position_mae_m"]] + [x["validation"]["vehicle_position_mae_m"] for x in history]
        axes[0, 0].plot(steps, selection, color=colors[arm], label=labels[arm])
        axes[0, 1].plot(steps, position, color=colors[arm], label=labels[arm])
        if arm != "control":
            for block in range(2):
                gamma = [0] + [x["gamma"][block] for x in history]
                axes[1, 0].plot(steps, gamma, color=colors[arm], linestyle="-" if block == 0 else "--",
                                label=f"{labels[arm]}, block {block + 1}")
    axes[0, 0].axhline(baseline_val["selection_loss"], color="black", linestyle=":", label="Pretrained")
    axes[0, 1].axhline(baseline_val["vehicle_position_mae_m"], color="black", linestyle=":", label="Pretrained")
    axes[0, 0].set(title="Validation objective (seed 0)", xlabel="Optimizer step", ylabel="Normalized agent L1 + type CE")
    axes[0, 1].set(title="Validation vehicle position (seed 0)", xlabel="Optimizer step", ylabel="Mean Euclidean error (m)")
    axes[1, 0].set(title="Learned modulation strength (seed 0)", xlabel="Optimizer step", ylabel="gamma")
    position_row = next(row for row in data["comparison"] if row["metric"] == "vehicle_position_mae_m")
    names = ["Pretrained", "Fine-tuned", "Constant", "Road prior"]
    values = [position_row["baseline"]] + [position_row[a + "_mean"] for a in colors]
    errors = [0] + [position_row[a + "_std"] for a in colors]
    seed_count = len({r["seed"] for r in data["runs"]})
    error_options = {"yerr": errors, "capsize": 4} if seed_count > 1 else {}
    bars = axes[1, 1].bar(names, values, color=["#777777"] + list(colors.values()), width=0.65, **error_options)
    for bar, value in zip(bars, values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, value + max(values)*0.025, f"{value:.4f}", ha="center", va="bottom")
    axes[1, 1].set(title="Held-out test vehicle position", ylabel="Mean Euclidean error (m)", ylim=(0, max(values) * 1.23))
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    for ax in axes.flat[:3]:
        ax.legend(fontsize=8, frameon=False)
    seed_count = len({r["seed"] for r in data["runs"]})
    fig.suptitle(f"Identity-preserving road-prior screening | {seed_count} seed(s) | reconstruction only", fontsize=13)
    output = folder / "training_and_test.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
