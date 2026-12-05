"""Plot the historical short-horizon replay effects and fidelity coverage."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np


BASE = "risk_distance_corridor_lookahead"
ARM = "crossing_swept_short_opportunity_guard"
COLORS = ("#0072B2", "#D55E00", "#009E73")
MARKERS = ("o", "s", "D")
ROUNDS = (
    ("Development", "av2_crossing_confirmatory/rounds/swept_short_opportunity_development_seed16"),
    ("Historical transfer", "av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15"),
)
PROSPECTIVE = ("Independent validation",
               "av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19")


def read(path):
    return json.loads(path.read_bytes())


def plot(root, output, *, include_prospective=False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "semibold", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    fig, (outcomes, coverage, speed, yaw) = plt.subplots(1, 4, figsize=(12.8, 3.3),
                                                       gridspec_kw={"width_ratios": [1.25, 1, 1, .75]},
                                                       layout="constrained")
    rounds = (*ROUNDS, PROSPECTIVE) if include_prospective else ROUNDS
    for index, (label, rel) in enumerate(rounds):
        color, marker = COLORS[index], MARKERS[index]
        directory = root / rel
        block = read(directory / "crossing_spatial_dependence.json")
        event = block["comparisons"][BASE]
        for i, key in enumerate(("qualified_contact", "third_party_contact")):
            effect = event[key]
            point = effect["recording_weighted_delta_pp"]
            value = i + (index - (len(rounds) - 1) / 2) * .21
            if effect["spatial_bootstrap95_pp"] is not None:
                lower, upper = effect["spatial_bootstrap95_pp"]
                outcomes.hlines(value, lower, upper, color=color, linewidth=1.4)
            outcomes.plot(point, value, marker, color=color, markersize=5)

        filename = f"motion_censoring_{BASE}_vs_{ARM}"
        raw = read(directory / f"{filename}.json")
        positional = read(directory / f"{filename}_position.json")
        times, matched, event_count = [], [], []
        for details in raw["endpoints"].values():
            times.append(details["seconds"])
            matched.append(details["event_pairs"]["matched"])
            event_count.append(details["event_pairs"]["pairs"])
        percent = 100 * np.asarray(matched) / event_count
        coverage.plot(times, percent, "-", marker=marker, color=color, markersize=4, linewidth=1.5,
                      label=f"{label} (n={block['recordings']})")
        speed.plot([0, 1], [item["endpoints"]["10"]["event_pairs"]["speed_m_s"]["matched_median_error_change"]
                              for item in (raw, positional)],
                   "-", marker=marker, color=color, markersize=5, linewidth=1.5)
        yaw.plot(index, positional["endpoints"]["10"]["event_pairs"]["abs_yaw_rate_rad_s"][
            "matched_median_error_change"], marker, color=color, markersize=5)

    outcomes.axvline(0, color=".45", linestyle="--", linewidth=.8)
    outcomes.set_yticks([0, 1], ["Qualified\ncontact", "Third-party\ncontact"])
    outcomes.set_ylim(1.45, -.45)
    outcomes.set_title("Spatially grouped outcomes", loc="left")
    outcomes.set_xlabel("Paired rate change (percentage points)")
    outcomes.grid(axis="x", alpha=.15)

    coverage.set_title("Comparable pre-contact motion", loc="left")
    coverage.set_xlabel("Time from replay start (s)")
    coverage.set_ylabel("Event pairs still comparable (%)")
    coverage.set_xticks([.5, 1, 1.5, 2.4])
    coverage.set_ylim(0, 107)
    coverage.grid(axis="y", alpha=.15)
    coverage.legend(loc="lower left", fontsize=7.2)

    speed.axhline(0, color=".45", linestyle="--", linewidth=.8)
    speed.set_title("Speed error at 1 s", loc="left")
    speed.set_xticks([0, 1], ["Velocity\nfield", "Position\ndifferences"])
    speed.set_xlim(-.3, 1.3)
    speed.set_ylabel("Median paired error change (m/s)")
    speed.grid(axis="y", alpha=.15)

    yaw.axhline(0, color=".45", linestyle="--", linewidth=.8)
    yaw.set_title("Yaw-rate error at 1 s", loc="left")
    yaw.set_xticks(range(len(rounds)), ["Dev.", "Transfer", "Independent"][:len(rounds)])
    yaw.tick_params(axis="x", labelsize=7)
    yaw.set_ylabel("Median paired error change (rad/s)")
    yaw.set_xlim(-.3, len(rounds) - .7)
    yaw.grid(axis="y", alpha=.15)

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-prospective", action="store_true")
    args = parser.parse_args()
    plot(args.root, args.output, include_prospective=args.include_prospective)
