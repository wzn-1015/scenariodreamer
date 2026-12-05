"""Compute planning power for positive effects under the paired exact test."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from collision_evaluation import write_json


def rejection_threshold(discordant, alpha):
    """Smallest gain count with a positive direction and two-sided exact p below alpha."""
    tail = binom.ppf(alpha / 2, discordant, 0.5)
    max_lost = np.where(binom.cdf(tail, discordant, 0.5) < alpha / 2, tail, tail - 1)
    return discordant - max_lost


def positive_power(n, discordance_probability, conditional_rejection):
    discordant = np.arange(n + 1)
    mass = binom.pmf(discordant, n, discordance_probability)
    return float(mass @ conditional_rejection[:n + 1])


def calculate(observed, sizes, *, alpha=0.05, target_power=0.8, search_limit=1600):
    if not 0 < observed < 0.96 or min(sizes) < 1 or max(sizes) > search_limit:
        raise ValueError("Require a positive observed gain and sample sizes within the search limit")
    discordant = np.arange(search_limit + 1)
    threshold = rejection_threshold(discordant, alpha)
    scenarios = []
    for net_gain in (observed, 0.05, 0.10, 0.15):
        for loss in (0.0, 0.01, 0.02):
            gain = net_gain + loss
            probability = gain + loss
            conditional = binom.sf(threshold - 1, discordant, gain / probability)
            selected = next((n for n in range(1, search_limit + 1)
                             if positive_power(n, probability, conditional) >= target_power), None)
            scenarios.append({"net_gain_pp": 100 * net_gain, "gain_probability": gain, "loss_probability": loss,
                              "power_by_recordings": {str(n): positive_power(n, probability, conditional)
                                                      for n in sorted(set(sizes))},
                              "first_recording_count_at_target_power": selected})
    all_gain_rejections = np.flatnonzero(threshold <= discordant)
    return {"alpha_two_sided": alpha, "target_power": target_power,
            "search_limit_recordings": search_limit,
            "minimum_discordant_all_gains": int(all_gain_rejections[0]) if len(all_gain_rejections) else None,
            "assumptions": "IID paired recordings and fixed gain/loss probabilities; positive rejection only.",
            "scenarios": scenarios}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root
    evidence = root / "av2_crossing_confirmatory" / "rounds" / "seed16" / "crossing_paired_evidence.json"
    paired = json.loads(evidence.read_text(encoding="utf-8"))["comparisons"]["risk_distance"]
    reserve = root / "av2_crossing_reserve"
    geographic = json.loads((reserve / "geographic_overlap_audit.json").read_text(encoding="utf-8"))
    roster = json.loads((reserve / "cohort_testing.json").read_text(encoding="utf-8"))
    reserve_n = len(roster["scenes"])
    novel_n = reserve_n - geographic["radius_sensitivity"]["50"]["reserve_near_previous_count"]
    observed = (paired["added"] - paired["lost"]) / paired["pairs"]
    result = calculate(observed, [12, novel_n, reserve_n, paired["pairs"], 121, 200, 300])
    output = reserve / "paired_power_sensitivity.json"
    write_json(output, result)
    print(output, flush=True)
