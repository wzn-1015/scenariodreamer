"""Audit complete crossing pairs, recording-level sign flips and site sensitivity."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from scipy.stats import binomtest

from collision_evaluation import write_json
from crossing_round_report import eligible


def two_sided_sign_flip(differences):
    """Swap method labels jointly within each independent recording."""
    distribution = Counter({0: 1})
    for change in differences:
        if change == 0:
            continue
        step = Counter()
        for current, count in distribution.items():
            step[current - change] += count
            step[current + change] += count
        distribution = step
    observed = abs(sum(differences))
    return sum(count for value, count in distribution.items() if abs(value) >= observed) / sum(distribution.values())


def contact_status(row):
    if eligible(row, 8.0, 0.5):
        return "qualified"
    if not row["target_collision"]:
        return "no_specified_pair_contact"
    if row["first_collision_s"] < 0.5:
        return "contact_before_minimum_time"
    if max(abs(row["ego_contact_from_merge_start_m"]), abs(row["target_contact_from_merge_start_m"])) > 8:
        return "contact_outside_crossing_window"
    if row["target_left_corridor_before_collision"]:
        return "target_departed_before_contact"
    return "other_qualification_condition_failed"


def summarize_pairs(pairs):
    return {"pairs": len(pairs),
            "qualified": [sum(pair[f"{arm}_status"] == "qualified" for pair in pairs)
                          for arm in ("reference", "candidate")],
            "third_party": [sum(pair[f"{arm}_third_party"] for pair in pairs)
                            for arm in ("reference", "candidate")]}


def paired_difference_interval(added, lost, total):
    """Conservative 95% interval for a recording-level paired risk difference."""
    discordant = added + lost
    frequency = binomtest(discordant, total).proportion_ci(0.975, method="exact")
    if not discordant:
        return [-100 * frequency.high, 100 * frequency.high]
    direction = binomtest(added, discordant).proportion_ci(0.975, method="exact")
    corners = [100 * q * (2 * p - 1)
               for q in frequency for p in direction]
    return [min(corners), max(corners)]


def compare(table, cases, keys, reference, candidate, route_flags):
    sites = defaultdict(list)
    recordings = defaultdict(int)
    pairs = []
    for scene, seed in keys:
        case = cases[scene]
        baseline_row = table[scene, seed, reference]
        candidate_row = table[scene, seed, candidate]
        baseline_status = contact_status(baseline_row)
        candidate_status = contact_status(candidate_row)
        change = int(candidate_status == "qualified") - int(baseline_status == "qualified")
        recordings[case["source"]] += change
        pair = {"scene": scene, "seed": seed, "site": case["site"], "delta": change,
                "reference_status": baseline_status, "candidate_status": candidate_status,
                "reference_third_party": baseline_row["unrelated_collision"],
                "candidate_third_party": candidate_row["unrelated_collision"]}
        pairs.append(pair)
        sites[case["site"]].append(pair)
    totals = summarize_pairs(pairs)
    deltas = list(recordings.values())
    site_rates = [sum(p["delta"] for p in group) / len(group) for group in sites.values()]
    result = {**totals, "added": sum(pair["delta"] == 1 for pair in pairs),
            "lost": sum(pair["delta"] == -1 for pair in pairs),
            "recordings_with_nonzero_net_change": sum(delta != 0 for delta in deltas),
            "recording_sign_flip_p_two_sided": two_sided_sign_flip(deltas),
            "equal_site_weight_effect_pp": 100 * sum(site_rates) / len(site_rates),
            "by_site": {site: summarize_pairs(group) for site, group in sites.items()},
            "excluding_one_site": {site: summarize_pairs([pair for pair in pairs if pair["site"] != site])
                                   for site in sites} if len(sites) > 1 else {},
            "changed_pairs": [pair for pair in pairs if pair["delta"]]}
    if len(recordings) == len(pairs):
        third_party_deltas = [int(pair["candidate_third_party"]) - int(pair["reference_third_party"])
                              for pair in pairs]
        result["single_pair_per_recording_ci95_pp"] = {
            "qualified": paired_difference_interval(result["added"], result["lost"], len(pairs)),
            "third_party": paired_difference_interval(third_party_deltas.count(1),
                                                       third_party_deltas.count(-1), len(pairs)),
        }
    if route_flags is not None:
        result["by_recorded_approach_departure_2_4s"] = {
            str(flag).lower(): summarize_pairs([pair for pair in pairs if route_flags[pair["scene"]] == flag])
            for flag in (False, True)}
    return result


def run(cohort, round_dir, spatial_roster=None, *, datasets=None, output=None):
    rows = json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))
    entries = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    cases = {case["scene"]: case for case in entries if case.get("candidate_vehicles")}
    keys = sorted((scene, seed) for scene in cases for seed in plan["seeds"])
    table = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    expected = {(scene, seed, arm) for scene, seed in keys for arm in plan["arms"]}
    if not expected or len(table) != len(rows) or set(table) != expected:
        raise ValueError("Collision rows do not match the full frozen rollout grid")
    route_flags = None
    route_report = cohort / "recorded_route_audit.json"
    if route_report.is_file():
        recorded = json.loads(route_report.read_text(encoding="utf-8"))["rows"]
        route_flags = {row["scene"]: any(row[role]["departure_before_crossing"] for role in ("ego", "target"))
                       for row in recorded}
        if set(route_flags) != set(cases):
            raise ValueError("Recorded route audit does not match the frozen scenes")
    output_name = "crossing_paired_evidence.json"
    scope = {}
    if spatial_roster is not None:
        roster_bytes = spatial_roster.read_bytes()
        roster = json.loads(roster_bytes)
        representatives = [group["representative"] for group in roster["groups"] if group["representative"]]
        chosen_sources = set(representatives)
        if not chosen_sources or len(chosen_sources) != len(representatives):
            raise ValueError("The spatial roster must contain distinct representatives")
        keys = [key for key in keys if cases[key[0]]["source"] in chosen_sources]
        if {cases[scene]["source"] for scene, _ in keys} != chosen_sources:
            raise ValueError("The spatial representatives are missing from the frozen rollout grid")
        output_name = "crossing_paired_spatial_subset.json"
        scope = {"spatial_roster_sha256": hashlib.sha256(roster_bytes).hexdigest(),
                 "spatial_radius_m": roster["radius_m"]}
    if datasets is not None:
        if output is None:
            raise ValueError("A dataset subset requires its own output path")
        available = {case.get("dataset") for case in cases.values()}
        if not datasets or set(datasets) - available:
            raise ValueError("Dataset subset includes an unregistered dataset")
        keys = [key for key in keys if cases[key[0]].get("dataset") in datasets]
        if not keys:
            raise ValueError("No frozen rollouts are in the requested dataset subset")
        scope["datasets"] = sorted(set(datasets))
    candidate = plan["arms"][-1]
    report = {**scope, "candidate": candidate, "recordings": len({cases[scene]["source"] for scene, _ in keys}),
              "outcome": "qualified crossing contact within 8 m on both routes and at least 0.5 s after startup",
              "comparisons": {ref: compare(table, cases, keys, ref, candidate, route_flags)
                              for ref in plan["arms"][:-1]}}
    write_json(output if output is not None else round_dir / output_name, report)
    print(json.dumps({ref: {key: value for key, value in comp.items() if key != "changed_pairs"}
                      for ref, comp in report["comparisons"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--spatial-roster", type=Path, help="Evaluate the frozen geographic representatives")
    parser.add_argument("--datasets", nargs="+", help="Evaluate only these frozen source datasets")
    parser.add_argument("--output", type=Path, help="Required when evaluating a dataset subset")
    args = parser.parse_args()
    run(args.cohort, args.round, args.spatial_roster, datasets=args.datasets, output=args.output)
