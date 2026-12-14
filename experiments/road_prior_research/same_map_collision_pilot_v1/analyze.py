"""Aggregate only saved draws, with window-paired bootstrap and retained failures."""

from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import math

import numpy as np

from diagnostics import OUT, PREV, load, official_format, save


def per_window(metrics):
    rows = metrics["rows"]
    selectors = {
        "centerline_distance_m": lambda r: r["g0"]["centerline_distance_m"] if r["g0"] else None,
        "absolute_lateral_offset_m": lambda r: abs(r["g0"]["d_m"]) if r["g0"] else None,
        "absolute_heading_deviation_rad": lambda r: abs(r["g0"]["heading_error_rad"]) if r["g0"] else None,
        "left_clearance_m": lambda r: r["g1"]["left_clearance_m"] if r["g1"] else None,
        "right_clearance_m": lambda r: r["g1"]["right_clearance_m"] if r["g1"] else None,
        "footprint_boundary_clearance_m": lambda r: r["minimum_boundary_clearance_m"],
        "within_strip_area_fraction": lambda r: r["g1"]["inside_visible_lane_strip_fraction"] if r["g1"] else None,
        "nearest_neighbor_m": lambda r: r["nearest_neighbor_m"],
        "nearest_vehicle_footprint_gap_m": lambda r: r["vehicle_footprint_clearance_m"],
        "front_vehicle_gap_m": lambda r: r["front_vehicle_gap_m"],
        "length_m": lambda r: r["length"], "width_m": lambda r: r["width"], "speed_mps": lambda r: r["speed"],
    }
    values = {}
    for key, select in selectors.items():
        v = [x for r in rows if (x := select(r)) is not None]
        values[key] = float(np.mean(v)) if v else None
    values.update({k: metrics[k] for k in
                   ("vehicle_count", "collision_scenario", "collision_pair_rate", "total_intersection_m2",
                    "maximum_intersection_m2", "minimum_vehicle_gap_m", "official_circle_implicated_fraction")})
    supported = sum(r["g1"] is not None for r in rows)
    values["boundary_support_fraction"] = supported / len(rows) if rows else None
    values["crossing_among_supported"] = sum(r["boundary_crossing"] not in (None, "neither") for r in rows) / supported if supported else None
    return values


def reproducibility(archive, rounds):
    replay = rounds[0]
    prior = load(PREV / "smoke_metrics.json")
    old = sorted(prior["generated_rows"], key=lambda r: r["id"])
    new = sorted(replay["metrics"]["rows"], key=lambda r: r["id"])
    keys = ("id", "world", "yaw", "length", "width", "speed", "corners_world", "lane_id", "g0", "g1")
    field_equal = {key: [r[key] for r in old] == [r[key] for r in new] for key in keys}
    same_ids = field_equal["id"]
    coords = np.array([r["world"] for r in old]) if same_ids else None
    max_xy = float(np.max(np.abs(coords - np.asarray([r["world"] for r in new])))) if same_ids else None
    matches = replay["metrics"]["collision_pairs"] == archive["generated"]["collision_pairs"]
    return {"exact_archived_vehicle_fields": field_equal, "max_xy_error_m": max_xy,
            "exact_collision_pairs": matches, "exact_archived_reproducibility": all(field_equal.values()) and matches,
            "normalized_old_tensor_archived": False}


def rates(metrics):
    def total(key):
        return sum(m[key] for m in metrics)
    crossing = Counter()
    for m in metrics:
        crossing.update(m["boundary_crossing"])
    return {
        "scenes": len(metrics), "vehicles": total("vehicle_count"), "vehicle_pairs": total("possible_pairs"),
        "collision_scenes": total("collision_scenario"), "collision_pairs": total("collision_pair_count"),
        "total_intersection_m2": total("total_intersection_m2"),
        "max_pair_intersection_m2": max(m["maximum_intersection_m2"] for m in metrics),
        "official_circle_implicated_vehicles": total("official_circle_implicated_vehicles"),
        "boundary_crossing": dict(crossing),
    }


def paired_bootstrap(observed, generated, spec):
    rng = np.random.default_rng(spec["seed"])
    real = [per_window(x) for x in observed]
    sim = [[per_window(x) for x in outcomes] for outcomes in generated]
    reports = {}
    for key in real[0]:
        values = []
        for i, r in enumerate(real):
            s = [m[key] for m in sim[i]]
            if r[key] is not None and all(x is not None for x in s):
                values.append([r[key], float(np.mean(s))])
        if not values:
            reports[key] = {"paired_windows": 0, "observed_mean": None, "generated_mean": None,
                            "difference": None, "paired_ci95": None}
            continue
        arr = np.asarray(values)
        delta = arr[:, 1] - arr[:, 0]
        sample = delta[rng.integers(len(delta), size=(spec["repeats"], len(delta)))].mean(axis=1)
        reports[key] = {"paired_windows": len(delta), "observed_mean": float(arr[:, 0].mean()),
                        "generated_mean": float(arr[:, 1].mean()), "difference": float(delta.mean()),
                        "paired_ci95": np.quantile(sample, [.025, .975]).tolist()}
    return reports


def analyze():
    spec = load(OUT / "PILOT_PROTOCOL.json")
    archive = load(OUT / "archive_geometry.json")
    anchor = spec["seed_diagnostic"]["scenario_id"]
    base = OUT / "runs" / "seed_recheck" / anchor
    seeds = [load(base / f"{seed}.json") for seed in spec["seed_diagnostic"]["seeds"]]
    repro = reproducibility(archive, seeds)
    observed, all_observed, generated, by_window, failures = [], [], [], [], []
    saved = list(seeds)
    sources = []
    for r in spec["selection"]["selected"]:
        folder = OUT / "runs" / "pilot" / r["scenario_id"]
        actual = load(folder / "observed.json")
        observed.append(actual["same_token_admission"])
        all_observed.append(actual["full_crop"])
        runs = [load(folder / f"{seed}.json") for seed in spec["pilot_seeds"]]
        saved.extend(runs)
        sources.append(actual)
        metrics = [run["metrics"] for run in runs]
        generated.append(metrics)
        by_window.append({**r, "observed_matched": rates([observed[-1]]), "observed_full": rates([all_observed[-1]]),
                          "generated": [{**rates([row]), "seed": run["seed"]} for row, run in zip(metrics, runs)]})

    for base_kind, runs in (("seed_recheck", seeds), ("pilot", saved[len(seeds):])):
        for run in runs:
            metrics = run["metrics"]
            issue = bool(run["invalid_tokens"] or run["unique_decoded_rows"] != run["agent_tokens"]
                         or run["unique_diffusion_latents"] != run["agent_tokens"]
                         or not run["condition_lane_latents_fixed"]
                         or metrics["vehicle_count"] != run["agent_classes"].count(0))
            if issue or metrics["collision_scenario"]:
                failures.append({"kind": base_kind, "scenario_id": run["scenario_id"], "seed": run["seed"],
                                 "source": f"runs/{base_kind}/{run['scenario_id']}/{run['seed']}.json",
                                 "structural_issue": issue, "collision_pairs": metrics["collision_pairs"]})

    sims = [m for draws in generated for m in draws]
    from utils.metrics_helpers import compute_collision_rate
    all_rates = {k: rates(group) for k, group in
                 (("real_matched", observed), ("real_full_crop", all_observed), ("generated", sims))}
    for k, group in (("real_matched", observed), ("real_full_crop", all_observed), ("generated", sims)):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            official = compute_collision_rate([{"vehicles": official_format(m["rows"])} for m in group])
        derived = all_rates[k]["official_circle_implicated_vehicles"] / all_rates[k]["vehicles"]
        if not math.isclose(official, derived, abs_tol=1e-14):
            raise ValueError("Official collision rate mismatch")
        all_rates[k]["official_collision_rate_exact_function"] = official
    adapter = {
        "all_output_latents_unique": all(r["unique_diffusion_latents"] == r["agent_tokens"] for r in saved),
        "all_output_rows_unique": all(r["unique_decoded_rows"] == r["agent_tokens"] for r in saved),
        "all_vehicle_label_counts_match_valid_vehicle_rows": all(r["metrics"]["vehicle_count"] == r["agent_classes"].count(0) for r in saved),
        "total_decoded_tokens_by_class": dict(Counter(c for r in saved for c in r["agent_classes"])),
        "invalid_tokens": sum(len(r["invalid_tokens"]) for r in saved),
        "all_condition_latents_fixed": all(r["condition_lane_latents_fixed"] for r in saved),
        "map_condition_hash_invariant_each_scene": all(len({r["condition_lane_sha256"] for r in saved if r["scenario_id"] == sid}) == 1
                                                     for sid in {r["scenario_id"] for r in saved}),
        "max_inverse_error": max(r["normalization_max_error"] for r in saved),
        "max_observed_input_roundtrip_error": max(r["model_input_roundtrip_error"] for r in sources),
        "max_reconstruction_p95_m": max(r["decoded_road_p95_m"] for r in saved),
        "max_independent_area_error_m2": max(m["max_area_error_m2"] for m in observed + all_observed + sims),
        "max_official_corner_error_m": max(m["max_corner_error_m"] for m in observed + all_observed + sims),
    }
    gate = (len(sims) == 24 and repro["exact_archived_reproducibility"] and
            not any(f["structural_issue"] for f in failures) and adapter["map_condition_hash_invariant_each_scene"])
    summary = {"status": "complete", "extension_gate_passed": gate, "reproducibility": repro, "adapter": adapter,
               "anchor_real": rates([archive["real"]]), "rates": all_rates, "windows": by_window,
               "seed_rechecks": [{**rates([r["metrics"]]), "seed": r["seed"],
                                   "pair_ids": [p["ids"] for p in r["metrics"]["collision_pairs"]]} for r in seeds],
               "draws_with_obb_overlap": sum(f["kind"] == "pilot" for f in failures), "failure_count": len(failures)}
    save(OUT / "summary.json", summary)
    save(OUT / "paired_bootstrap.json", {"design": spec["bootstrap"], "primary": paired_bootstrap(observed, generated, spec["bootstrap"]),
                                        "full_crop_sensitivity": paired_bootstrap(all_observed, generated, spec["bootstrap"])})
    save(OUT / "failure_cases" / "index.json", failures)
    for f in failures:
        sample = load(OUT / f["source"])
        save(OUT / "failure_cases" / f"{f['scenario_id']}_{f['seed']}.json", {**f, "retained_result": sample})


if __name__ == "__main__":
    analyze()
