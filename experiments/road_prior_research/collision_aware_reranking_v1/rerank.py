"""Evaluate shared-pool selectors and keep window-level comparison records."""

from hashlib import sha256
from itertools import combinations
from collections import Counter
import math
import sys

import numpy as np
from scipy.spatial.distance import jensenshannon
from shapely.geometry import Polygon

from trace import OUT, load, save

METHODS = ("C0", "C1", "D", "C2", "C3", "B", "C4")
EDGES = {
    "vehicle_count": [-.5, 2.5, 5.5, 10.5, 15.5, 20.5, 25.5, 30.5, np.inf],
    "speed": [0, 1, 3, 6, 10, 15, 20, 30, np.inf],
    "heading": [0, .05, .1, .2, .4, .8, 1.1, np.inf],
    "nearest": [0, 2, 4, 6, 10, 15, 25, np.inf],
    "lateral": [-np.inf, -2, -1, -.5, 0, .5, 1, 2, np.inf],
    "centerline": [0, .15, .3, .6, 1, 1.5, 2.5, np.inf],
}


def risk(rows):
    for a, b in combinations(rows, 2):
        v = []
        for r in (a, b):
            v.append(r["speed"] * np.array([math.cos(r["yaw"]), math.sin(r["yaw"])]))
        delta = np.subtract(b["world"], a["world"])
        d = np.linalg.norm(delta)
        if not d:
            continue
        closing = float(np.dot(v[0] - v[1], delta) / d)
        if closing <= 0 or d / closing >= 3 or d > 15:
            continue
        gap = Polygon(a["corners_world"]).distance(Polygon(b["corners_world"]))
        if .05 < gap < 1.5:
            return True
    return False


def get_metrics(m):
    rows = m["rows"]
    usable = [r for r in rows if r["g1"] is not None]
    g = [r for r in rows if r["g0"] is not None]
    stats = {"collision": float(m["collision_scenario"]), "pair_rate": m["collision_pair_rate"],
             "positive_overlap_pairs": m["collision_pair_count"], "possible_pairs": m["possible_pairs"],
             "total_area": m["total_intersection_m2"], "max_area": m["maximum_intersection_m2"],
             "gap": m["minimum_vehicle_gap_m"], "crossing": float(np.mean([r["boundary_crossing"] != "neither" for r in usable])) if usable else None,
             "left": float(np.mean([r["g1"]["left_clearance_m"] for r in usable])) if usable else None,
             "right": float(np.mean([r["g1"]["right_clearance_m"] for r in usable])) if usable else None,
             "boundary_score": float(np.mean([max(0, -r["minimum_boundary_clearance_m"]) for r in usable])) if usable else None,
             "boundary_support": len(usable) / max(1, len(rows)), "supported_n": len(usable), "danger": float(risk(rows)),
             "vehicle_count": m["vehicle_count"]}
    vals = {"vehicle_count": [len(rows)], "speed": [r["speed"] for r in rows],
            "heading": [abs(r["g0"]["heading_error_rad"]) for r in g], "nearest": [r["nearest_neighbor_m"] for r in rows if r["nearest_neighbor_m"] is not None],
            "lateral": [r["g0"]["d_m"] for r in g], "centerline": [r["g0"]["centerline_distance_m"] for r in g]}
    stats["hist"] = {}
    for k, v in vals.items():
        h = np.histogram(v, EDGES[k])[0].astype(float)
        stats["hist"][k] = (h / h.sum()).tolist() if h.sum() else None
    xy = np.asarray([r["model_xy"] for r in rows]).reshape(-1, 2)
    density = np.histogram2d(xy[:, 0], xy[:, 1], np.linspace(-32, 32, 9))[0].ravel()
    stats["occupancy"] = (density / max(1, density.sum())).tolist()
    return stats


def pick(sid, seed, m, weight):
    k = range(len(m))
    random_pick = int.from_bytes(sha256(f"uniform-control|{sid}|{seed}".encode()).digest()[:8], "big") % len(m)
    area = lambda i: m[i]["total_area"]
    hard = lambda i: m[i]["collision"]
    boundary = lambda i: m[i]["boundary_score"]
    support = [x["boundary_support"] for x in m]
    qualified = min(x["supported_n"] for x in m) >= 2 and max(support) - min(support) <= .35
    c3 = min(k, key=lambda i: (hard(i), area(i), i))
    return {"C0": 0, "C1": random_pick, "D": max(k, key=lambda i: (m[i]["gap"] if m[i]["gap"] is not None else -1, -i)),
            "C2": min(k, key=lambda i: (area(i), i)), "C3": c3,
            "B": min(k, key=lambda i: (boundary(i), i)) if qualified else 0,
            "C4": min(k, key=lambda i: (hard(i), area(i) + weight * boundary(i), i)) if qualified else c3}, qualified


def complete_pools(spec, mode):
    meta = spec["selection"]["selected"]
    requested = meta[:8] if mode == "prefix" else meta
    windows = []
    for record in requested:
        sid = record["scenario_id"]
        folder = OUT / "candidate_cache" / sid
        files = [folder / f"{s}.json" for s in spec["seeds"]]
        if not all(p.is_file() for p in files):
            if mode == "interim":
                continue
            raise FileNotFoundError(f"Incomplete pool {sid}")
        observed = get_metrics(load(folder / "observed.json")["matched"])
        draws = [load(p) for p in files]
        assert len({x["condition_sha256"] for x in draws}) == 1 and all(len(x["candidates"]) == spec["K"] for x in draws)
        windows.append({"meta": record, "observed": observed,
                        "draws": [(p["seed"], [get_metrics(c["metrics"]) for c in p["candidates"]]) for p in draws]})
    return windows


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def averages(rows):
    return {k: mean([r[k] for r in rows]) for k in rows[0] if k not in ("hist", "occupancy")}


def histogram(rows, key):
    vals = [r["hist"][key] for r in rows if r["hist"][key] is not None]
    return np.mean(vals, axis=0).tolist() if vals else None


def compare_hist(windows, method):
    result = {}
    for key in EDGES:
        x, y = [], []
        for w in windows:
            a, b = w["observed"]["hist"][key], histogram(w[method], key)
            if a is not None and b is not None and all(histogram(w[m], key) is not None for m in (*METHODS, "pool")):
                x.append(a)
                y.append(b)
        result[key] = {"windows": len(x), "jsd_bits": float(jensenshannon(np.mean(x, axis=0), np.mean(y, axis=0), base=2) ** 2) if x else None}
    return result


def occupancy_diversity(rows):
    return mean([float(np.abs(np.subtract(a["occupancy"], b["occupancy"])).sum() / 2) for a, b in combinations(rows, 2)])


def main(mode):
    spec = load(OUT / "EXPERIMENT_PROTOCOL.json")
    windows = complete_pools(spec, mode)
    if len(windows) < 2:
        raise ValueError("Insufficient complete windows")
    baseline = [{"meta": w["meta"], "C0_by_seed": [c[0] for _, c in w["draws"]]} for w in windows]
    save(OUT / "logs" / f"c0_baseline_{mode}.json", baseline)
    grid = []
    for weight in spec["joint_grid_boundary_weight"]:
        tune = [w for w in windows if w["meta"]["partition"] == "tuning"]
        chosen = [m[pick(w["meta"]["scenario_id"], seed, m, weight)[0]["C4"]]
                  for w in tune for seed, m in w["draws"]]
        control = [m[0] for w in tune for _, m in w["draws"]]
        departure = abs(mean([q["boundary_support"] for q in chosen]) - mean([q["boundary_support"] for q in control]))
        grid.append({"weight": weight, "tuning_windows": len(tune), "scores": averages(chosen),
                     "absolute_support_departure_from_c0": departure})
    winner = min(grid, key=lambda z: (z["scores"]["collision"], z["scores"]["total_area"],
                   z["scores"]["crossing"] if z["scores"]["crossing"] is not None else np.inf,
                   z["absolute_support_departure_from_c0"], z["weight"]))
    reports, failure = [], []
    for w in windows:
        sid = w["meta"]["scenario_id"]
        selections = {k: [] for k in (*METHODS, "pool")}
        choice_rows = []
        for seed, pool in w["draws"]:
            ix, qualified = pick(sid, seed, pool, winner["weight"])
            choice_rows.append({"seed": seed, "indices": ix, "boundary_scoring_available": qualified,
                                "candidate_metrics": [averages([p]) for p in pool]})
            selections["pool"].extend(pool)
            for method in METHODS:
                selections[method].append(pool[ix[method]])
            if any(p["collision"] for p in pool) or not qualified:
                failure.append({"scenario_id": sid, "seed": seed, "choices": ix,
                                "overlapping_candidate_indices": [i for i, p in enumerate(pool) if p["collision"]],
                                "boundary_available": qualified, "retained_candidate_file": f"candidate_cache/{sid}/{seed}.json"})
        reports.append({**w["meta"], "observed": w["observed"], "choices": choice_rows, **selections})
    evals = [w for w in reports if w["partition"] == "development_evaluation"]
    choice_summary = Counter()
    for w in evals:
        for i, entry in enumerate(w["choices"]):
            if not entry["boundary_scoring_available"]:
                continue
            choice_summary["well_supported_pools"] += 1
            pool = w["pool"][i*4:(i+1)*4]
            clear = [p for p in pool if not p["collision"]]
            if len(clear) >= 2 and len({round(p["boundary_score"], 8) for p in clear}) >= 2:
                choice_summary["multiple_collision_free_candidates_with_distinct_boundary_scores"] += 1
            if entry["indices"]["C3"] != entry["indices"]["C4"]:
                choice_summary["joint_changes_collision_only_index"] += 1
                if w["C3"][i]["collision"] == w["C4"][i]["collision"]:
                    choice_summary["joint_switch_without_changing_collision_indicator"] += 1
    summary = {}
    for method in (*METHODS, "pool"):
        flat = [r for w in evals for r in w[method]]
        measured = [averages(w[method]) for w in evals]
        summary[method] = {"window_means": averages(measured),
                           "candidate_count": len(flat), "affected_candidate_count": int(sum(r["collision"] for r in flat)),
                           "positive_overlap_pairs": sum(r["positive_overlap_pairs"] for r in flat),
                           "possible_pairs": sum(r["possible_pairs"] for r in flat),
                           "total_area_median_p95_max": np.quantile([r["total_area"] for r in flat], [.5, .95, 1.]).tolist(),
                           "pooled_hist_jsd_vs_matched_observed": compare_hist(evals, method),
                           "occupancy_variation_across_seeds_or_pool": mean([occupancy_diversity(w[method]) for w in evals]),
                           "static_danger_retention": mean([w[method][i]["danger"] for w in evals for i in range(3)
                                                            if method != "pool" and any(x["danger"] for x in w["pool"][4*i:4*i+4])])}
    compare = [("C3", "C0"), ("C3", "C1"), ("C3", "D"), ("C4", "C3"), ("C4", "B"), ("B", "C0")]
    rng = np.random.default_rng(spec["bootstrap"]["seed"])
    paired = {}
    for a, b in compare:
        paired[f"{a}-{b}"] = {}
        for k in ("collision", "total_area", "max_area", "gap", "crossing", "boundary_support", "left", "right", "danger"):
            paired_seeds = [[x[k] - y[k] for x, y in zip(w[a], w[b])
                             if x[k] is not None and y[k] is not None] for w in evals]
            delta = [float(np.mean(v)) for v in paired_seeds if v]
            ar = np.array(delta)
            boot = ar[rng.integers(len(ar), size=(spec["bootstrap"]["reps"], len(ar)))].mean(axis=1) if len(ar) else []
            paired[f"{a}-{b}"][k] = {"n": len(ar), "paired_seeds": sum(map(len, paired_seeds)), "delta": mean(delta),
                                        "ci95": np.quantile(boot, [.025, .975]).tolist() if len(ar) else None}
    def significant_improvement(comparison, metric):
        ci = paired[comparison][metric]["ci95"]
        return ci is not None and ci[1] < 0

    def preservation(method):
        baseline, compared = summary["C0"], summary[method]
        increases = {k: q["jsd_bits"] - baseline["pooled_hist_jsd_vs_matched_observed"][k]["jsd_bits"]
                     for k, q in compared["pooled_hist_jsd_vs_matched_observed"].items()
                     if q["jsd_bits"] is not None and baseline["pooled_hist_jsd_vs_matched_observed"][k]["jsd_bits"] is not None}
        division = baseline["occupancy_variation_across_seeds_or_pool"]
        relative_loss = None if not division else 1 - compared["occupancy_variation_across_seeds_or_pool"] / division
        return {"jsd_bits_increment": increases, "occupancy_diversity_relative_loss": relative_loss,
                "pass_prespecified_screen": bool(all(x <= .03 for x in increases.values()) and
                                                 (relative_loss is None or relative_loss <= .1))}

    retention = {method: preservation(method) for method in ("C3", "C4")}
    retention["C3"]["paired_superiority"] = {b: {k: significant_improvement(f"C3-{b}", k)
                                                  for k in ("collision", "total_area")} for b in ("C0", "C1", "D")}
    retention["C3"]["retain"] = retention["C3"]["pass_prespecified_screen"] and all(
        status for v in retention["C3"]["paired_superiority"].values() for status in v.values())
    retention["C4"]["paired_superiority"] = {"vs_B_collision": significant_improvement("C4-B", "collision"),
                                             "vs_C3_crossing": significant_improvement("C4-C3", "crossing")}
    retention["C4"]["retain"] = retention["C4"]["pass_prespecified_screen"] and all(
        retention["C4"]["paired_superiority"].values()) and (
        (paired["C4-C3"]["boundary_support"]["delta"] or 0.) >= -.01)
    status = {"mode": mode, "windows": len(windows), "heldout_development_windows": len(evals),
              "candidate_count": len(windows)*12, "grid_scan": grid, "weight": winner["weight"], "methods": summary,
              "boundary_comparable_pools": sum(x["boundary_scoring_available"] for w in evals for x in w["choices"]),
              "eval_pools": 3*len(evals), "failed_or_missing_pools_retained": len(failure),
              "independent_boundary_choice_diagnostics": dict(choice_summary),
              "retention": retention,
              "static_danger_pool_coverage": mean([float(any(p["danger"] for p in w["pool"][4*i:4*i+4])) for w in evals for i in range(3)]),
              "results_by_window": reports}
    save(OUT / ("summary.json" if mode == "full" else f"summary_{mode}.json"), status)
    save(OUT / ("paired_bootstrap.json" if mode == "full" else f"paired_bootstrap_{mode}.json"), paired)
    save(OUT / "failure_cases" / f"index_{mode}.json", failure)


if __name__ == "__main__":
    main(sys.argv[1])
