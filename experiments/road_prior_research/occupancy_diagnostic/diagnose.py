"""Compute static geometry on archived development scenes with independent reference sampling."""

from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np
from scipy.special import rel_entr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports"))
from audit_history import EXP, ROOT, read, save_html, table


HERE = Path(__file__).resolve().parent
FAMILIES = ("geometry", "vehicle_residual", "scalar_matched", "posterior", "latent_calibration")
BINS = {
    "centerline_m": (0, 6, 0.10),
    "lateral_offset_m": (-6, 6, 0.10),
    "heading_deviation_deg": (-180, 180, 5),
    "footprint_left_extent_m": (-6, 6, 0.10),
    "footprint_right_extent_m": (-6, 6, 0.10),
    "length_m": (0, 20, 0.25),
    "width_m": (0, 5, 0.10),
    "speed_mps": (0, 40, 1),
    "nearest_vehicle_m": (0, 40, 1),
    "same_polyline_front_gap_m": (-10, 50, 1),
    "nearest_vehicle_lateral_center_delta_m": (0, 30, 0.5),
}


@lru_cache(maxsize=4)
def load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def observed(raw):
    vehicles = np.asarray(raw["agent_states"], dtype=float)[raw["agent_types"].argmax(-1) == 0]
    n = len(vehicles)
    good = np.isfinite(vehicles).all(axis=1)
    box = good & (vehicles[:, 5] > 0) & (vehicles[:, 6] > 0)
    heading_ok = good & (np.linalg.norm(vehicles[:, 3:5], axis=1) > 1e-6)
    xy, speed, length, width = vehicles[:, :2], vehicles[:, 2], vehicles[:, 5], vehicles[:, 6]
    heading = np.arctan2(vehicles[:, 4], vehicles[:, 3])
    lanes = np.asarray(raw["road_points"], dtype=float)
    start, delta = lanes[:, :-1], np.diff(lanes, axis=1)
    seglen = np.linalg.norm(delta, axis=2)
    lane_idx, seg_idx = np.where(np.isfinite(start).all(-1) & np.isfinite(seglen) & (seglen > 1e-6))
    metrics = {key: np.full(n, np.nan) for key in BINS}
    metrics["length_m"][box], metrics["width_m"][box] = length[box], width[box]
    metrics["speed_mps"][good] = speed[good]
    nearest_id = np.full(n, -1)
    distance = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    distance[~good, :] = distance[:, ~good] = np.inf
    np.fill_diagonal(distance, np.inf)
    if good.sum() >= 2:
        nearest_id[good] = distance[good].argmin(axis=1)
        metrics["nearest_vehicle_m"][good] = distance[good].min(axis=1)

    labels = set()
    if len(lanes):
        edges = raw["road_connection_types"].argmax(-1).reshape(len(lanes), len(lanes))
        labels.add("lateral_connection" if np.isin(edges, [3, 4]).any() else "no_lateral_connection")
        if (np.sum(edges == 1, axis=1) >= 2).any() or (np.sum(edges == 2, axis=1) >= 2).any():
            labels.add("branch_or_merge")
        else:
            labels.add("no_branch_or_merge")
    if not good.any() or not len(lane_idx):
        return metrics, labels, n, int((~box | ~heading_ok).sum()), not len(lane_idx)

    pts = xy[good]
    starts = start[lane_idx, seg_idx]
    lengths = seglen[lane_idx, seg_idx]
    tangent = delta[lane_idx, seg_idx] / lengths[:, None]
    vector = pts[:, None] - starts
    along = np.clip(np.einsum("nsi,si->ns", vector, tangent), 0, lengths)
    residual = vector - along[:, :, None] * tangent
    squared = np.einsum("nsi,nsi->ns", residual, residual)
    rid = np.arange(len(pts))
    seg = squared.argmin(axis=1)
    direction = tangent[seg]
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    signed = (residual[rid, seg] * normal).sum(axis=1)
    metrics["centerline_m"][good] = np.sqrt(squared[rid, seg])
    metrics["lateral_offset_m"][good] = signed
    yaw = heading[good]
    deviation = (yaw - np.arctan2(direction[:, 1], direction[:, 0]) + np.pi) % (2 * np.pi) - np.pi
    metrics["heading_deviation_deg"][good & heading_ok] = np.degrees(deviation[heading_ok[good]])
    valid_box = (box & heading_ok)[good]
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    side = np.column_stack((-forward[:, 1], forward[:, 0]))
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    corners = (pts[:, None] + forward[:, None] * length[good, None, None] / 2 * signs[None, :, 0, None]
               + side[:, None] * width[good, None, None] / 2 * signs[None, :, 1, None])
    corner_lateral = np.einsum("nci,ni->nc", corners - pts[:, None], normal) + signed[:, None]
    metrics["footprint_left_extent_m"][box & heading_ok] = corner_lateral[valid_box].max(axis=1)
    metrics["footprint_right_extent_m"][box & heading_ok] = -corner_lateral[valid_box].min(axis=1)
    ids = np.flatnonzero(good)
    has_neighbor = nearest_id[ids] >= 0
    neighbor_vec = xy[nearest_id[ids[has_neighbor]]] - pts[has_neighbor]
    metrics["nearest_vehicle_lateral_center_delta_m"][ids[has_neighbor]] = np.abs(
        np.einsum("ni,ni->n", neighbor_vec, normal[has_neighbor]))

    chainage = np.pad(np.cumsum(np.nan_to_num(seglen, nan=0, posinf=0, neginf=0), axis=1),
                      ((0, 0), (1, 0)))
    s = chainage[lane_idx[seg], seg_idx[seg]] + along[rid, seg]
    compatible = valid_box & (np.abs(deviation) <= np.pi / 4) & (np.abs(signed) <= 1.5)
    for i in np.flatnonzero(compatible):
        lead = np.flatnonzero(compatible & (lane_idx[seg] == lane_idx[seg[i]]) & (s > s[i]))
        if len(lead):
            j = lead[s[lead].argmin()]
            half_spans = np.abs(np.cos(deviation[[i, j]])) * length[ids[[i, j]]] / 2
            half_spans += np.abs(np.sin(deviation[[i, j]])) * width[ids[[i, j]]] / 2
            metrics["same_polyline_front_gap_m"][ids[i]] = s[j] - s[i] - half_spans.sum()
    return metrics, labels, n, int((~box | ~heading_ok).sum()), False


def cluster(name):
    # Group all augmented times and route samples from the same original WOMD record.
    match = re.fullmatch(r"(.+\.tfrecord-\d+-of-\d+_\d+)_\d+_\d+\.pkl", name)
    if match is None:
        raise ValueError(f"Unrecognized reference key {name}")
    return match[1]


def summarize(rows, indices, key, draws, cluster_ids):
    lo, hi, step = BINS[key]
    edges = np.linspace(lo, hi, round((hi - lo) / step) + 1)
    arrays = [rows[i][0][key] for i in indices]
    finite = [arr[np.isfinite(arr)] for arr in arrays]
    values = np.concatenate(finite)
    if not len(values):
        return None
    groups, inverse = np.unique([cluster_ids[i] for i in indices], return_inverse=True)
    hist = np.zeros((len(groups), len(edges) - 1))
    for group, array in zip(inverse, finite):
        hist[group] += np.histogram(np.clip(array, lo, hi), edges)[0]
    summed = hist.sum(0)
    rng = np.random.default_rng(20261212)
    # Different stream for the independent reference side. Generated variants share draws.
    if str(groups[0]).startswith(("testing.", "validation.")):
        rng = np.random.default_rng(20261213)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    samples = weights @ hist
    tot = samples.sum(1, keepdims=True)
    probabilities = np.divide(samples, tot, out=np.full_like(samples, np.nan), where=tot > 0)
    base_stats = {
        "scenes": len(indices), "clusters": len(groups), "with_observations": sum(bool(len(a)) for a in finite),
        "count": len(values), "mean": float(values.mean()), "std": float(values.std()),
        "quantiles_05_50_95": np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
        "underflow": int((values < lo).sum()), "overflow": int((values > hi).sum()),
        "hist_edges": edges.tolist(), "hist_counts": summed.astype(int).tolist(),
    }
    return base_stats, summed / summed.sum(), probabilities


def distribution(p, q, step):
    midpoint = (p + q) / 2
    jsd = (rel_entr(p, midpoint).sum(axis=-1) + rel_entr(q, midpoint).sum(axis=-1)) / 2
    w1 = np.abs(np.cumsum(p - q, axis=-1)).sum(axis=-1) * step
    return jsd, w1


def main():
    result = {"families": {}, "unavailable": {
        name: "requires typed boundaries or a validated drivable-area polygon in the same map frame"
        for name in ("clearance_left", "clearance_right", "clearance_min", "footprint_boundary_violation",
                     "drivable_area_occupancy", "G1", "G2", "G3")},
        "bootstrap_draws": 1000, "histogram_units": "JSD in nats; binned W1 in metric units"}
    anchor = EXP / "road_prior_geometry/static_seed0"
    references = read(anchor / "reference_manifest.json")
    ref_ids = [cluster(name) for name in references]
    rows_real = [observed(load(ROOT / "scenario_dreamer_ae_preprocess_waymo/test" / f)) for f in references]
    ref_fields = Counter()
    for f in references:
        ref_fields.update(load(ROOT / "scenario_dreamer_ae_preprocess_waymo/test" / f).keys())
    result["reference_field_scene_counts"] = dict(ref_fields)
    result["source_evidence"] = {}
    unique_rows = {"real": rows_real}
    identifiers = {"real": references}
    ref_cache = {}
    groups = ("all", "lateral_connection", "no_lateral_connection", "branch_or_merge", "no_branch_or_merge")
    table_rows = []
    for group in groups:
        indices = [i for i, row in enumerate(rows_real) if group == "all" or group in row[1]]
        for metric in BINS:
            ref_cache[group, metric] = summarize(rows_real, indices, metric, 1000, ref_ids)
    for family in FAMILIES:
        result["families"][family] = {}
        for seed in range(3):
            path = EXP / f"road_prior_{family}" / f"static_seed{seed}"
            manifest_file = path / "scene_manifest.json"
            manifest = read(manifest_file)
            assert read(path / "reference_manifest.json") == references
            assert manifest["sources"] == read(anchor / "scene_manifest.json")["sources"]
            names = [item["scene"] for item in manifest["sources"]]
            generated = {}
            result["source_evidence"][f"{family}/{seed}"] = {
                "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
                "sources": len(names), "rejections": manifest["rejected_candidates"],
                "candidates": manifest["candidate_scenes_generated"],
                "trailing_eligible_unused": manifest["trailing_eligible_unused"],
            }
            for item in manifest["sources"]:
                data = load(path / "paired_batches" / item["batch"])
                for arm, scenes in data["arms"].items():
                    generated.setdefault(arm, []).append(observed(scenes[item["scene"]]))
            per_seed = {}
            for arm, rows in generated.items():
                label = f"{family}.{seed}.{arm}"
                if arm == "official" and "official" in unique_rows:
                    for old, new in zip(unique_rows["official"], rows):
                        assert (old[1:] == new[1:] and all(np.array_equal(old[0][k], new[0][k], equal_nan=True)
                                                          for k in BINS))
                    per_seed[arm] = {"same_as": "official"}
                    continue
                unique_rows["official" if arm == "official" else label] = rows
                identifiers["official" if arm == "official" else label] = names
                entry = {"scenes": len(rows), "vehicles": sum(r[2] for r in rows),
                         "invalid_box_or_heading": sum(r[3] for r in rows),
                         "empty_scenes": sum(r[2] == 0 for r in rows), "no_usable_map": sum(r[4] for r in rows),
                         "groups": {}}
                for group in groups:
                    indices = [i for i, row in enumerate(rows) if group == "all" or group in row[1]]
                    gm = entry["groups"][group] = {"scenes": len(indices), "metrics": {}}
                    for metric, (_, _, step) in BINS.items():
                        gen = summarize(rows, indices, metric, 1000, names)
                        ref = ref_cache[group, metric]
                        if gen is None or ref is None:
                            gm["metrics"][metric] = None
                            continue
                        stats, p, pb = gen
                        _, q, qb = ref
                        js, w1 = distribution(p, q, step)
                        jb, wb = distribution(pb, qb, step)
                        stats.update(jsd=float(js), w1_binned=float(w1),
                                     jsd_ci95=np.nanquantile(jb, [.025, .975]).tolist(),
                                     w1_binned_ci95=np.nanquantile(wb, [.025, .975]).tolist())
                        gm["metrics"][metric] = stats
                        if seed == 0:
                            table_rows.append((arm, family, group, metric, stats["count"], ref[0]["count"],
                                               f"{js:.4f}", f"{w1:.4f}",
                                               " / ".join(f"{i:.3f}" for i in stats["quantiles_05_50_95"]),
                                               " / ".join(f"{i:.3f}" for i in ref[0]["quantiles_05_50_95"])))
                per_seed[arm] = entry
            result["families"][family][str(seed)] = per_seed
            print(f"{family} seed {seed}: {len(names)} scenes in {len(generated)} arms", flush=True)
    result["real"] = {
        "scenes": len(rows_real), "source_clusters": len(set(ref_ids)), "vehicles": sum(r[2] for r in rows_real),
        "invalid_box_or_heading": sum(r[3] for r in rows_real), "empty_scenes": sum(r[2] == 0 for r in rows_real),
        "no_usable_map": sum(r[4] for r in rows_real),
        "groups": {g: {m: val[0] if val else None
                       for (gg, m), val in ref_cache.items() if g == gg} for g in groups},
    }
    with (HERE / "vehicle_observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "source", "vehicle_index", "topology", *BINS))
        for arm, rows in unique_rows.items():
            for source, (metrics, labels, n, _, _) in zip(identifiers[arm], rows):
                for i in range(n):
                    writer.writerow((arm, source, i, "|".join(sorted(labels)),
                                     *(metrics[k][i] if np.isfinite(metrics[k][i]) else "" for k in BINS)))
    result["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    panels = []
    table(panels, "种子 0 的分布及拓扑分组",
          ("方法", "实验", "组", "指标", "生成 n", "真实 n", "JSD", "分箱 W₁", "生成 P05/50/95", "真实 P05/50/95"),
          table_rows)
    save_html(HERE / "three_line_table.html", "道路几何开发诊断", panels)


if __name__ == "__main__":
    main()
