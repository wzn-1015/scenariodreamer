"""Compare complete numerical traces and reaggregate the archived 24 draws."""

from itertools import combinations
from pathlib import Path
from hashlib import sha256
import math

import numpy as np

from trace import OUT, PILOT, load, save


def records(root):
    return sorted(root.glob("*/*.json"))


def verdict(metrics):
    return {"ids": [r["id"] for r in metrics["rows"]],
            "lanes": [r["lane_id"] for r in metrics["rows"]],
            "crossing": [r["boundary_crossing"] for r in metrics["rows"]],
            "collision_pairs": [r["ids"] for r in metrics["collision_pairs"]],
            "collision_scenario": metrics["collision_scenario"]}


def compare(name_a, name_b):
    pa, pb = (OUT / "logs" / n for n in (name_a, name_b))
    a, b = (load(p.with_suffix(".json")) for p in (pa, pb))
    changed = {}
    with np.load(pa.with_suffix(".npz")) as x, np.load(pb.with_suffix(".npz")) as y:
        assert x.files == y.files
        for k in x.files:
            if np.array_equal(x[k], y[k]):
                continue
            if x[k].shape != y[k].shape:
                changed[k] = {"shapes": [list(x[k].shape), list(y[k].shape)]}
                continue
            u, v = x[k].astype("float64"), y[k].astype("float64")
            error = np.abs(u - v)
            changed[k] = {"max_absolute": float(error.max()), "mean_absolute": float(error.mean()),
                          "relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(u), 1e-12))}
    fields = set(verdict(a["metrics"])) | set(verdict(b["metrics"]))
    diff = [k for k in sorted(fields) if verdict(a["metrics"])[k] != verdict(b["metrics"])[k]]
    xy = changed.get("13_world_xy", {}).get("max_absolute", 0.)
    geometry = ["14_obb_corners", "13_world_xy"]
    return {"runs": [name_a, name_b], "same_process": a["settings"]["pid"] == b["settings"]["pid"],
            "first_difference": next(iter(changed), None), "changed": changed, "decision_differences": diff,
            "world_xy_max_delta_m": xy, "geometry_shape_mismatch": any("shapes" in changed.get(k, {}) for k in geometry),
            "total_intersection_area_delta_m2": b["metrics"]["total_intersection_m2"] - a["metrics"]["total_intersection_m2"]}


def historical():
    paths = sorted(PILOT.glob("runs/*/*/*.json"))
    draws = [p for p in paths if p.stem.isdigit()]
    assert len(draws) == 27
    manifest = []
    for path in paths:
        r = load(path)
        if path in draws:
            assert r["status"] == "decoded" and len(r["normalized_decoder_rows"]) == len(r["decoder_rows"])
        manifest.append({"path": path.relative_to(PILOT).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()})
    spec = load(PILOT / "PILOT_PROTOCOL.json")
    archive = load(PILOT / "archive_geometry.json")
    selected = [r for r in archive["generated"]["rows"] if r["id"] in (5, 7, 14, 16)]
    windows, area, totals = [], [], []
    for r in spec["selection"]["selected"]:
        folder = PILOT / "runs/pilot" / r["scenario_id"]
        truth = load(folder / "observed.json")
        m = [load(folder / f"{s}.json")["metrics"] for s in spec["pilot_seeds"]]

        def rate(x):
            d = x["boundary_crossing"]
            crossed = sum(d.get(k, 0) for k in ("left", "right", "both"))
            n = d.get("neither", 0) + crossed
            return {"affected_scenario": bool(crossed) if n else None, "supported": n, "crossed": crossed,
                    "vehicle_rate": crossed / n if n else None}
        ws = []
        for s, x in zip(spec["pilot_seeds"], m):
            area.extend(p["area_geos_m2"] for p in x["collision_pairs"])
            totals.append(x["total_intersection_m2"])
            ws.append({"seed": s, "collision": x["collision_scenario"], "pairs": x["collision_pair_count"],
                       "sum_m2": x["total_intersection_m2"], "largest_pair_m2": x["maximum_intersection_m2"],
                       "crossing": rate(x)})
        sums = [x["sum_m2"] for x in ws]
        windows.append({"scenario_id": r["scenario_id"], "ordinal": r["record_index"], "seeds": ws,
                        "max_sum_m2": max(sums), "mean_sum_m2": float(np.mean(sums)),
                        "largest_pair_m2": max(x["largest_pair_m2"] for x in ws),
                        "observed_admitted": rate(truth["same_token_admission"]), "observed_full": rate(truth["full_crop"])})
    save(OUT / "logs" / "historical_audit.json", {"source_records": manifest, "archived_overlap_vehicles": selected,
         "windows": windows, "windows_ever_colliding": sum(w["max_sum_m2"] > 0 for w in windows),
         "sum_across_24_draws_m2": sum(totals), "max_draw_total_m2": max(totals), "max_pair_m2": max(area),
         "draw_total_median_p95_m2": np.quantile(totals, [.5, .95]).tolist(),
         "positive_pair_median_p95_m2": np.quantile(area, [.5, .95]).tolist(),
         "observed_crossing_scenarios": sum(w["observed_admitted"]["affected_scenario"] is True for w in windows),
         "observed_full_crossing_scenarios": sum(w["observed_full"]["affected_scenario"] is True for w in windows),
         "generated_crossing_draws": sum(x["crossing"]["affected_scenario"] is True for w in windows for x in w["seeds"]),
         "generated_draws_with_crossing_support": sum(x["crossing"]["affected_scenario"] is not None for w in windows for x in w["seeds"]),
         "generated_crossing_windows": sum(any(x["crossing"]["affected_scenario"] is True for x in w["seeds"]) for w in windows)})


def gate():
    names = ["native_a1", "native_a2", "native_b1", "det_a1", "det_a2", "det_b1"]
    comparisons = [compare(a, b) for a, b in combinations(names, 2)]
    original = load(PILOT.parent / "same_map_pipeline_v1" / "smoke_metrics.json")
    prior = load(PILOT / "archive_geometry.json")["generated"]
    reference = np.asarray([r["world"] for r in original["generated_rows"]])
    archived = {}
    for n in names:
        current = load(OUT / "logs" / f"{n}.json")["metrics"]
        archived[n] = {"same_decisions": verdict(current) == verdict(prior),
                       "xy_max_m": float(np.abs(np.asarray([r["world"] for r in current["rows"]]) - reference).max()),
                       "area_diff_m2": current["total_intersection_m2"] - prior["total_intersection_m2"]}
    passed = all(c["world_xy_max_delta_m"] <= 1e-4 and not c["geometry_shape_mismatch"] and not c["decision_differences"]
                 for c in comparisons) and all(v["same_decisions"] and v["xy_max_m"] <= 1e-4 for v in archived.values())
    save(OUT / "logs" / "trace_comparison.json", {"passed_numeric_gate": passed, "comparisons": comparisons, "archived": archived})


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "historical":
        historical()
    else:
        gate()
