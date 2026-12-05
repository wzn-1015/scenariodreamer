"""Check recording separation and geographic sensitivity within AV2 city frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from collision_evaluation import write_json
from crossing_round_report import eligible
from reference_motion_audit import shard_ci


COHORTS = ("av2_crossing_observed_cohort", "av2_crossing_confirmatory", "av2_crossing_reserve")
RADII_M = (25.0, 50.0, 100.0)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root):
    cohort_slices, records = {}, []
    for name in COHORTS:
        cases = load(root / name / "cohort_testing.json")["scenes"]
        cohort_slices[name] = slice(len(records), len(records) + len(cases))
        records.extend(cases)
    all_ids = [row["source"] for row in records]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Crossing studies must use nonoverlapping source recordings")
    cities = [row["site"] for row in records]
    positions = np.asarray([row["crossing_xy"] for row in records], dtype=float)
    if positions.shape != (len(records), 2) or not np.isfinite(positions).all():
        raise ValueError("Every recording must have a finite two-dimensional crossing")
    distance = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    distance[~np.equal.outer(cities, cities)] = np.inf
    reserve = cohort_slices[COHORTS[2]]
    previous = slice(0, reserve.start)
    nearest = np.min(distance[reserve, previous], axis=1)
    first, confirm = (cohort_slices[name] for name in COHORTS[:2])
    nearest_confirm = np.min(distance[confirm, first], axis=1)
    round_dir = root / COHORTS[1] / "rounds/seed16"
    rows = load(round_dir / "collision_rows.json")
    contact = {(row["scene"], row["arm"]): eligible(row, 8, 0.5) for row in rows}
    candidate = "risk_distance_corridor_lookahead"
    confirm_scenes = [case["scene"] for case in records[confirm]]
    sensitivity = {}
    for radius in RADII_M:
        _, global_groups = connected_components(distance <= radius, directed=False)
        by_cohort = {}
        for name, selected in cohort_slices.items():
            _, local_groups = connected_components(distance[selected, selected] <= radius, directed=False)
            sizes = np.bincount(local_groups)
            by_cohort[name] = {"recordings": len(local_groups), "geographic_groups": len(sizes),
                               "max_group_recordings": int(sizes.max())}
        groups = global_groups[confirm]
        contrasts = {}
        for baseline in ("original", "risk_distance", "crossing_eta"):
            delta = 100 * np.asarray([[int(contact[scene, candidate]) - int(contact[scene, baseline])]
                                     for scene in confirm_scenes])
            contrasts[baseline] = {"paired_recording_delta_pp": float(delta.mean()),
                                   "interval_pp": shard_ci(delta, groups, statistic=np.mean)[0]}
        sensitivity[str(int(radius))] = {
            "cohorts": by_cohort,
            "reserve_near_previous_count": int((nearest <= radius).sum()),
            "confirmation_near_first_av2_count": int((nearest_confirm <= radius).sum()),
            "reserve_group_overlaps_with_previous_count": int(np.isin(global_groups[reserve],
                                                                      global_groups[previous]).sum()),
            "confirmation_group_bootstrap": contrasts,
        }
    return {
        "distance": "Euclidean distance between crossing centers within each AV2 city frame",
        "grouping": "Connected components at each distance threshold, including transitive links",
        "radius_sensitivity": sensitivity,
        "reserve_nearest_previous_m": [{"scene": row["scene"], "city": row["site"],
                                        "nearest_previous_m": float(value) if np.isfinite(value) else None}
                                       for row, value in zip(records[reserve], nearest, strict=True)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = summarize(args.root)
    write_json(args.root / COHORTS[2] / "geographic_overlap_audit.json", result)
    print(json.dumps(result["radius_sensitivity"], indent=2), flush=True)
