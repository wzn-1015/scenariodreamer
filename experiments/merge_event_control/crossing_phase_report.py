"""Compare unshifted and equal-budget phase rankings on the same crossing grid."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import METRICS
from collision_evaluation import write_json
from crossing_round_report import summarize
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from initial_phase_audit import COLUMNS
from merge_proxy_audit import footprint_distance
from reference_motion_audit import shard_ci


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(cohort, baseline, root, references, candidate):
    folders = {"unshifted": baseline, **{arm: root / arm / "rounds" / baseline.name
                                       for arm in (*references, candidate)}}
    cases = {case["scene"]: case for case in read(cohort / "cohort_testing.json")["scenes"]}
    rows, motion = [], {}
    for arm, folder in folders.items():
        for row in read(folder / "collision_rows.json"):
            if row["arm"] == "original":
                rows.append({**row, "arm": arm})
        motion[arm] = {(row["scene"], row["seed"]): row for row in read(folder / "matched_real_motion.json")["rows"]}
    events = {str(delay): summarize(rows, list(folders), cases, 8.0, delay) for delay in (0, 0.5, 1.0)}
    quality = {}
    for window in ("15", "24"):
        quality[window] = {}
        treatment = motion[candidate]
        for comparator in ("unshifted", *references):
            differences, sources = [], []
            for key, row in treatment.items():
                a, b = row["windows"][window], motion[comparator][key]["windows"][window]
                if a["original"] is None or b["original"] is None:
                    continue
                differences.append(np.abs(np.asarray(a["original"]) - a["real"])
                                   - np.abs(np.asarray(b["original"]) - b["real"]))
                sources.append(row["source"])
            result = {"pairs": len(differences)}
            if differences:
                values = np.stack(differences)
                bounds = shard_ci(values, sources, statistic=np.median)
                result["absolute_motion_error"] = {
                    metric: {"delta": float(delta), "ci95": ci}
                    for metric, delta, ci in zip(METRICS, np.median(values, axis=0), bounds)}
            quality[window][comparator] = result
    write_json(root / "phase_comparisons.json", {"events": events, "matched_motion": quality})
    print(json.dumps(events["0.5"]["counts"], indent=2))


def observed_windows(cohort, variants, source):
    folders = {"unshifted": cohort, **{arm: variants / arm for arm in ("phase_eta", "phase_footprint")}}
    manifests = {name: {case["scene"]: case for case in read(path / "cohort_testing.json")["scenes"]}
                 for name, path in folders.items()}
    rows = []
    for scene, base in manifests["unshifted"].items():
        tracks = pd.read_csv(source / "recorded_trackfiles" / base["site"] / base["recording"])
        selected = [tracks.loc[tracks["track_id"].eq(int(track))].set_index("timestamp_ms")
                    for track in base["observed_track_ids"]]
        with (cohort / "maps" / scene).open("rb") as handle:
            crossing = make_merge(pickle.load(handle), base)
        for mode, cases in manifests.items():
            case = cases[scene]
            starts = (case["timestamp_ms"], case.get("target_timestamp_ms", case["timestamp_ms"]))
            states = [track.reindex(tick + 100 * np.arange(25))[COLUMNS].to_numpy(dtype=float)
                      for track, tick in zip(selected, starts)]
            valid = np.ones(25, dtype=bool)
            for path, positions in zip((crossing.ego_path, crossing.actor_path), states):
                station, offset, alignment = path.project(positions)
                valid &= ((np.abs(station + GATE_OFFSET) <= 8) & (offset <= CORRIDOR) & (alignment >= 0.68)
                          & np.isfinite(positions).all(axis=1))
            gap = float(footprint_distance(states[0][valid], states[1][valid]).min()) if valid.any() else None
            rows.append({"scene": scene, "arm": mode, "phase_ms": case.get("phase_ms", 0), "clearance_m": gap})
    summary = {}
    for mode in folders:
        observed = [row["clearance_m"] for row in rows if row["arm"] == mode and row["clearance_m"] is not None]
        summary[mode] = {"recorded_crossing_zone": len(observed), "within_1m": sum(gap <= 1 for gap in observed)}
    write_json(variants / "observed_phase_windows.json", {"counts": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline-round", type=Path)
    mode.add_argument("--observed-source", type=Path)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--references", nargs="+", default=["phase_eta"])
    parser.add_argument("--candidate", default="phase_footprint")
    args = parser.parse_args()
    if args.observed_source:
        observed_windows(args.cohort, args.variants, args.observed_source)
    else:
        run(args.cohort, args.baseline_round, args.variants, args.references, args.candidate)
