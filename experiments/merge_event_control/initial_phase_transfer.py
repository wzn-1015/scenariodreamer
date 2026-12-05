"""Materialize and compare fixed-budget recorded phase choices for closed-loop testing."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from collision_evaluation import write_json
from av2_motion_fidelity import METRICS
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from initial_phase_audit import COLUMNS
from merge_proxy_audit import footprint_distance
from summarize_motion_transfer import STATS, contrast, summarize


MODES = ("random_phase", "road_phase")
ETA = "eta_phase"


def prepare(cohort, source, output, seed, modes=MODES, clearance_screen=False):
    original = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    audit_file = "initial_phase_clearance_audit.json" if clearance_screen else "initial_phase_audit.json"
    audit = json.loads((cohort / audit_file).read_text(encoding="utf-8"))
    rows = {row["scene"]: row for row in audit["rows"] if "options" in row}
    records = {}
    variants = {method: [] for method in modes}
    for case in original["scenes"]:
        scene = case["scene"]
        if scene not in rows:
            continue
        with (cohort / "maps" / scene).open("rb") as handle:
            snapshot = pickle.load(handle)
        key = (case["site"], case["recording"])
        if key not in records:
            records[key] = pd.read_csv(source / "recorded_trackfiles" / key[0] / key[1])
        tracks = records[key]
        actor = case["candidate_vehicles"][0]["actor_index"]
        track_id = case["observed_track_ids"][1]
        target = tracks.loc[tracks["track_id"].astype(str).eq(str(track_id))].set_index("timestamp_ms")
        row = rows[scene]
        options = row["half_second_clear_options"] if clearance_screen else row["options"]
        eligible = [option for option in options if np.isfinite(
            target.reindex(case["timestamp_ms"] + option["offset_ms"] + 100 * np.arange(25))[COLUMNS]
            .to_numpy(dtype=float)).all()]
        if not eligible:
            continue
        stable_seed = int.from_bytes(hashlib.sha256(f"{seed}:{scene}".encode()).digest()[:8], "big")
        rng = np.random.default_rng(stable_seed)
        selected = {"random_phase": eligible[rng.integers(len(eligible))]}
        for method, field in (("road_phase", "road_distance_m"), (ETA, "gate_eta_gap_s")):
            selected[method] = min(eligible, key=lambda option: (option[field], abs(option["offset_ms"]),
                                                                option["offset_ms"]))
        for mode in modes:
            selection = selected[mode]
            offset = selection["offset_ms"]
            tick = case["timestamp_ms"] + offset
            adjusted = dict(snapshot)
            adjusted["agents"] = snapshot["agents"].copy()
            adjusted["agents"][actor, 0, :7] = target.loc[tick, COLUMNS].to_numpy(dtype=float)
            destination = output / mode / "maps" / scene
            destination.parent.mkdir(exist_ok=True, parents=True)
            payload = pickle.dumps(adjusted)
            if destination.exists() and destination.read_bytes() != payload:
                raise ValueError(f"Frozen phase snapshot changed for {scene}")
            destination.write_bytes(payload)
            variants[mode].append({**case, "target_timestamp_ms": tick, "phase_ms": offset,
                                   "phase_candidates": len(eligible), "seed_scene": scene})
    for mode, cases in variants.items():
        manifest = {**original, "scenes": cases, "condition": mode, "matched_seed": seed}
        if clearance_screen:
            manifest["initial_clearance_horizon_s"] = 0.5
        filename = output / mode / "cohort_testing.json"
        if filename.exists() and json.loads(filename.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Frozen phase candidate cohort changed for {mode}")
        write_json(filename, manifest)
        print(mode, len(cases), flush=True)


def evaluate(original_round, output, tag, include_eta=False):
    modes = (*MODES, ETA) if include_eta else MODES
    files = {"unshifted": original_round, **{mode: output / mode / "rounds" / tag for mode in modes}}
    datasets = {name: json.loads((folder / "fixed_windows_audit.json").read_text(encoding="utf-8"))["rows"]
                for name, folder in files.items()}
    indexed = {}
    for name, rows in datasets.items():
        lookup = {(row["scene"], row["seed"]): row for row in rows}
        if len(lookup) != len(rows):
            raise ValueError(f"Duplicate replay key in {name}")
        indexed[name] = lookup
    selected = indexed["road_phase"].keys()
    if any(selected != indexed[mode].keys() for mode in modes) or not selected <= indexed["unshifted"].keys():
        raise ValueError("Phase comparisons have mismatched replay keys")
    rows = []
    for scene, seed in sorted(selected):
        matched = {name: data[scene, seed] for name, data in indexed.items()}
        rows.append({"scene": scene, "seed": seed, "shard": matched["unshifted"]["shard"],
                     "outcomes": {name: value["outcomes"]["original"] for name, value in matched.items()}})
    refs = [method for method in files if method != "road_phase"]
    results = {reference: summarize({"interaction": contrast(rows, reference, "road_phase")})
               for reference in refs}
    counts = {name: {key: sum(row["outcomes"][name][key] for row in rows) for key in STATS}
              for name in files}
    reaction_windows = {}
    for delay in (0.5, 1.0):
        selected_events = []
        for row in rows:
            modified = {
                name: {**event, "qualified_merge_collision": (
                    event["qualified_merge_collision"] and event["first_collision_s"] >= delay)}
                for name, event in row["outcomes"].items()
            }
            selected_events.append({**row, "outcomes": modified})
        reaction_windows[str(delay)] = {
            "counts": {name: sum(row["outcomes"][name]["qualified_merge_collision"] for row in selected_events)
                       for name in files},
            "ci95_against_reference_pp": {
                ref: summarize({"interaction": contrast(selected_events, ref, "road_phase")})["pooled"]["per_scene"]
                ["qualified_merge_collision"] for ref in refs
            },
        }
    motions = {
        name: {(row["scene"], row["seed"]): row["windows"] for row in json.loads(
            (folder / "matched_real_motion.json").read_text(encoding="utf-8"))["rows"]}
        for name, folder in files.items()
    }
    motion_comparisons = {}
    for steps in ("15", "24"):
        blocks = defaultdict(list)
        for scene, seed in selected:
            windows = {name: data[Path(scene).stem, seed][steps] for name, data in motions.items()}
            if all(window["original"] is not None for window in windows.values()):
                delta = [np.abs(np.array(window["original"]) - window["real"]) for window in windows.values()]
                blocks[indexed["unshifted"][scene, seed]["shard"]].append(delta)
        if not blocks:
            motion_comparisons[steps] = {"recordings": 0, "scene_seed_pairs": 0}
            continue
        values = np.stack([np.mean(block, axis=0) for block in blocks.values()])
        rng = np.random.default_rng(47)
        samples = rng.integers(0, len(values), (10_000, len(values)))
        effects = {}
        names = list(files)
        for ref in refs:
            change = values[:, names.index("road_phase")] - values[:, names.index(ref)]
            ci = np.quantile(np.median(change[samples], axis=1), [.025, .975], axis=0).T
            effects[ref] = {key: {"median_paired_delta": float(value), "ci95": limits.tolist()}
                            for key, value, limits in zip(METRICS, np.median(change, axis=0), ci)}
        motion_comparisons[steps] = {"recordings": len(blocks), "scene_seed_pairs": sum(map(len, blocks.values())),
                                     "absolute_error_comparisons": effects}
    report = {"pairs": len(rows), "counts": counts, "comparisons": results, "rows": rows,
              "matched_motion_comparisons": motion_comparisons, "reaction_window_sensitivity": reaction_windows}
    filename = "phase_transfer_with_eta.json" if include_eta else "phase_transfer_results.json"
    write_json(output / filename, report)
    print(json.dumps({"pairs": len(rows), "counts": counts}, indent=2), flush=True)


def aligned_observations(cohort, source, output, include_eta=False):
    modes = (*MODES, ETA) if include_eta else MODES
    folders = {"unshifted": cohort, **{mode: output / mode for mode in modes}}
    manifests = {name: {case["scene"]: case for case in json.loads(
        (path / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]} for name, path in folders.items()}
    pairs = set.intersection(*(set(manifest) for manifest in manifests.values()))
    records = {}
    rows = {name: [] for name in folders}
    for scene in sorted(pairs):
        original = manifests["unshifted"][scene]
        with (cohort / "maps" / scene).open("rb") as handle:
            merge = make_merge(pickle.load(handle), original)
        key = (original["site"], original["recording"])
        if key not in records:
            raw = pd.read_csv(source / "recorded_trackfiles" / key[0] / key[1])
            records[key] = {str(vehicle): frame.set_index("timestamp_ms") for vehicle, frame in raw.groupby("track_id")}
        for name, cases in manifests.items():
            case = cases[scene]
            starts = (case["timestamp_ms"], case.get("target_timestamp_ms", case["timestamp_ms"]))
            states = [records[key][str(vehicle)].reindex(tick + 100 * np.arange(25))[COLUMNS].to_numpy(dtype=float)
                      for vehicle, tick in zip(case["observed_track_ids"], starts)]
            in_zone = np.ones(25, dtype=bool)
            for route, values in zip((merge.ego_path, merge.actor_path), states):
                station, offset, heading = route.project(values)
                progress = station + GATE_OFFSET
                in_zone &= ((progress >= -10) & (progress <= 15) & (offset <= CORRIDOR) & (heading >= 0.68)
                            & np.isfinite(values).all(axis=1))
            closest = float(footprint_distance(states[0][in_zone], states[1][in_zone]).min()) if in_zone.any() else None
            rows[name].append({"scene": scene, "source": case["source"], "joint_frames": int(in_zone.sum()),
                               "closest_m": closest})
    summary = {name: {"scenes": len(values), "joint_zone": sum(row["joint_frames"] > 0 for row in values),
                      "within_1m": sum(row["closest_m"] is not None and row["closest_m"] <= 1 for row in values)}
               for name, values in rows.items()}
    filename = "observed_trajectory_alignment_with_eta.json" if include_eta else "observed_trajectory_alignment.json"
    write_json(output / filename, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--original-round", type=Path)
    parser.add_argument("--observed-only", action="store_true")
    parser.add_argument("--include-eta", action="store_true")
    parser.add_argument("--clearance-screen", action="store_true")
    args = parser.parse_args()
    if args.observed_only:
        aligned_observations(args.cohort, args.source, args.output, args.include_eta)
    elif args.original_round is None:
        prepare(args.cohort, args.source, args.output, args.seed, (ETA,) if args.include_eta else MODES,
                args.clearance_screen)
    else:
        evaluate(args.original_round, args.output, f"seed{args.seed}", args.include_eta)
