"""Screen disjoint public AV2 validation slices without reading rollout outcomes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from uuid import UUID

import numpy as np
from scipy.sparse.csgraph import connected_components

from av2_matched_sim import load_scene
from av2_recorded_crossings import LEAD_FRAMES, recorded_pairs
from av2_validation_download import save
from collision_evaluation import HERE, write_json
from prepare_av2_crossing_rollouts import prepare


def load(path):
    return json.loads(path.read_bytes())


def completed_scene(cache, scene):
    directory = cache / scene
    return all((directory / name).is_file() for name in
               (f"log_map_archive_{scene}.json", f"scenario_{scene}.parquet"))


def geographic_audit(previous, current):
    previous = [row for row in previous if "crossing_xy" in row]
    if not current or not previous:
        return {}
    old = np.asarray([row["crossing_xy"] for row in previous], float)
    new = np.asarray([row["crossing_xy"] for row in current], float)
    cities = [row["site"] for row in current]
    ref_distance = np.linalg.norm(new[:, None] - old[None, :], axis=-1)
    ref_distance[~np.equal.outer(cities, [row["site"] for row in previous])] = np.inf
    distance = np.linalg.norm(new[:, None] - new[None, :], axis=-1)
    distance[~np.equal.outer(cities, cities)] = np.inf
    summary = {}
    for radius in (25, 50, 100):
        _, components = connected_components(distance <= radius, directed=False)
        summary[radius] = {"new_recordings": len(current), "within_radius_of_earlier_crossing": int(
            (ref_distance.min(axis=1) <= radius).sum()), "spatial_groups": len(set(components)),
            "largest_group": int(np.bincount(components).max())}
    return summary


def prior_selected_recordings(evidence):
    previous_manifests = sorted(HERE.glob("av2_*/cohort_testing.json"))
    previous_manifests.extend(path for path in HERE.glob("av2_crossing_capacity_extension/chunk*/evaluation/cohort_testing.json")
                              if path.parent != evidence / "evaluation")
    return [case for path in previous_manifests for case in load(path)["scenes"]]


def check_disjoint(ids, previous):
    overlap = set(ids) & {case["source"] for case in previous}
    if overlap:
        raise ValueError(f"New source slice overlaps {len(overlap)} previously selected recordings")


def run(cache, evidence, dataset):
    ids = load(evidence / "av2_validation_ids.json")
    if not ids or ids != sorted(set(ids)) or any(str(UUID(scene)) != scene for scene in ids):
        raise ValueError("Expected sorted, unique AV2 scenario IDs")
    check_disjoint(ids, prior_selected_recordings(evidence))
    output = evidence / "screened_pairs.json"
    partial = evidence / "scan_progress.json"
    rows, screened = [], set()
    if partial.exists():
        state = load(partial)
        rows, screened = state["rows"], set(state["scanned"])
        if sorted(screened) != state["scanned"] or not screened.issubset(ids):
            raise ValueError("Saved scan progress does not match the frozen roster")
        if any(row["scene"] not in screened for row in rows):
            raise ValueError("Saved candidates refer to unprocessed recordings")

    def checkpoint(*, report=True):
        save(partial, json.dumps({"scanned": sorted(screened), "rows": rows}).encode("utf-8"))
        if report:
            print(f"Screened {len(screened)}/{len(ids)}; {len({row['scene'] for row in rows})} candidate recordings",
                  flush=True)

    deadline = time.monotonic() + 300
    pending = [scene for scene in ids if scene not in screened]
    while pending:
        unavailable = []
        before = len(screened)
        for scene in pending:
            if not completed_scene(cache, scene):
                unavailable.append(scene)
                continue
            rows.extend(recorded_pairs(scene, *load_scene(cache, scene)))
            screened.add(scene)
            if len(screened) % 64 == 0 or len(screened) == len(ids):
                checkpoint()
        if len(screened) > before:
            deadline = time.monotonic() + 300
            if unavailable and len(screened) % 64 != 0:
                checkpoint(report=False)
        elif time.monotonic() >= deadline:
            raise TimeoutError(f"Waiting for {len(unavailable)} finalized downloads starting with {unavailable[0]}")
        else:
            time.sleep(2)
        pending = unavailable
    hashes_path = evidence / "av2_validation_hashes.json"
    deadline = time.monotonic() + 60
    while not hashes_path.is_file() and time.monotonic() < deadline:
        time.sleep(1)
    hashes = load(hashes_path)
    if set(hashes) != set(ids):
        raise ValueError("Download hash roster differs from the frozen validation slice")
    for scene, files in hashes.items():
        for filename, digest in files.items():
            if hashlib.sha256((cache / scene / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Cached input changed: {scene}/{filename}")
    previous = prior_selected_recordings(evidence)
    check_disjoint(ids, previous)
    write_json(output, {"scanned": ids, "lead_frames": LEAD_FRAMES,
                        "rows": sorted(rows, key=lambda row: row["scene"])})
    finished = evidence / "evaluation"
    prepare(cache, [output], finished, 8, dataset=dataset)
    accepted = load(finished / "cohort_testing.json")["scenes"]
    summary = {"scanned_recordings": len(ids), "eligible_recordings": len(accepted),
               "accepted_by_city": dict(Counter(case["site"] for case in accepted)),
               "scan_overlap": 0, "geography": geographic_audit(previous, accepted),
               "input_manifest_sha256": hashlib.sha256((evidence / "av2_validation_ids.json").read_bytes()).hexdigest(),
               "download_hashes_sha256": hashlib.sha256(hashes_path.read_bytes()).hexdigest()}
    write_json(evidence / "capacity_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    run(args.cache.resolve(), args.evidence.resolve(), args.dataset)
