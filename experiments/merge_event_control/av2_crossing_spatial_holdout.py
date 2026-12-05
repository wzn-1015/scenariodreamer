"""Register geographic holdout units from frozen source-disjoint AV2 chunks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from collision_evaluation import HERE, write_json


def read_cases(paths, recorded_hashes):
    rows = []
    for path in paths:
        content = path.read_bytes()
        recorded_hashes[path.relative_to(HERE).as_posix()] = hashlib.sha256(content).hexdigest()
        rows.extend(json.loads(content)["scenes"])
    return rows


def partition(manifests, output, radius, *, prior_manifests=()):
    hashes = {}
    prior_paths = sorted(set(HERE.glob("av2_*/cohort_testing.json")) | set(prior_manifests))
    previous = read_cases(prior_paths, hashes)
    fresh = sorted(read_cases(manifests, hashes), key=lambda row: row["source"])
    old_sources = {row["source"] for row in previous}
    sources = {row["source"] for row in fresh}
    if not fresh or len(sources) != len(fresh) or old_sources & sources:
        raise ValueError("Expected a source-disjoint pool with one scene per recording")
    located_previous = [row for row in previous if row.get("site") and "crossing_xy" in row]
    groups = []
    for city in sorted({row["site"] for row in fresh}):
        city_rows = [row for row in fresh if row["site"] == city]
        xy = np.asarray([row["crossing_xy"] for row in city_rows], dtype=float)
        old_xy = np.asarray([row["crossing_xy"] for row in located_previous if row["site"] == city], dtype=float)
        adjacency = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) <= radius
        _, labels = connected_components(adjacency, directed=False)
        if len(old_xy):
            near_previous = (np.linalg.norm(xy[:, None] - old_xy[None, :], axis=-1) <= radius).any(axis=1)
        else:
            near_previous = np.zeros(len(xy), dtype=bool)
        for label in np.unique(labels):
            mask = labels == label
            members = [row["source"] for row, keep in zip(city_rows, mask, strict=True) if keep]
            touches_previous = bool(near_previous[mask].any())
            groups.append({"city": city, "recordings": members, "touches_prior_crossing": touches_previous,
                           "representative": None if touches_previous else members[0]})
    result = {"radius_m": radius, "candidate_recordings": len(fresh), "spatial_groups": len(groups),
              "previous_missing_crossing_locations": len(old_sources - {row["source"] for row in located_previous}),
              "separated_representatives": sum(group["representative"] is not None for group in groups),
              "representatives_by_city": dict(Counter(group["city"] for group in groups if group["representative"])),
              "input_sha256": hashes, "groups": groups}
    if output.exists() and json.loads(output.read_bytes()) != result:
        raise ValueError(f"Spatial roster differs from existing registration: {output}")
    if not output.exists():
        write_json(output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"groups", "input_sha256"}}))


def assemble_cohort(manifests, destination):
    entries = []
    hashes = {}
    payloads = {}
    for manifest in manifests:
        prepared = json.loads(manifest.read_bytes())
        if prepared.get("minimum_downstream_m") != 8 or prepared.get("measured_vehicle_dimensions") is not False:
            raise ValueError(f"Unexpected eligibility or vehicle dimensions in {manifest}")
        for row in prepared["scenes"]:
            name = row["scene"]
            if name != f"{row['source']}.pkl" or Path(name).name != name or name in payloads:
                raise ValueError(f"Unexpected or repeated map name: {name}")
            snapshot = manifest.parent / "maps" / name
            payload = snapshot.read_bytes()
            hashes[name] = hashlib.sha256(payload).hexdigest()
            payloads[name] = payload
            entries.append(row)
    if not entries:
        raise ValueError("Cannot freeze an empty validation cohort")
    result = {"fixture": "AV2 transverse crossing", "minimum_downstream_m": 8,
              "measured_vehicle_dimensions": False, "scenes": sorted(entries, key=lambda row: row["source"]),
              "source_manifests": [p.relative_to(HERE).as_posix() for p in manifests],
              "map_sha256": hashes}
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "cohort_testing.json"
    if output.exists() and json.loads(output.read_bytes()) != result:
        raise ValueError(f"Combined roster differs from existing registration: {output}")
    maps = destination / "maps"
    maps.mkdir(exist_ok=True)
    for name, payload in payloads.items():
        path = maps / name
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Combined simulation snapshot changed: {path}")
        if not path.exists():
            path.write_bytes(payload)
    if not output.exists():
        write_json(output, result)
    print(f"Frozen {len(entries)} simulation snapshots across {len(manifests)} validation chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--prior-manifests", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assemble-cohort", type=Path)
    parser.add_argument("--radius", type=float, default=100.0)
    args = parser.parse_args()
    if not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("radius must be finite and positive")
    manifests = [p.resolve() for p in args.manifests]
    partition(manifests, args.output, args.radius, prior_manifests=[p.resolve() for p in args.prior_manifests])
    if args.assemble_cohort is not None:
        assemble_cohort(manifests, args.assemble_cohort)
