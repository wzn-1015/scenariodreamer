"""Consolidate the three scanned reserve caches without choosing on replay outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

from collision_evaluation import write_json


def read_json(path):
    return json.loads(path.read_bytes())


def freeze(root):
    sources = ("validation", "expansion", "pilot")
    seen, scenes, exclusions, snapshots = set(), [], [], {}
    catalog_hashes = {}
    for source in sources:
        roster = read_json(root / f"scan_roster_{source}.json")
        catalog_name = f"observed_passages_{source}.json"
        catalog_path = root / catalog_name
        catalog = read_json(catalog_path)
        catalog_hashes[catalog_name] = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
        scanned = set(roster["scanned"])
        if sorted(scanned) != catalog["scanned"] or seen & scanned:
            raise ValueError(f"Completed scan does not match the disjoint frozen roster for {source}")
        seen.update(scanned)
        for name, digest in roster["prior_manifest_sha256"].items():
            if hashlib.sha256((root.parent / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed source in reserve exclusions: {name}")
        cohort = read_json(root / source / "cohort_testing.json")
        if cohort["minimum_downstream_m"] != 8 or cohort["measured_vehicle_dimensions"]:
            raise ValueError(f"Unexpected snapshot settings for {source}")
        for case in cohort["scenes"]:
            filename = case["scene"]
            if (Path(filename).name != filename or filename in snapshots or case["dataset"] != source
                    or case["source"] not in scanned or not case["candidate_vehicles"]):
                raise ValueError(f"Invalid or duplicate reserve snapshot {filename}")
            snapshots[filename] = (root / source / "maps" / filename).read_bytes()
            scenes.append(case)
        exclusions.extend({"dataset": source, **row} for row in cohort["excluded_pairs"])
    if not scenes or len({case["source"] for case in scenes}) != len(scenes):
        raise ValueError("Reserve must have one snapshot per eligible recording")
    maps = root / "maps"
    maps.mkdir(exist_ok=True)
    for filename, payload in snapshots.items():
        output = maps / filename
        if output.is_file() and output.read_bytes() != payload:
            raise ValueError(f"Frozen reserve snapshot would change: {filename}")
        if not output.exists():
            output.write_bytes(payload)
    manifest = {"fixture": "AV2 transverse crossing", "catalogs": list(catalog_hashes),
                "catalog_sha256": catalog_hashes, "scanned_recordings": len(seen),
                "scenes": sorted(scenes, key=lambda case: case["source"]), "excluded_pairs": exclusions,
                "minimum_downstream_m": 8, "measured_vehicle_dimensions": False,
                "snapshot_sha256": {name: hashlib.sha256(data).hexdigest()
                                    for name, data in sorted(snapshots.items())}}
    output = root / "cohort_testing.json"
    if output.exists() and read_json(output) != manifest:
        raise ValueError("Frozen reserve membership changed")
    write_json(output, manifest)
    print(f"Consolidated {len(scenes)} disjoint snapshots from {len(seen)} scanned recordings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.cohort)
