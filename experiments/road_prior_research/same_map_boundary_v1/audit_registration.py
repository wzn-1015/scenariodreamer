"""Audit historical WOMD record-ordinal proxies from metadata only."""

import hashlib
import json
from pathlib import Path
import pickle
import re
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESEARCH = HERE.parent
ORDINAL = re.compile(r"(?i)\b((?:training|validation|testing)\.tfrecord-\d+-of-\d+_\d+)\b|"
                     r"(?i:\b((?:training|validation|testing)\.tfrecord-\d+-of-\d+_\d+)(?=_))")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ordinals(text):
    return {a or b for a, b in ORDINAL.findall(text)}


def archived_metadata():
    masks = ("*manifest*.json", "*lineage*.json", "*provenance*.json", "*protocol*.json", "*cohort*.json")
    command = ["rg", "--files", "experiments", "research_dynamic", "research_reset", "projects", "runs"]
    for pattern in (*masks, "*.pkl", "*.npz", "!**/confirmation*/**", "!**/confirmatory*/**",
                    "!**/*confirmatory*/**", "!**/same_map_boundary_v1/**", "!**/*confirmation*"):
        command.extend(("-g", pattern))
    output = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
    for entry in output.stdout.decode("utf-8").splitlines():
        path = Path(entry)
        if path.suffix != ".json":
            keys = ordinals(path.name)
        else:
            payload = (ROOT / path).read_text(encoding="utf-8-sig")
            keys = ordinals(payload)
        if keys:
            yield path.as_posix(), keys


def main():
    registration = read(RESEARCH / "confirmation_protocol.json")
    reference = registration["real_reference_names"]
    registered_hash = hashlib.sha256(json.dumps(reference).encode()).hexdigest()
    assert registered_hash == registration["reference_sha256"]
    ref_ordinals = ordinals("\n".join(reference))
    assert len(reference) == len(set(reference)) == registration["real_reference_count"]
    with (ROOT / "metadata/waymo_eval_set.pkl").open("rb") as stream:
        eval_names = list(dict.fromkeys(pickle.load(stream)["files"]))
    old_diagnostic = np.random.default_rng(20261206).choice(eval_names, 500, replace=False).tolist()
    shared_development = read(ROOT / "experiments/road_prior_geometry/static_seed0/reference_manifest.json")
    train_split = read(ROOT / "experiments/road_prior_l2o_v3/manifest.json")
    groups = {
        "old_diagnostic": old_diagnostic,
        "shared_development": shared_development,
        "reconstruction_test": train_split["test"],
        "reconstruction_train": train_split["train"],
        "reconstruction_validation": train_split["val"],
        "legacy_50000_evaluation_pool": eval_names,
    }
    previous = list(archived_metadata())
    exclusions = set()
    for _, keys in previous:
        exclusions.update(keys)
    exclusions.update(ordinals("\n".join(old_diagnostic)))
    results = {
        "identity_scope": "filename shard plus record ordinal proxy; no original payloads or scenario IDs",
        "confirmation_metadata_only": {
            "future_generation_slots": len(registration["source_prefixes"]) * registration["generated_sources_per_prefix"],
            "reference_names": len(reference),
            "ordinal_proxies": len(ref_ordinals),
            "reference_metadata_sha256": registered_hash,
            "overlap": {
                name: {
                    "files": len(set(used)),
                    "ordinal_proxies": len(ordinals("\n".join(used))),
                    "identical_snapshot_names": len(set(used).intersection(reference)),
                    "shared_ordinal_proxies": len(ordinals("\n".join(used)).intersection(ref_ordinals)),
                }
                for name, used in groups.items()
            },
        },
        "historical_candidate_exclusion": {
            "scope": "Conservative union of resolvable proxies in local metadata and cached filenames, not full raw-log provenance.",
            "artifacts_with_ordinals": sum(path.endswith(".json") for path, _ in previous),
            "cache_filenames_with_ordinals": sum(not path.endswith(".json") for path, _ in previous),
            "union_ordinal_proxies": len(exclusions),
            "intersects_confirmation_ordinal_proxies": len(exclusions.intersection(ref_ordinals)),
            "metadata_counts": {path: len(keys) for path, keys in previous if path.endswith(".json")},
        },
    }
    destination = HERE / "logs"
    destination.mkdir(exist_ok=True)
    (destination / "registration_audit.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                                        encoding="utf-8")
    (destination / "historical_ordinal_proxies.txt").write_text("\n".join(sorted(exclusions)) + "\n",
                                                              encoding="utf-8")
    print(json.dumps(results["confirmation_metadata_only"], indent=2))
    print(f"Conservative union size: {len(exclusions)}")


if __name__ == "__main__":
    main()
