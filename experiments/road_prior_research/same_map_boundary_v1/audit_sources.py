"""Inventory local WOMD source candidates without opening scene payloads."""

from collections import Counter
import argparse
import json
import os
from pathlib import Path
import re
import stat


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW_NAME = re.compile(r"\.tfrecords?(?:-\d+-of-\d+)?(?:\.(?:gz|zst|bz2|xz))?$", re.I)
CACHE_NAME = re.compile(r"\.tfrecord-\d+-of-\d+_\d+(?:_\d+)*\.(?:pkl|npz|json|pt)$", re.I)
ARCHIVE_NAME = re.compile(r"\.(?:tar(?:\.(?:gz|zst|bz2|xz))?|zip|7z|rar|tgz)(?:\.\d+)?$", re.I)
WAYMO_NAME = re.compile(r"waymo|womd|motion[_-]dataset", re.I)
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)


def inventory(roots):
    counts = Counter()
    cache_suffix = Counter()
    examples = {}
    raw_names, archive_names, other, failures, skipped = [], [], [], [], []
    pending = list(roots)
    visited = set()
    while pending:
        folder = pending.pop()
        key = os.path.normcase(os.path.abspath(folder))
        if key in visited:
            continue
        visited.add(key)
        try:
            with os.scandir(folder) as entries:
                counts["directories_read"] += 1
                for ent in entries:
                    try:
                        if ent.is_dir(follow_symlinks=False):
                            if ent.name.lower().startswith("confirmation") or ent.name == ".git":
                                counts["excluded_protocol_or_git_directories"] += 1
                                continue
                            if getattr(ent.stat(follow_symlinks=False), "st_file_attributes", 0) & REPARSE:
                                skipped.append(ent.path)
                                continue
                            pending.append(ent.path)
                            continue
                        if not ent.is_file(follow_symlinks=False):
                            counts["non_regular_entries"] += 1
                            continue
                        counts["files_seen"] += 1
                        name = ent.name
                        if RAW_NAME.search(name):
                            raw_names.append({"path": ent.path, "bytes": ent.stat().st_size})
                        elif CACHE_NAME.search(name):
                            kind = Path(name).suffix.lower()
                            cache_suffix[kind] += 1
                            examples.setdefault(kind, ent.path)
                        elif ARCHIVE_NAME.search(name) and WAYMO_NAME.search(ent.path):
                            archive_names.append({"path": ent.path, "bytes": ent.stat().st_size})
                        elif WAYMO_NAME.search(ent.path) and re.search(
                            r"\.(?:tfrecord\.part|record|pb|pb.gz|proto|parquet|tfrecords?\.tmp)$", name, re.I
                        ):
                            other.append({"path": ent.path, "bytes": ent.stat().st_size})
                    except OSError as error:
                        failures.append({"path": ent.path, "error": str(error)})
        except OSError as error:
            failures.append({"path": str(folder), "error": str(error)})
    sort_by_path = lambda rows: sorted(rows, key=lambda x: x["path"].casefold())
    return {
        "roots": [str(p) for p in roots],
        "counts": dict(counts),
        "configured_paths": {str(path): path.is_dir() for path in (
            ROOT / "waymo_open_dataset_motion_v_1_1_0",
            ROOT / "scenario_dreamer_waymo",
            ROOT / "scenario_dreamer_ae_preprocess_waymo",
            ROOT / "scenario_dreamer_ctrl_sim_preprocess",
            ROOT / "metadata/simulation_environment_datasets",
        )},
        "relevant_environment": {name: os.environ.get(name) for name in
                                 ("DATASET_ROOT", "SCRATCH_ROOT", "PROJECT_ROOT", "WAYMO_DATA_ROOT")},
        "tfrecord_filename_candidates": sort_by_path(raw_names),
        "archive_filename_candidates": sort_by_path(archive_names),
        "other_filename_candidates": sort_by_path(other),
        "cache_counts_by_extension": dict(cache_suffix),
        "cache_filename_examples": examples,
        "inaccessible": sort_by_path(failures),
        "reparse_points_not_followed": sorted(skipped, key=str.casefold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    args = parser.parse_args()
    results = inventory(args.root)
    output = HERE / "logs/storage_inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "counts": results["counts"],
        "tfrecord_filenames": len(results["tfrecord_filename_candidates"]),
        "archive_filenames": len(results["archive_filename_candidates"]),
        "other_filenames": len(results["other_filename_candidates"]),
        "cache_counts_by_extension": results["cache_counts_by_extension"],
        "inaccessible_paths": len(results["inaccessible"]),
        "skipped_reparse_points": len(results["reparse_points_not_followed"]),
    }, indent=2))


if __name__ == "__main__":
    main()
