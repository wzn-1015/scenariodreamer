"""Inspect cached WOMD layers and confirm registration at the original record level."""

from collections import Counter
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import pickle
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "experiments"
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def record_id(name):
    match = re.fullmatch(r"(.+\.tfrecord-\d+-of-\d+_\d+)_\d+_\d+\.pkl", name)
    if not match:
        raise ValueError(f"Unknown Waymo cache filename {name}")
    return match[1]


def confirmation():
    protocol = read(RESEARCH / "confirmation_protocol.json")
    names = protocol["real_reference_names"]
    actual_digest = hashlib.sha256(json.dumps(names).encode()).hexdigest()
    assert actual_digest == protocol["reference_sha256"]
    assert len(names) == len(set(names)) == 1000
    assert len(set(protocol["source_prefixes"])) * protocol["generated_sources_per_prefix"] == 1500
    universe = list(dict.fromkeys(load(ROOT / "metadata/waymo_eval_set.pkl")["files"]))
    import numpy as np

    diagnostic = np.random.default_rng(20261206).choice(universe, 500, replace=False).tolist()
    development = read(EXP / "road_prior_geometry/static_seed0/reference_manifest.json")
    reconstruction = read(EXP / "road_prior_l2o_v3/manifest.json")
    candidate_records = set(map(record_id, names))
    overlaps = {}
    for label, other in {"old_diagnostic": diagnostic,
                         "development": development, **reconstruction}.items():
        if not isinstance(other, list) or not all(isinstance(item, str) for item in other):
            continue
        if not all(re.fullmatch(r".+\.tfrecord-\d+-of-\d+_\d+_\d+_\d+\.pkl", item) for item in other):
            continue
        overlaps[label] = {
            "exact_filename": len(set(names).intersection(other)),
            "original_record": len(candidate_records.intersection(map(record_id, other))),
            "comparison_files": len(other),
        }
    return {"registered_references": len(names), "distinct_original_records": len(candidate_records),
            "generated_slots": 1500, "prefix_count": 3, "reference_digest_pass": True,
            "status": protocol["status"], "overlap": overlaps}


def main():
    cfg_root = Path(os.environ.get("DATASET_ROOT", ROOT))
    raw = {}
    for subfolder in ("waymo_open_dataset_motion_v_1_1_0", "scenario_dreamer_waymo"):
        path = cfg_root / subfolder
        raw[str(path)] = {"exists": path.is_dir(),
                          "sample_files": [str(p) for p in islice(path.rglob("*.*"), 5)] if path.exists() else []}

    base = ROOT / "metadata/simulation_environment_datasets"
    converted = sorted((base / "scenario_dreamer_waymo_200m_jsons").glob("*.json"))
    names = [converted[i] for i in range(0, len(converted), max(len(converted) // 12, 1))][:12]
    schemas, road_types, exact_corridors = Counter(), Counter(), 0
    import numpy as np

    for file in names:
        data = read(file)
        schemas.update(data.keys())
        road_types.update(item["type"] for item in data["roads"])
        route = np.array([(p["x"], p["y"]) for p in data["route"]])
        sides = [np.array([(p["x"], p["y"]) for p in r["geometry"]])
                 for r in data["roads"] if r["type"] == "road_edge"]
        if len(sides) == 2 and all(side.shape == route.shape for side in sides):
            exact_corridors += int(all(np.allclose(np.linalg.norm(side - route, axis=1), 4.83) for side in sides))
    pickles = sorted((base / "scenario_dreamer_waymo_200m_pickles").glob("*.pkl"))
    sim_sample = {key: str(getattr(val, "shape", type(val).__name__))
                  for key, val in load(pickles[0]).items()}
    results = {
        "raw_or_intermediate_configured_paths": raw,
        "simulation_json_total": len(converted),
        "simulation_json_sampled": len(names),
        "simulation_json_sample_names": [p.name for p in names],
        "simulation_json_keys": dict(schemas),
        "simulation_json_road_types": dict(road_types),
        "simulation_json_exact_synthetic_corridors": exact_corridors,
        "simulation_pickle_total": len(pickles),
        "simulation_pickle_verified_schema": sim_sample,
        "confirmation_registration_metadata_only": confirmation(),
    }
    destination = HERE / "audit_results.json"
    destination.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
