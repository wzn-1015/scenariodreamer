"""Open the actual PyG stores and record shape/field coverage."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def update(info, key, value):
    shape = getattr(value, "shape", None)
    shape = list(shape) if shape is not None else None
    d = info.setdefault(key, {"present": 0, "dtype": str(getattr(value, "dtype", type(value).__name__)),
                              "min_shape": shape, "max_shape": shape, "nonfinite_entries": 0})
    d["present"] += 1
    if shape is not None:
        d["min_shape"] = [min(a, b) for a, b in zip(d["min_shape"], shape)]
        d["max_shape"] = [max(a, b) for a, b in zip(d["max_shape"], shape)]
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        d["nonfinite_entries"] += int((~torch.isfinite(value)).sum())


def pyg(info, obj):
    for key, value in obj.items():
        update(info, key, value)
    for group in obj.node_types + obj.edge_types:
        for key, value in obj[group].items():
            update(info, f"{group}/{key}", value)


def main():
    torch.set_num_threads(2)
    exp = ROOT / "experiments/road_prior_l2o_v3"
    reconstruction = load(exp / "encoded_cache.pt")
    manifest = read(exp / "manifest.json")
    expected = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    assert reconstruction["manifest_sha256"] == expected
    real, stamps = {}, {}
    for split in ("train", "val"):
        schema = real[split] = {}
        samples = reconstruction["splits"][split]
        assert [s.filename for s in samples] == manifest[split]
        for row in samples:
            pyg(schema, row)
        stamps[split] = len(samples)
    pool = HERE.parent / "generated_calibration_pool"
    generated = {}
    batch_count = Counter()
    completion = read(pool / "completion.json")
    predeclared = read(pool / "protocol.json")
    cursor = 0
    for name in completion["files"]:
        row = load(pool / name)
        assert row["source_start"] == cursor and row["source_count"] == row["batch"].num_graphs
        cursor += row["source_count"]
        batch_count[row["split"]] += row["source_count"]
        for k, v in row.items():
            if k != "batch":
                update(generated, k, v)
        pyg(generated, row["batch"])
    assert cursor == predeclared["samples"]
    information = {
        "real_cache": real, "real_cache_scene_counts_audited": stamps,
        "real_test_schemas_traversed": 0,
        "bundle_note": "torch.load deserializes a monolithic archive containing all fixed reconstruction splits; only train/val stores were enumerated. Diagnostic tests open selected original AE snapshots only after protocol freeze.",
        "reconstruction_manifest_sha256": expected,
        "generated_schema": generated, "generated_batches": len(completion["files"]),
        "generated_scene_count": cursor, "generated_splits": batch_count,
        "generated_supervision": predeclared["supervision"],
        "ctrl_sim_val_local_entries": len(list((ROOT / "scenario_dreamer_ctrl_sim_preprocess/val").iterdir())),
    }
    (HERE / "cache_schema.json").write_text(json.dumps(information, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"real": stamps, "real_schema_fields": {k: list(v) for k, v in real.items()},
                      "generated": cursor, "generated_schema_fields": list(generated)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
