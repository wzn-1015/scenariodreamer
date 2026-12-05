"""Run the frozen-development threshold once on a separate Waymo test cohort."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch

from probe_model import (CHECKPOINT, HERE, ROOT, AutoEncoder, Probe, ProbeScenes, file_hash,
                         final_metrics, predict, prepare_batches, prepare_eval, write_report)
from build_crossing_labels import json_write, process_scene, source_shard


def prepare_holdout(output):
    labels = output / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    manifest = labels / "split.json"
    if manifest.is_file():
        return labels, json.loads(manifest.read_text(encoding="utf-8"))
    data = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    groups = defaultdict(list)
    for path in sorted(data.glob("testing.tfrecord-*.pkl")):
        if path.stem.rsplit("_", 2)[1] == "0":
            groups[source_shard(path.name)].append(path.name)
    rng = random.Random(73)
    rows = [{"source_shard": shard, "file": rng.choice(groups[shard])}
            for shard in rng.sample(sorted(groups), 100)]
    for row in rows:
        process_scene(data, labels, row, False)
    split = {"data_dir": data.as_posix(), "seed": 73, "eval": rows}
    json_write(manifest, split)
    return labels, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "confirmation")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    labels, split = prepare_holdout(args.output)
    print(f"Locked Waymo test cohort: {len(split['eval'])} scenes on distinct test shards", flush=True)
    if args.prepare_only:
        return

    development = json.loads((args.development / "results.json").read_text(encoding="utf-8"))
    assert development["official_checkpoint_sha256"] == file_hash(CHECKPOINT)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint["hyper_parameters"]["cfg"]
    model = AutoEncoder(cfg.model)
    model.load_state_dict({key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()})
    del checkpoint
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model.requires_grad_(False).eval().cuda()
    stored = torch.load(args.development / "probe_checkpoints/best.pt", map_location="cuda", weights_only=True)
    assert stored["epoch"] == development["best_epoch"]
    probe = Probe(stored["hidden"]).eval().cuda()
    probe.load_state_dict(stored["state_dict"])
    names = [row["file"] for row in split["eval"]]
    ds = ProbeScenes(cfg.dataset, names, Path(split["data_dir"]), labels)
    features, scenes = prepare_eval(model, prepare_batches(model, ds, 12, "cuda", False, 73), ds)
    scores, arcs = predict(probe, features)
    threshold = development["metrics"]["probe"]["threshold_best"]
    results, rows = final_metrics(scenes, scores, arcs, 73, development["bootstrap_replicates"], threshold)
    summary = {**development, "metrics": results, "scenes": rows, "confirmation": True,
               "confirmation_split_sha256": file_hash(labels / "split.json"),
               "probe_checkpoint_sha256": file_hash(args.development / "probe_checkpoints/best.pt")}
    json_write(args.output / "results.json", summary)
    write_report(args.output / "RESULTS.md", summary)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
