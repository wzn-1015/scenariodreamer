"""Read only historical development artifacts. Do not traverse protected data roots."""
import csv
import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOG = HERE / "logs"
LOCAL = "experiments/topology_relational_intervention/pilot_v3"
TOPO = "experiments/topology_relational_intervention/experiment_results/pre_edit_selection_v1"
JAC = "experiments/selective_counterfactual_response"
CTRL = "projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2"
POOL = "experiments/road_prior_research/generated_calibration_pool"
BASE = "runs/autodl_baseline/cloud-results"

def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def json_out(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

def manifest():
    for folder in ("experiments", "projects", "papers", "runs", "checkpoints", "models",
                   "nn_modules", "cfgs", "datamodules", "data_processing", "datasets", "policies"):
        for directory, dirs, files in os.walk(ROOT / folder, followlinks=False):
            dirs[:] = [d for d in dirs if not re.search(r'confirm|holdout|final_test|^\.git$|^__pycache__$', d, re.I)]
            for file in files:
                if re.search(r'confirm|holdout|final_test', file, re.I):
                    continue
                path = Path(directory) / file
                lower = file.lower()
                if path.suffix.lower() in {".pkl", ".npz", ".pt", ".ckpt", ".bin", ".tfrecord", ".parquet", ".png", ".svg", ".pdf", ".jpg", ".zip", ".gz"}:
                    kind = "artifact"
                elif path.suffix.lower() in {".py", ".yaml", ".yml", ".ps1", ".sh"}:
                    kind = "code_config"
                elif any(s in lower for s in ("completion", "summary", "protocol", "manifest", "report", "failure")) or path.suffix.lower() in {".log", ".md", ".xlsx"}:
                    kind = "evidence"
                else:
                    continue
                yield (path.relative_to(ROOT).as_posix(), kind, path.stat().st_size)

def main():
    entries = sorted(manifest())
    with (LOG / "repository_inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["路径", "类别", "字节"])
        out.writerows(entries)
    checks = []
    for path, kind, size in entries:
        if kind != "evidence" or size > 3_000_000:
            continue
        p = ROOT / path
        suffix = p.suffix.lower()
        record = {"path": path, "sha256": sha(p)}
        if suffix == ".json":
            try:
                obj = read(path)
                record["keys"] = list(obj) if isinstance(obj, dict) else None
                if isinstance(obj, dict):
                    record["flags"] = {k: v for k, v in obj.items() if k in {
                        "complete", "completed", "decision", "status", "exit_code", "source_count",
                        "confirmation_used", "closed_loop", "summary_sha256", "n_generated"}}
            except ValueError as error:
                record["parse_error"] = str(error)
        if suffix in {".log", ".md"}:
            lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            if suffix == ".log":
                record["tail"] = lines[-5:]
            else:
                record["headings"] = [l for l in lines if re.match(r'^#{1,4} ', l)]
        checks.append(record)
    with (LOG / "evidence_index.jsonl").open("w", encoding="utf8") as f:
        for item in checks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    paths = [f"{p}/{a}" for p, names in (
        (LOCAL, ["inputs.json","completion.json","summary.json"]),
        (TOPO, ["stage0_audit.json", "completion.json", "topology_incremental_value.json",
                "protocol.json", "paired_bootstrap.json", "phase1_run.log"]),
        (JAC, ["summary.json", "diagnostic/completion.json", "diagnostic/summary.json", "diagnostic.log", "EXPERIMENT_PROTOCOL.json"]),
        (POOL, ["completion.json", "protocol.json"]),
        (CTRL, ["completion.json", "paired_bootstrap.json", "summary.json", "run.log", "protocol.json"]),
        (BASE, ["baseline_static_metrics.json", "official_closed_loop.json"]))
        for a in names if (ROOT / p / a).is_file()]
    ckpts = [name for name, kind, _ in entries if name.startswith("checkpoints/") and name.endswith(".ckpt")]
    for extra in ("models/scenario_dreamer_autoencoder.py", "models/scenario_dreamer_ldm.py",
                  "models/ctrl_sim.py", "nn_modules/autoencoder.py", "nn_modules/ctrl_sim.py",
                  "nn_modules/dit.py", "nn_modules/ldm.py",
                  "experiments/topology_relational_intervention/locality_pilot.py"):
        paths.append(extra)
    hashes = {path: sha(ROOT / path) for path in paths + ckpts}
    topo = read(f"{TOPO}/stage0_audit.json")
    local = read(f"{LOCAL}/inputs.json")
    seen_hash = {}
    for row in topo["historical_sources"]:
        file = row["historical_latent_batch_id"]
        if file not in seen_hash:
            seen_hash[file] = sha(ROOT / POOL / file)
        assert seen_hash[file] == row["sha256"], file
    eligible = [r for r in topo["historical_sources"] if r["old_locality_eligible"]]
    supported = [r for r in topo["historical_sources"] if r["old_topology_supported_pairs"]]
    assert [r["real_reference_id"] for r in topo["historical_sources"]] == local["real_reference_names"]
    evidence = {
        "indexed_files": len(entries), "read_evidence_documents": len(checks),
        "file_counts": {k: sum(r[1] == k for r in entries) for k in ("artifact","evidence","code_config")},
        "hashes": hashes, "local_summary_sha_match": hashes[f"{LOCAL}/summary.json"] == read(f"{LOCAL}/completion.json")["summary_sha256"],
        "local_sources": len(topo["historical_sources"]), "local_eligible": len(eligible),
        "topology_supported_refs": len(supported),
        "topology_supported_pairs": sum(r["old_topology_supported_pairs"] for r in supported),
        "literal_id_intersection": len({r["generated_id"] for r in eligible} & {r["real_reference_id"] for r in supported}),
        "linked_reference_overlap": len({r["real_reference_id"] for r in eligible} & {r["real_reference_id"] for r in supported}),
        "latent_batches_rehashed": len(seen_hash),
        "local_raw_refs_unique": len(set(local["real_reference_names"])),
        "confirmation_source_access": 0,
    }
    json_out(LOG / "audit_evidence.json", evidence)
    print(json.dumps({k:v for k,v in evidence.items() if k != "hashes"}, ensure_ascii=False))

if __name__ == "__main__":
    main()
