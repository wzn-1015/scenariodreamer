"""Audit the fixed development inputs for topology pre-edit selection."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "experiment_results/pre_edit_selection_v1"
OLD = ROOT / "experiments/road_prior_research"
POOL = OLD / "generated_calibration_pool"
SPACING = OLD / "lateral_spacing_validation"
COHORT = OLD / "lateral_validation/protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def audit(verify_weights):
    previous = HERE / "pilot_v3"
    locality = read(previous / "summary.json")
    earlier = read(HERE / "topology_v1/summary.json")
    local_inputs = read(previous / "inputs.json")
    cohort = read(COHORT)
    pool = read(POOL / "completion.json")
    generation = read(POOL / "protocol.json")
    spacing = read(SPACING / "protocol.json")
    assert digest(previous / "summary.json") == read(previous / "completion.json")["summary_sha256"]
    assert digest(previous.parent / "locality_pilot.py") == local_inputs["source_sha256"]
    assert digest(POOL / "completion.json") == local_inputs["pool_completion_sha256"]
    assert digest(COHORT) == earlier["sha256"]["protocol.json"] == spacing["cohort_sha256"]
    assert digest(HERE / "topology_screen.py") == earlier["sha256"]["topology_screen.py"]
    assert digest(OLD / "lateral_spacing.py") == spacing["code_sha256"]
    assert read(HERE / "topology_v1/completion.json")["complete"]
    assert len(pool["files"]) == 128 and pool["samples"] == 512
    assert len(set(pool["files"])) == 128 and pool["training_samples"] == 448 and pool["validation_samples"] == 64
    assert (pool["files"][7::8] == local_inputs["source_batches"] == spacing["files"])
    assert (local_inputs["real_reference_names"] == cohort["validation_real"] ==
            [row["scene"] for row in earlier["rows"]])
    assert len(set(cohort["fit_real"])) == 448 and len(set(cohort["validation_real"])) == 64
    recordings = [{s.rsplit("_", 2)[0] for s in cohort[key]} for key in ("fit_real", "validation_real")]
    assert recordings[0].isdisjoint(recordings[1])
    # Only whitelisted development/training sources are opened.
    inputs = {
        key: {name: digest(ROOT / "scenario_dreamer_ae_preprocess_waymo" / folder / name)
              for name in cohort[key]}
        for key, folder in (("fit_real", "train"), ("validation_real", "test"))
    }
    checkpoints = {"ae": "scenario_dreamer_autoencoder_waymo", "ldm": "scenario_dreamer_ldm_large_waymo"}
    weight_checks = {}
    for mode, name in checkpoints.items():
        path = ROOT / "checkpoints" / name / "last.ckpt"
        expected = generation["checkpoint_sha256"][mode]
        assert local_inputs["checkpoint_sha256"][mode] == expected and path.is_file()
        if verify_weights and digest(path) != expected:
            raise ValueError(f"{mode} on-disk hash differs from historical pool protocol")
        weight_checks[mode] = {"path": path.relative_to(ROOT).as_posix(),
                               "sha256": expected, "verified_on_disk": verify_weights}
    for name in pool["files"]:
        if digest(POOL / name) != pool["sha256"][name]:
            raise ValueError(f"Invalid historical pool cache {name}")
    plans = []
    for name in local_inputs["source_batches"]:
        idx = int(Path(name).stem)
        spacing_file = SPACING / Path(name).with_suffix(".pkl").name
        seed_payload = f"road_prior_full_eval_v1|20261206|{generation['cohort']}|{idx}|0"
        seed = int.from_bytes(sha256(seed_payload.encode()).digest()[:4], "little")
        for slot in range(4):
            plans.append({"generated_id": f"{slot}_{idx}", "historical_latent_batch_id": name,
                          "batch_slot": slot, "historical_generation_seed": seed, "sha256": pool["sha256"][name],
                          "prior_spacing_cache": spacing_file.relative_to(ROOT).as_posix(),
                          "prior_spacing_sha256": digest(spacing_file) if slot == 0 else None})
    for i, (plan, local, topo) in enumerate(zip(plans, locality["rows"], earlier["rows"], strict=True)):
        assert plan["generated_id"] == local["scene"]
        plan.update({"real_reference_id": topo["scene"], "reference_index": i,
                     "old_topology_supported_pairs": topo["pairs"], "old_locality_eligible": local["eligible"]})
    assert all((ROOT / src["prior_spacing_cache"]).is_file() for src in plans)
    provenance = {
        "pool_completion_sha256": digest(POOL / "completion.json"), "pool_protocol_sha256": digest(POOL / "protocol.json"),
        "old_editor_inputs_sha256": digest(previous / "inputs.json"), "fit_and_dev_list_sha256": digest(COHORT),
        "old_topology_summary_sha256": digest(HERE / "topology_v1/summary.json"),
        "old_editor_summary_sha256": digest(previous / "summary.json"),
        "frozen_editor_source_sha256": digest(HERE / "locality_pilot.py"),
        "frozen_editor_protocol_sha256": digest(ROOT / "experiments/new_research/EXPERIMENT_PROTOCOL.json"),
        "generator_source_sha256": digest(OLD / "build_generated_pool.py"),
        "old_spacing_source_sha256": digest(OLD / "lateral_spacing.py"),
        "old_spacing_completion_sha256": digest(SPACING / "completion.json"),
        "historical_generator_overrides": ["dataset_name=waymo", "model_name=ldm", "ldm.model.num_l2l_blocks=3"],
        "historical_dataset_seed": 20261223, "checkpoints": weight_checks, "real_source_sha256": inputs,
    }
    assert provenance["frozen_editor_protocol_sha256"] == local_inputs["protocol_sha256"]
    data = {"verified_pool_batches": len(pool["files"]), "verified_validation_batches": len(spacing["files"]),
            "fit_real_recordings": len(recordings[0]), "development_real_recordings": len(recordings[1]),
            "old_generated_editable_sources": sum(row["old_locality_eligible"] for row in plans),
            "old_real_supported_sources": sum(row["old_topology_supported_pairs"] > 0 for row in plans),
            "old_real_supported_pairs": sum(row["old_topology_supported_pairs"] for row in plans),
            "literal_id_intersection": len({row["generated_id"] for row in plans} & set(cohort["validation_real"])),
            "positional_reference_intersection": sum(row["old_locality_eligible"] and
                                                     row["old_topology_supported_pairs"] > 0 for row in plans),
            "generated_k_bank_status": "none_found_for_pre_edit_selection",
            "historical_sources": plans, "provenance": provenance}
    write(OUT / "stage0_audit.json", data)
    print("Audited 128 latent batches, 64 generated and 64 real reference IDs and historical checkpoints.", flush=True)
    return data


if __name__ == "__main__":
    audit(verify_weights=True)
