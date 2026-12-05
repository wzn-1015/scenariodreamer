"""Check the consequential invariants of the trained replacement."""
import copy
import hashlib
import json
import subprocess

import torch
from torch_geometric.data import Batch
from study import HERE, ROOT, build_decoder, decode, load_model, save_json


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model, _ = load_model()
    trained = torch.load(str(HERE / "prior_seed0/best.pt"), weights_only=False, map_location="cpu")
    decoder = build_decoder(model.decoder, "prior", 0)
    decoder.load_state_dict(trained["decoder"], strict=True)
    decoder.eval()
    cache = torch.load(str(HERE / "encoded_cache.pt"), weights_only=False)
    scenes = cache["splits"]["test"][:2]
    a = Batch.from_data_list(scenes).to("cuda")
    b = a.clone()
    b["agent"].x.fill_(123.0)
    b["lane"].x.fill_(-123.0)
    b["agent"].type.zero_()
    with torch.no_grad():
        reference = decode(decoder, a, "prior")
        perturbed = decode(decoder, b, "prior")
        repeated = decode(decoder, a, "prior")
        single = decode(decoder, Batch.from_data_list([scenes[0]]).to("cuda"), "prior")
    captured = {i: {"weights": [], "coarse_error_m": [], "outside": []} for i in range(2)}
    current = {}
    hooks = []
    for index, fab in enumerate(decoder.decoder_transformer_blocks):
        def record(module, inputs, output, index=index):
            captured[index]["weights"].append(output.detach().cpu().flatten())
            xy = inputs[2].detach()
            target = current["batch"]["agent"].x[:, :2]
            captured[index]["coarse_error_m"].append(((xy - target).norm(dim=-1) * 32).cpu())
            captured[index]["outside"].append((xy.abs() > 1).any(dim=-1).float().cpu())
        hooks.append(fab.prior.register_forward_hook(record))
    for start in range(0, 32, 4):
        current["batch"] = Batch.from_data_list(cache["splits"]["test"][start:start+4]).to("cuda")
        with torch.no_grad():
            decode(decoder, current["batch"], "prior")
    for hook in hooks:
        hook.remove()
    diagnostics = {}
    for index, values in captured.items():
        weights = torch.cat(values["weights"])
        diagnostics[f"block{index}"] = {"sampled_weight_mean": float(weights.mean()),
              "sampled_weight_std": float(weights.std()), "sampled_weight_min": float(weights.min()),
              "sampled_weight_max": float(weights.max()),
              "coarse_query_position_mae_m_all_agents": float(torch.cat(values["coarse_error_m"]).mean()),
              "coarse_queries_outside_fov_fraction": float(torch.cat(values["outside"]).mean())}
    # The decoder must depend on cached latents/graph, not GT coordinates/types.
    target_error = max(float((x - y).abs().max()) for x, y in zip(reference, perturbed)
                       if x is not None and x.is_floating_point())
    replay_error = max(float((x - y).abs().max()) for x, y in zip(reference, repeated)
                       if x is not None and x.is_floating_point())
    target_independence = all(torch.allclose(x, y, atol=2e-5, rtol=1e-5)
                              for x, y in zip(reference, perturbed) if x is not None)
    n_agents = scenes[0]["agent"].num_nodes
    n_lanes = scenes[0]["lane"].num_nodes
    batch_error = max(float((reference[0][:n_agents] - single[0]).abs().max()),
                      float((reference[3][:n_lanes] - single[3]).abs().max()))
    invariants = {}
    for index, (original, replacement) in enumerate(zip(model.decoder.decoder_transformer_blocks,
                                                       decoder.decoder_transformer_blocks)):
        for name in ("l2l_transformer_layer", "a2a_transformer_layer", "update_edge_embeddings"):
            source = getattr(original, name).state_dict()
            actual = getattr(replacement, name).state_dict()
            invariants[f"block{index}_{name}_exact_pretrained_weights"] = all(
                torch.equal(source[k], actual[k]) for k in source)
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    from study import group_id
    split_groups = {name: set(map(group_id, manifest[name])) for name in ("train", "val", "test")}
    no_overlap = not (split_groups["train"] & split_groups["val"] or
                      split_groups["train"] & split_groups["test"] or
                      split_groups["val"] & split_groups["test"])
    first_manifest = json.loads((HERE.parent / "road_prior_l2o/manifest.json").read_text(encoding="utf-8"))
    excludes_first_test = not (split_groups["test"] & set(map(group_id, first_manifest["test"])))
    digest = hashlib.sha256()
    with (ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt").open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    checkpoint_ok = digest.hexdigest() == "3c3033a107de727ca1c2399a8e0df107e5eb1a84bce3d7e18cc2e01698ccf6ac"
    tracked_clean = subprocess.run(["git", "diff", "HEAD", "--exit-code", "--quiet"], cwd=ROOT).returncode == 0
    result = {"no_target_coordinate_or_type_leakage": target_independence,
              "target_perturbation_max_float_error": target_error,
              "same_input_repeat_max_float_error": replay_error,
              "same_scene_alone_vs_batched_max_error": batch_error,
              "independent_scene_batches_agree": batch_error < 2e-5,
              "splits_have_no_original_scene_overlap": no_overlap,
              "new_test_excludes_round1_diagnostic_scenes": excludes_first_test,
              "original_ae_checkpoint_sha256_matches_official": checkpoint_ok,
              "official_tracked_source_unchanged": tracked_clean,
              "diagnostic_test_scenes": 32, "prior_diagnostics": diagnostics, **invariants}
    save_json(HERE / "verification.json", result)
    assert target_independence and batch_error < 2e-5 and no_overlap and excludes_first_test and checkpoint_ok and tracked_clean
    assert all(invariants.values())
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
