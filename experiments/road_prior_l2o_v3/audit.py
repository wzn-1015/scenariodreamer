"""Additional invariants for a completed v3 screening experiment."""
import hashlib
import json
import subprocess

import torch
from torch_geometric.data import Batch
import run as experiment


def main():
    p = experiment.HERE
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    protocol = json.loads((p / "protocol.json").read_text())
    assert protocol["status"] == "completed"
    result = json.loads((p / "results.json").read_text())
    model, _ = experiment.util.load_model()
    probes = torch.load(str(p / "common_probes.pt"), weights_only=False)["heads"]
    cache = torch.load(str(p / "encoded_cache.pt"), weights_only=False)["splits"]
    decoder = experiment.build(model.decoder, "learned", 0, probes)
    state = torch.load(str(p / "learned_seed0/best.pt"), map_location="cpu", weights_only=False)
    decoder.load_state_dict(state["decoder"], strict=True)
    decoder.eval()
    selected_gamma = [float(block.gamma.detach()) for block in decoder.decoder_transformer_blocks]
    # Force a nonzero branch even if validation selected the zero-step model.
    # Otherwise a leakage check would trivially pass by ignoring the entire map.
    for block in decoder.decoder_transformer_blocks:
        block.gamma.data.fill_(0.1)
    samples = cache["val"][:2]
    batch = Batch.from_data_list(samples).to("cuda")
    altered = batch.clone()
    altered["agent"].x.fill_(123)
    altered["lane"].x.fill_(-123)
    altered["agent"].type.zero_()
    with torch.no_grad():
        expected = experiment.decode(decoder, batch)
        perturbed = experiment.decode(decoder, altered)
        repeat = experiment.decode(decoder, batch)
        alone = experiment.decode(decoder, Batch.from_data_list([samples[0]]).to("cuda"))
    error = max(float((x - y).abs().max()) for x, y in zip(expected, perturbed)
                if x is not None and x.is_floating_point())
    replay_error = max(float((x - y).abs().max()) for x, y in zip(expected, repeat)
                       if x is not None and x.is_floating_point())
    no_leakage = all(torch.allclose(x, y, atol=2e-5, rtol=1e-5)
                     for x, y in zip(expected, perturbed) if x is not None)
    count = samples[0]["agent"].num_nodes
    single_error = float((expected[0][:count] - alone[0]).abs().max())
    for value, block in zip(selected_gamma, decoder.decoder_transformer_blocks):
        block.gamma.data.fill_(value)
    captured = {0: [], 1: []}
    query_errors = {0: [], 1: []}
    lane_errors = {0: [], 1: []}
    current = {}
    hooks = []
    for index, block in enumerate(decoder.decoder_transformer_blocks):
        def record(module, inputs, output, index=index):
            captured[index].append(output.detach().cpu().flatten())
            query_errors[index].append(((inputs[2] - current["batch"]["agent"].x[:, :2].float()).norm(dim=-1) * 32).detach().cpu())
            lane_errors[index].append(((inputs[1] - current["batch"]["lane"].x.float()).abs().mean((1, 2)) * 32).detach().cpu())
        hooks.append(block.prior.register_forward_hook(record))
    with torch.no_grad():
        for start in range(0, 32, 4):
            current["batch"] = Batch.from_data_list(cache["val"][start:start+4]).to("cuda")
            experiment.decode(decoder, current["batch"])
    for hook in hooks:
        hook.remove()
    prior_stats = {}
    for index, values in captured.items():
        weights = torch.cat(values)
        modulation = weights * selected_gamma[index]
        prior_stats[f"block{index}"] = {"selected_gamma": selected_gamma[index],
              "weight_mean": float(weights.mean()), "weight_std": float(weights.std()),
              "gamma_times_weight_mean": float(modulation.mean()),
              "gamma_times_weight_std": float(modulation.std()),
              "query_position_mae_m_all_agents": float(torch.cat(query_errors[index]).mean()),
              "coarse_lane_coordinate_mae_m": float(torch.cat(lane_errors[index]).mean())}
    lane_invariant = all(abs(s["test"]["lane_point_mae_m"] - result["baseline"]["lane_point_mae_m"]) < 1e-6
                         for s in result["runs"])
    scopes = [json.loads((p / f"{arm}_seed0/trainable_scope.json").read_text())["backbone_names"]
              for arm in ("control", "constant", "learned")]
    equal_scopes = scopes[0] == scopes[1] == scopes[2]
    has_l2o = any("l2a_transformer_layer" in name for name in scopes[0])
    has_o2o = any("a2a_transformer_layer" in name for name in scopes[0])
    has_l2l = any("l2l_transformer_layer" in name for name in scopes[0])
    digest = hashlib.sha256()
    with (experiment.ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt").open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    checkpoint_ok = digest.hexdigest() == "3c3033a107de727ca1c2399a8e0df107e5eb1a84bce3d7e18cc2e01698ccf6ac"
    clean = subprocess.run(["git", "diff", "HEAD", "--quiet", "--exit-code"], cwd=experiment.ROOT).returncode == 0
    audit = {"nonzero_gamma_used_for_leakage_check": 0.1, "no_target_coordinate_or_type_leakage": no_leakage,
             "target_perturbation_max_error": error, "same_input_repeat_max_error": replay_error,
             "single_vs_batched_agent_max_error": single_error, "lane_metrics_unchanged": lane_invariant,
             "backbone_scopes_equal": equal_scopes, "l2o_and_o2o_parameters_trainable": has_l2o and has_o2o,
             "l2l_parameters_frozen": not has_l2l,
             "selected_prior_statistics_32_validation_scenes": prior_stats,
             "original_checkpoint_sha256_matches_official": checkpoint_ok, "official_source_unchanged": clean}
    experiment.save(p / "audit.json", audit)
    assert no_leakage and single_error < 2e-5 and lane_invariant and equal_scopes
    assert has_l2o and has_o2o and not has_l2l and checkpoint_ok and clean
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
