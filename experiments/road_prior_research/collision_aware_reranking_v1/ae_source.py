"""Localize the first encoder divergence to attention message/aggregation boundaries."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from trace import OUT, ACQUISITION, OVERRIDES, baseline_loading, encode, prepare, scene_input, torch, load, save
from nn_modules.autoencoder import AutoEncoder
from utils.layers import AttentionLayer


def compare(a, b):
    out = {}
    for k, x in a.items():
        y = b[k]
        if not np.array_equal(x, y):
            delta = np.abs(x.astype(float) - y.astype(float))
            out[k] = {"max": float(delta.max()), "mean": float(delta.mean()),
                      "relative_l2": float(np.linalg.norm(delta) / max(float(np.linalg.norm(x)), 1e-12))}
    return out


def main():
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = baseline_loading.config(OVERRIDES)
    with torch.device("meta"):
        ae = AutoEncoder(cfg.ae.model)
    ckpt_path = Path(baseline_loading.ROOT) / "checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt"
    state = torch.load(str(ckpt_path), mmap=True, map_location="cpu", weights_only=False)["state_dict"]
    part = {k.removeprefix("autoencoder.model."): v for k, v in state.items() if k.startswith("autoencoder.model.")}
    ae.load_state_dict(part, strict=True, assign=True)
    ae.cuda().eval().requires_grad_(False)
    fixture = SimpleNamespace(autoencoder=SimpleNamespace(model=ae))
    row = load(ACQUISITION / "RECORD_MANIFEST.json")["records"][4]
    lanes, actors, ego, _, _ = scene_input(row)
    graph, *_ = prepare(lanes, actors, ego, cfg.ae.dataset)
    results, handles = {}, []

    def store(name):
        def observe(_, __, out):
            results[name] = out.detach().clone()
        return observe

    for name, module in ae.named_modules():
        if name.startswith("encoder") and isinstance(module, AttentionLayer):
            handles.append(module.register_message_forward_hook(store(name + ".message")))
            handles.append(module.register_aggregate_forward_hook(store(name + ".aggregate")))
            handles.append(module.register_forward_hook(store(name + ".output")))
    output = {}
    for label, deterministic, tf32 in (("native_with_workspace", False, True), ("tf32_off_only", False, False),
                                       ("deterministic_algorithms_only", True, True)):
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.allow_tf32 = tf32
        trials = []
        for _ in range(3):
            results.clear()
            v = encode(fixture, graph, 4)
            trials.append({**{k: x.cpu().numpy() for k, x in results.items()},
                           **{k: v[k] for k in ("agent_mu", "lane_mu")}})
        output[label] = [compare(trials[0], vals) for vals in trials[1:]]
    for h in handles:
        h.remove()
    save(OUT / "logs" / "ae_operator_localization.json", output)


if __name__ == "__main__":
    main()
