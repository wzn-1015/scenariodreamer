"""Observe native frozen inference without substituting any numerical operations."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
from unittest.mock import patch

import numpy as np

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent / "same_map_collision_pilot_v1"
sys.path.insert(0, str(PILOT))
from run_pilot import (ACQUISITION, OVERRIDES, baseline_loading, encode, prepare, scene_input, torch)
from diagnostics import diagnose, evaluate, load, save, wrapped
from map_adapter import SHARD


def digest(obj):
    return np.frombuffer(sha256(pickle.dumps(obj)).digest(), dtype=np.uint8)


def rng_state():
    return {"python": digest(random.getstate()), "numpy": digest(np.random.get_state()),
            "cpu": torch.random.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
            "explicit_generator_count": np.array(0)}


def details():
    cuda = torch.backends.cuda
    return {"pid": os.getpid(), "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "cudnn": torch.backends.cudnn.version(),
            "tf32_matmul": cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision(), "amp_cuda": torch.is_autocast_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
            "sdpa_enabled": {k: getattr(cuda, f"{k}_sdp_enabled", lambda: None)()
                             for k in ("flash", "mem_efficient", "math", "cudnn")},
            "attention_implementation": "project PyG MessagePassing; SDPA flags recorded separately",
            "explicit_generators": "none on the inspected native path; observes torch global draws"}


def trace(model, cfg, row, source_hash, label):
    from map_adapter import choose_reference
    import models.scenario_dreamer_ldm as ldm
    arrays = {}

    def put(name, tensor):
        arrays[name] = tensor.detach().clone() if torch.is_tensor(tensor) else np.array(tensor, copy=True)

    def put_rng(where):
        for k, v in rng_state().items():
            put(f"{where}_rng_{k}", v)

    seed = 261213
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    put_rng("00_pre_ae")
    put("01_scenario_sha256", np.frombuffer(bytes.fromhex(source_hash), np.uint8))
    lanes, actors, ego, frame, index = scene_input(row)
    graph, a, l, mat = prepare(lanes, actors, ego, cfg.ae.dataset)
    put("02_map_xyz", l)
    put("02_map_relations", mat)
    put("03_observed_agent_features", a)
    for key in ("lane", "agent"):
        put(f"04_ae_input_{key}", graph[key].x)
    for kind in (("lane", "lane"), ("lane", "agent"), ("agent", "agent")):
        put(f"04_ae_edges_{'_'.join(kind)}", graph[kind[0], "to", kind[1]].edge_index)
    put("04_ae_lane_edge_type", graph["lane", "to", "lane"].type)
    condition = encode(model, graph, row["record_index"])
    for k in ("agent_mu", "lane_mu", "agent_log_var", "lane_log_var"):
        put(f"05_ae_{k}", condition[k])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    put_rng("06_pre_sample")
    n_calls = 0
    n_samples = 0
    randn, randn_like = torch.randn, torch.randn_like
    forward, p_sample, unnormalize = model.diff_model.forward, model.diff_model.p_sample, ldm.unnormalize_scene

    def hook(mod, inp, kwargs, output):
        nonlocal n_calls
        step = model.diff_model.n_timesteps - 1 - n_calls // 2
        mode = "unconditional" if kwargs.get("unconditional") else "conditional"
        for k, x in zip(("agent", "lane"), output):
            put(f"09_{999-step:03d}_dit_{mode}_{k}", x)
        n_calls += 1

    def inspect(data, mode):
        put("07_native_diffusion_lane", data["lane"].latents)
        put("07_native_agent_token_count", np.array(data["agent"].num_nodes))
        out = forward(data, mode=mode)
        for k, x in zip(("agent", "lane"), out):
            put(f"10_final_latent_{k}", x)
        return out

    def inspect_noise(*args, **kwargs):
        x = randn(*args, **kwargs)
        if n_samples == 0 and x.is_cuda:
            put("08_initial_noise", x)
        return x

    def inspect_step_noise(*args, **kwargs):
        x = randn_like(*args, **kwargs)
        if x.is_cuda:
            put(f"09_{900+n_samples:03d}_noise_{'agent' if x.shape[0] == len(a) else 'lane'}", x)
        return x

    def inspect_step(*args, **kwargs):
        nonlocal n_samples
        result = p_sample(*args, **kwargs)
        for k, x in zip(("agent", "lane"), result):
            put(f"09_{900+n_samples:03d}_sample_post_{k}", x)
        n_samples += 1
        return result

    def inspect_decoder(a, l, *args, **kwargs):
        put("11_decoder_agent", a)
        put("11_decoder_lane", l)
        return unnormalize(a, l, *args, **kwargs)

    with tempfile.TemporaryDirectory(prefix="womd_trace_") as directory, ExitStack() as stack:
        path = Path(directory) / f"validation.tfrecord-00003-of-00150_{row['record_index']}_0_{index}.pkl"
        path.write_bytes(pickle.dumps(condition))
        h = model.diff_model.model.register_forward_hook(hook, with_kwargs=True)
        stack.callback(h.remove)
        for obj, name, fun in ((model.diff_model, "forward", inspect), (model.diff_model, "p_sample", inspect_step),
                               (torch, "randn", inspect_noise), (torch, "randn_like", inspect_step_noise),
                               (ldm, "unnormalize_scene", inspect_decoder)):
            stack.enter_context(patch.object(obj, name, side_effect=fun))
        res = next(iter(model.generate(mode="lane_conditioned", num_samples=1, batch_size=1,
                                       conditioning_path=directory, return_samples=True, cache_samples=False, visualize=False).values()))
    put_rng("16_post_sample")
    put("12_inverse_agent", res["agent_states"])
    put("12_inverse_lane", res["road_points"])
    put("12_types", res["agent_types"])
    assert n_calls == 2 * n_samples == 200 and "08_initial_noise" in arrays
    generated = []
    for i, x in enumerate(res["agent_states"]):
        if res["agent_types"][i].argmax() == 0:
            generated.append({"id": i, "type": 1, "world": frame.inverse(x[:2]).tolist(),
                              "yaw": wrapped(np.arctan2(x[4], x[3]) - frame.angle), "speed": float(x[2]),
                              "length": float(x[5]), "width": float(x[6]), "ego": i == 0})
    results = diagnose(evaluate(generated, lanes, frame, 32, choose_reference(ego, lanes)), frame)
    put("13_world_xy", [r["world"] for r in results["rows"]])
    put("14_obb_corners", [r["corners_world"] for r in results["rows"]])
    put("15_scenario_sha256_confirm", np.frombuffer(bytes.fromhex(source_hash), np.uint8))
    home = OUT / "logs"
    with (home / f"{label}.npz").open("xb") as stream:
        np.savez_compressed(stream, **{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in arrays.items()})
    save(home / f"{label}.json", {"settings": details(), "label": label, "raw_sha256": source_hash,
                                 "seed": seed, "steps": n_samples, "tensor_keys_in_execution_order": list(arrays),
                                 "metrics": results})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("native", "deterministic"))
    p.add_argument("labels", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if args.mode == "deterministic":
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    row = load(ACQUISITION / "RECORD_MANIFEST.json")["records"][4]
    sys.path.insert(0, str(ACQUISITION))
    from womd_acquire import records
    with SHARD.open("rb") as stream:
        source = next(sha256(raw).hexdigest() for i, raw in records(stream) if i == 4)
    assert source == row["raw_sha256"]
    cfg = baseline_loading.config(OVERRIDES)
    model = baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    (OUT / "logs").mkdir(exist_ok=True)
    for label in args.labels:
        trace(model, cfg, row, source, label)


if __name__ == "__main__":
    main()
