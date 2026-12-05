"""Pair official EMA diffusion samples across the four trained decoders."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "runs/baseline_20261201"))
sys.path.insert(0, str(HERE.parent / "road_prior_l2o_v3"))
import reproduce as official
import run as v3
import numpy as np
import torch
from torch_geometric.data import Batch
from utils.data_container import get_edge_indices
from utils.data_helpers import convert_batch_to_scenarios, unnormalize_latents, unnormalize_scene
from utils import metrics_helpers as mh

official.OUT = HERE
ARMS = ("official", "replace", "finetune", "insert")
V2 = HERE.parent / "road_prior_l2o_v2"
PLACEMENT = HERE.parent / "road_prior_l2o_placement"
PATHS = {
    "replace": V2 / "prior_seed0/best.pt",
    "finetune": PLACEMENT / "control_seed1/best.pt",
    "insert": PLACEMENT / "learned_seed1/best.pt",
}


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def store_batch(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def build_decoders(model):
    base = model.autoencoder.model.decoder
    decoders = {
        "official": base,
        "replace": v3.util.build_decoder(base, "prior", 0),
        "finetune": v3.build(base, "control", 1),
        "insert": v3.build(base, "learned", 1),
    }
    for arm, path in PATHS.items():
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        decoders[arm].load_state_dict(checkpoint["decoder"], strict=True)
    for decoder in decoders.values():
        decoder.to("cpu").eval()
    reference = base.state_dict()
    lane_terms = ("lane_mlp", "l2l_transformer_layer", "downsample_lane_emb", "update_edge_embeddings",
                  "pred_lane_states", "pred_lane_conn")
    for arm, decoder in decoders.items():
        actual = decoder.state_dict()
        for name, tensor in reference.items():
            if any(term in name for term in lane_terms):
                if not torch.equal(actual[name], tensor):
                    raise ValueError(f"Frozen lane weight differs in {arm}: {name}")
    return decoders


def decode(model, decoder, shared_batch, agent_latent, lane_latent, index):
    batch = shared_batch.clone()
    edges = get_edge_indices(batch)
    for block in decoder.decoder_transformer_blocks:
        if isinstance(block, (v3.AugmentedFAB, v3.util.PriorFAB)):
            block.context = (batch["lane"].batch, batch["agent"].batch)
    agent_states, _, types, lanes, _, _, _, lane_edges = decoder(agent_latent, lane_latent, *edges)
    ds = model.cfg_dataset
    agent_states, lanes = unnormalize_scene(
        agent_states, lanes, fov=ds.fov, min_speed=ds.min_speed, max_speed=ds.max_speed,
        min_length=ds.min_length, max_length=ds.max_length, min_width=ds.min_width,
        max_width=ds.max_width, min_lane_x=ds.min_lane_x, max_lane_x=ds.max_lane_x,
        min_lane_y=ds.min_lane_y, max_lane_y=ds.max_lane_y)
    if not torch.isfinite(agent_states).all() or not torch.isfinite(lanes).all():
        raise ValueError(f"Non-finite decoder output in batch {index}")
    batch["agent"].x = agent_states
    batch["lane"].x = lanes
    batch["agent"].type = torch.nn.functional.one_hot(types, num_classes=ds.num_agent_types)
    batch["lane", "to", "lane"].type = lane_edges
    return convert_batch_to_scenarios(batch, batch.batch_size, index, cache_dir=None)


@torch.no_grad()
def generate(count, batch_size, seed):
    cfg = official.config(["dataset_name=waymo", "model_name=ldm", "ldm.model.num_l2l_blocks=3",
                           "ldm.eval.run_name=scenario_dreamer_ldm_large_waymo"])
    model = official.load_inference_ldm(cfg)
    decoders = build_decoders(model)
    official.setup_torch(seed)
    dataset, _ = model._initialize_pyg_dset("initial_scene", count, batch_size)
    folder = HERE / "paired_batches"
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    for index, start in enumerate(range(0, count, batch_size)):
        path = folder / f"{index:04}.pkl"
        if path.exists():
            continue
        official.setup_torch(seed + 10000 + index)
        batch = Batch.from_data_list(dataset[start:start + batch_size]).to("cuda")
        a, l = model.diff_model(batch, mode="initial_scene")
        ds = model.cfg_dataset
        a, l = unnormalize_latents(a, l, ds.agent_latents_mean, ds.agent_latents_std,
                                   ds.lane_latents_mean, ds.lane_latents_std)
        # CPU decoding avoids GPU atomic reductions and reduced-precision
        # rounding differences between identical frozen lane streams.
        output = {arm: decode(model, decoder, batch.cpu(), a.cpu(), l.cpu(), index) for arm, decoder in decoders.items()}
        for arm in ARMS[1:]:
            assert output[arm].keys() == output["official"].keys()
            for key, reference in output["official"].items():
                actual = output[arm][key]
                np.testing.assert_array_equal(actual["road_points"], reference["road_points"])
                np.testing.assert_array_equal(actual["road_connection_types"], reference["road_connection_types"])
        store_batch(path, output)
        print(f"Decoded {min(start + batch_size, count)}/{count} shared scenes in four arms, elapsed={time.monotonic()-started:.1f}s", flush=True)
        official.save("progress.json", {"stage": "generation", "scenes_generated_per_arm": min(start + batch_size, count),
                                       "target": count})


def collect_samples(count, batch_size):
    samples = {arm: {} for arm in ARMS}
    for index in range(count // batch_size):
        batch = load_pickle(HERE / "paired_batches" / f"{index:04}.pkl")
        for arm in ARMS:
            assert len(batch[arm]) == batch_size and not samples[arm].keys() & batch[arm].keys()
            samples[arm].update(batch[arm])
    return samples


def evaluate(samples, count):
    gt_names = load_pickle(ROOT / "metadata/waymo_eval_set.pkl")["files"]
    rng = np.random.default_rng(20261201)
    names = rng.choice(list(dict.fromkeys(gt_names)), 1024, replace=False).tolist()
    gt_folder = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    references = [mh.convert_data_to_unified_format(load_pickle(gt_folder / name), "waymo_gt") for name in names]
    official.save("reference_manifest.json", names)
    converted = {arm: {key: mh.convert_data_to_unified_format(sample, "waymo") for key, sample in raw.items()}
                 for arm, raw in samples.items()}
    keys = [key for key in samples["official"] if len(converted["official"][key]["G"]) > 0]
    result = {}
    for arm, group in converted.items():
        # This matches the official filtering based on nonempty lane graphs.
        assert [key for key, value in group.items() if len(value["G"]) > 0] == keys
        valid = [group[key] for key in keys]
        result[arm] = {"generated": count, "retained": len(valid),
                       "vehicles": sum(len(sample["vehicles"]) for sample in valid),
                       **mh.compute_lane_metrics(valid, references), **mh.compute_agent_metrics(valid, references)}
        print(arm, json.dumps(result[arm]), flush=True)
    # Compute exact numerators with the same official routine. This also checks
    # weighting by vehicles instead of taking the mean of per-scene rates.
    overlap_rows = []
    for key in keys:
        row = {"scene": key}
        for arm in ARMS:
            scene = converted[arm][key]
            n = len(scene["vehicles"])
            row[arm] = {"vehicles": n, "overlaps": round(mh.compute_collision_rate([scene]) * n) if n else 0}
        overlap_rows.append(row)
    for arm in ARMS:
        n = sum(row[arm]["vehicles"] for row in overlap_rows)
        n_collision = sum(row[arm]["overlaps"] for row in overlap_rows)
        assert n == result[arm]["vehicles"]
        assert abs(100 * n_collision / n - result[arm]["collision_rate"]) < 1e-10
        result[arm]["overlapping_vehicles"] = n_collision
    official.save("static_metrics.json", {"generated_per_arm": count, "ground_truth_scenes": len(references),
                                          "score_implementation": "repository utils/metrics_helpers.py", "arms": result})
    official.save("overlaps_by_scene.json", overlap_rows)
    return result


def render(result):
    labels = {"collision_rate": "初始重叠车辆比例（%）", "nearest_dist_jsd": "车辆最近距离 JSD",
              "lat_dev_jsd": "横向偏差 JSD", "ang_dev_jsd": "朝向偏差 JSD", "length_jsd": "车辆长度 JSD",
              "width_jsd": "车辆宽度 JSD", "speed_jsd": "车辆速度 JSD", "route_length_mean": "路径长度均值",
              "route_length_std": "路径长度标准差", "endpoint_dist_mean": "端点距离均值",
              "endpoint_dist_std": "端点距离标准差", "frechet_connectivity": "车道连通性 Fréchet",
              "frechet_density": "车道密度 Fréchet", "frechet_reach": "可达性 Fréchet",
              "frechet_convenience": "便利性 Fréchet"}
    lines = ["# Scenario Dreamer 官方静态指标对照", "",
             f"每组从同一批扩散潜变量生成 {result['official']['generated']} 个初始场景，各组对照同一批 1024 个 Waymo 真实场景。",
             "官方 EMA 扩散采样器保持一致，四组解码同一批潜变量。两种改法使用各自已有的验证集选中检查点。",
             "直接替换版使用第二轮 seed 0 检查点。插入版与同预算微调对照使用最近一轮 seed 1 检查点。",
             "采用仓库官方静态指标函数。生成样本量和真实参考规模属于小样本试验，历史 5 万场景结果另列在原复现报告。",
             "", "| 指标 | 官方解码器 | 直接替换 L2O | 同预算微调 | L2O 后插入先验 |",
             "|---|---:|---:|---:|---:|"]
    for key, label in labels.items():
        lines.append(f"| {label} | " + " | ".join(f"{result[a][key]:.5f}" for a in ARMS) + " |")
    for key, label in (("retained", "通过官方图过滤的样本数"), ("vehicles", "统计车辆数"),
                       ("overlapping_vehicles", "发生初始重叠的车辆数")):
        lines.append(f"| {label} | " + " | ".join(str(result[a][key]) for a in ARMS) + " |")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=56)
    args = parser.parse_args()
    if args.count <= 0 or args.batch_size <= 0 or args.count % args.batch_size:
        parser.error("positive count must be a multiple of batch size")
    protocol = {**vars(args), "decoder_device": "cpu", "checkpoints": {arm: str(path.relative_to(ROOT)) for arm, path in PATHS.items()},
                "decoder_sha256": {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in PATHS.items()}}
    p = HERE / "protocol.json"
    if p.exists() and any((HERE / "paired_batches").glob("*.pkl")) and json.loads(p.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Saved samples use different settings")
    official.save("protocol.json", protocol)
    generate(args.count, args.batch_size, args.seed)
    result = evaluate(collect_samples(args.count, args.batch_size), args.count)
    render(result)
    official.save("progress.json", {"stage": "static_completed", "scenes_generated_per_arm": args.count})


if __name__ == "__main__":
    main()
