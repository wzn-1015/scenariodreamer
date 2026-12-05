"""Train two heads on the frozen Waymo AE and compare three crossing paths."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_conflict_points import analyze_scene, polyline
from build_crossing_labels import label_edges, load_scene
from datasets.waymo.dataset_autoencoder_waymo import WaymoDatasetAutoEncoder
from nn_modules.autoencoder import AutoEncoder
from utils.data_helpers import reparameterize, unnormalize_scene
from utils.layers import ResidualMLP


EDGE = ("lane", "to", "lane")
CHECKPOINT = ROOT / "checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt"


class ProbeScenes(WaymoDatasetAutoEncoder):
    def __init__(self, cfg, files, data_dir, labels_dir):
        Dataset.__init__(self)
        self.cfg = cfg
        self.files = files
        self.preprocess = True
        self.mode = "eval"
        self.data_dir = data_dir
        self.labels_dir = labels_dir

    def len(self):
        return len(self.files)

    def get(self, index):
        name = self.files[index]
        raw = load_scene(self.data_dir / name)
        scene = self.get_data(raw, index)
        with np.load(self.labels_dir / Path(name).with_suffix(".npz"), allow_pickle=False) as saved:
            num_lanes = int(saved["num_lanes"])
            assert saved["filename"].item() == name and raw["lg_type"] == 0
            edge = scene[EDGE].edge_index.numpy()
            order = np.argsort(saved["edge_index"][0] * num_lanes + saved["edge_index"][1])
            columns = order[edge[0] * num_lanes + edge[1]]
            np.testing.assert_array_equal(saved["edge_index"][:, columns], edge)
            scene[EDGE].cross = torch.from_numpy(saved["cross"][columns].astype(np.float32))
            scene[EDGE].arc = torch.from_numpy(np.column_stack((saved["t1"][columns], saved["t2"][columns])))
        return scene


class Probe(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.binary = ResidualMLP(64, hidden, n_hidden=1, output_dim=1)
        self.arc = ResidualMLP(64, hidden, n_hidden=1, output_dim=2)

    def forward(self, features):
        return self.binary(features).squeeze(-1), self.arc(features).sigmoid()


def file_hash(path):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def decode(model, batch, latents):
    saved = []

    def capture_input(_head, inputs):
        saved.append(inputs[0].detach())

    hook = model.decoder.pred_lane_conn.register_forward_pre_hook(capture_input)
    try:
        outputs = model.forward_decoder(*latents, batch)
    finally:
        hook.remove()
    assert len(saved) == 1 and saved[0].shape == (batch[EDGE].edge_index.shape[1], 64)
    assert outputs[-1].shape == (saved[0].shape[0], 6)
    return saved[0], outputs


@torch.no_grad()
def prepare_batches(model, dataset, batch_size, device, shuffle, seed):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        generator=torch.Generator().manual_seed(seed))
    batches = []
    for batch in loader:
        batch = batch.to(device)
        stats = model.forward_encoder(batch, return_stats=True)
        batches.append((batch, stats))
    return batches


def arc_point(lane, position):
    points, delta, _, distance = polyline(np.asarray(lane, dtype=float))
    if not len(delta):
        return points[0]
    return np.array([np.interp(position * distance[-1], distance, points[:, axis]) for axis in (0, 1)])


def by_pair(hits):
    results = {}
    for hit in sorted(hits, key=lambda h: (h["t1"] + h["t2"], h["t1"], h["t2"])):
        results[hit["lane_a"], hit["lane_b"]] = hit
    return results


@torch.no_grad()
def prepare_eval(model, batches, dataset):
    features = []
    scenes = []
    cfg = dataset.cfg
    for batch, stats in batches:
        edge_features, outputs = decode(model, batch, stats[:2])
        features.append(edge_features)
        agent, lanes, *_ = outputs
        _, lanes = unnormalize_scene(agent, lanes, **{key: cfg[key] for key in (
            "fov", "min_speed", "max_speed", "min_length", "max_length", "min_width", "max_width",
            "min_lane_x", "max_lane_x", "min_lane_y", "max_lane_y")})
        lanes = lanes.cpu().numpy()
        edge_index = batch[EDGE].edge_index.cpu().numpy()
        edge_scenes = batch["lane"].batch[batch[EDGE].edge_index[0]].cpu().numpy()
        lane_offsets = batch["lane"].ptr.cpu().numpy()
        targets = batch[EDGE].cross.cpu().numpy()
        arcs = batch[EDGE].arc.cpu().numpy()
        for i, dataset_index in enumerate(batch.idx.tolist()):
            name = dataset.files[dataset_index]
            raw = load_scene(dataset.data_dir / name)
            start, end = lane_offsets[i:i + 2]
            edge_mask = edge_scenes == i
            edges = edge_index[:, edge_mask] - start
            truth_hits = analyze_scene(raw)
            raw_edges = np.asarray(raw["edge_index_lane_to_lane"])
            relations = np.empty_like(raw["road_connection_types"])
            columns = np.argsort(raw_edges[0] * raw["num_lanes"] + raw_edges[1])
            relations[:] = raw["road_connection_types"][columns[edges[0] * raw["num_lanes"] + edges[1]]]
            truth = {**raw, "edge_index_lane_to_lane": edges, "road_connection_types": relations}
            reconstructed = {**truth, "road_points": lanes[start:end]}
            rebuilt_hits = analyze_scene(reconstructed)
            ceiling = label_edges(truth, truth_hits)
            rebuilt = label_edges(reconstructed, rebuilt_hits)
            np.testing.assert_array_equal(ceiling["cross"], targets[edge_mask])
            np.testing.assert_allclose(np.column_stack((ceiling["t1"], ceiling["t2"])), arcs[edge_mask], atol=3e-8)
            truth_pairs, rebuilt_pairs = by_pair(truth_hits), by_pair(rebuilt_hits)
            errors = [
                float(np.hypot(truth_pairs[key]["x"] - rebuilt_pairs[key]["x"],
                               truth_pairs[key]["y"] - rebuilt_pairs[key]["y"]))
                for key in sorted(truth_pairs.keys() & rebuilt_pairs.keys())
            ]
            scenes.append({"file": name, "edges": edges, "target": targets[edge_mask].astype(bool),
                           "arc": arcs[edge_mask], "recomputed": rebuilt["cross"].astype(bool),
                           "upper": ceiling["cross"].astype(bool), "point_errors": errors,
                           "rebuilt_lanes": reconstructed["road_points"], "truth_pairs": truth_pairs})
    return features, scenes


def curve(scores, truth):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ordered = truth[order]
    thresholds, starts = np.unique(-sorted_scores, return_index=True)
    return -thresholds, order, starts, ordered


def classification(scores, truth, threshold=None):
    thresholds, _, starts, ordered = curve(scores, truth)
    pos = np.add.reduceat(ordered.astype(float), starts)
    tp = np.cumsum(pos)
    predicted = np.diff(np.r_[starts, len(truth)]).cumsum()
    precision = tp / predicted
    ap = float(np.dot(precision, pos) / truth.sum())
    f1 = 2 * tp / (predicted + truth.sum())
    best = int(np.argmax(f1))
    fixed = scores >= (0.5 if threshold is None else threshold)
    return {"ap": ap, "f1_best": float(f1[best]), "threshold_best": float(thresholds[best]),
            "f1_fixed": float(2 * (fixed & truth).sum() / (fixed.sum() + truth.sum()))}


@torch.no_grad()
def predict(probe, features):
    probe.eval()
    scores, arcs = [], []
    for batch in features:
        logits, positions = probe(batch)
        scores.append(logits.sigmoid().cpu().numpy())
        arcs.append(positions.cpu().numpy())
    return np.concatenate(scores), np.concatenate(arcs)


def metrics_with_ci(scores, truth, scene_ids, weights, threshold):
    thresholds, order, starts, ordered = curve(scores, truth)
    del thresholds
    ap_values, f1_values = [], []
    for counts in np.array_split(weights, max(1, len(weights) // 80)):
        edge_weight = counts[:, scene_ids[order]]
        grouped_size = np.add.reduceat(edge_weight, starts, axis=1)
        grouped_pos = np.add.reduceat(edge_weight * ordered, starts, axis=1)
        tp = grouped_pos.cumsum(axis=1)
        predicted = grouped_size.cumsum(axis=1)
        precision = np.divide(tp, predicted, where=predicted > 0, out=np.zeros_like(tp, dtype=float))
        total = grouped_pos.sum(axis=1)
        ap_values.extend((precision * grouped_pos).sum(axis=1) / np.maximum(1, total))
        fixed = scores >= threshold
        unweighted_tp = np.bincount(scene_ids, weights=fixed & truth, minlength=weights.shape[1])
        unweighted_size = np.bincount(scene_ids, weights=fixed | truth, minlength=weights.shape[1])
        unweighted_size += unweighted_tp
        f1_values.extend(2 * (counts @ unweighted_tp) / np.maximum(1, counts @ unweighted_size))
    return {"ap_ci95": np.quantile(ap_values, [.025, .975]).tolist(),
            "f1_ci95": np.quantile(f1_values, [.025, .975]).tolist()}


def final_metrics(scenes, scores, arcs, seed, replicates, locked_threshold=None):
    truth = np.concatenate([s["target"] for s in scenes])
    ground_arcs = np.concatenate([s["arc"] for s in scenes])
    probe = classification(scores, truth)
    selected_threshold = probe["threshold_best"] if locked_threshold is None else locked_threshold
    scene_ids = np.repeat(np.arange(len(scenes)), [len(s["target"]) for s in scenes])
    weights = np.random.default_rng(seed).multinomial(len(scenes), [1 / len(scenes)] * len(scenes), size=replicates)
    results = {}
    for key, prediction, threshold in (
        ("probe", scores, selected_threshold),
        ("recomputed", np.concatenate([s["recomputed"] for s in scenes]).astype(float), 0.5),
        ("upper", np.concatenate([s["upper"] for s in scenes]).astype(float), 0.5),
    ):
        result = classification(prediction, truth)
        result["operating_threshold"] = threshold
        result["f1_operating"] = classification(prediction, truth, threshold)["f1_fixed"]
        result.update(metrics_with_ci(prediction, truth, scene_ids, weights, threshold))
        result["precision"] = float((truth & (prediction >= threshold)).sum() / max(1, (prediction >= threshold).sum()))
        result["recall"] = float((truth & (prediction >= threshold)).sum() / truth.sum())
        results[key] = result

    abs_arc = np.abs(arcs[truth] - ground_arcs[truth])
    arc_counts = np.bincount(scene_ids[truth], minlength=len(scenes))
    arc_sums = np.stack([np.bincount(scene_ids[truth], weights=abs_arc[:, i], minlength=len(scenes))
                         for i in range(2)], axis=1)
    results["probe"]["arc_mae"] = abs_arc.mean(axis=0).tolist()
    results["probe"]["arc_mae_ci95"] = np.quantile((weights @ arc_sums) / (weights @ arc_counts)[:, None],
                                                   [.025, .975], axis=0).T.tolist()

    def points_summary(errors):
        medians = []
        for counts in weights:
            sample = [np.tile(error, number) for error, number in zip(errors, counts) if number and len(error)]
            if sample:
                medians.append(np.median(np.concatenate(sample)))
        flat = np.concatenate(errors)
        return {"point_error_median_m": float(np.median(flat)) if flat.size else None,
                "point_error_ci95_m": np.quantile(medians, [.025, .975]).tolist() if medians else None,
                "matched_pairs": len(flat)}

    predicted_rows, probe_errors = [], []
    for i, scene in enumerate(scenes):
        scene_scores = scores[scene_ids == i]
        scene_arcs = arcs[scene_ids == i]
        predicted = scene_scores >= selected_threshold
        false_indices = np.flatnonzero(predicted & ~scene["target"])
        rows, cols = scene["edges"]
        errors = []
        for j in np.flatnonzero(predicted & scene["target"]):
            left, right = rows[j], cols[j]
            hit = scene["truth_pairs"][min(left, right), max(left, right)]
            lanes = scene["rebuilt_lanes"]
            left_point = arc_point(lanes[left], scene_arcs[j, 0])
            right_point = arc_point(lanes[right], scene_arcs[j, 1])
            errors.append(float(np.linalg.norm((left_point + right_point) / 2 - [hit["x"], hit["y"]])))
        probe_errors.append(np.array(errors))
        predicted_rows.append({"file": scene["file"], "edges": len(predicted), "true": int(scene["target"].sum()),
                               "predicted": int(predicted.sum()), "false_positives": len(false_indices),
                               "false_edges": [{"edge": scene["edges"][:, j].tolist(),
                                                "score": float(scene_scores[j])} for j in false_indices]})
    results["recomputed"].update(points_summary([np.asarray(s["point_errors"]) for s in scenes]))
    results["probe"].update(points_summary(probe_errors))
    results["probe"]["matched_directed_edges"] = results["probe"].pop("matched_pairs")
    results["upper"].update({"point_error_median_m": 0.0, "point_error_ci95_m": [0.0, 0.0],
                             "matched_pairs": int(truth.sum()) // 2})
    return results, predicted_rows


def write_report(path, result):
    rows = result["scenes"]
    stats = result["metrics"]
    lines = [
        "# Phase 2 冻结交叉探针结果",
        "",
        (
            f"独立测试集 {len(rows)} 场景。冻结探针训练使用 {result['train_scenes']} 场景，"
            f"第 {result['best_epoch']} 轮权重。阈值预先在开发评估集固定，测试集只评估一次。"
            if result.get("confirmation")
            else f"训练 {result['train_scenes']} 场景，评估 {len(rows)} 场景。种子 {result['seed']}。"
            f"训练 {result['epochs']} 轮，以评估 PR-AUC 选中第 {result['best_epoch']} 轮。"
            "训练每次重参数化，评估用 μ。探针阈值在同一评估集上选择，最优 F1 属探索性结果。"
        ),
        "",
        "| 路径 | PR-AUC（AP） | F1（所用阈值） | F1（0.5） | 精确率 / 召回率 | 弧长 MAE t1 / t2 | 交点误差中位数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    def interval(value, bounds):
        return f"{value:.4f} [{bounds[0]:.4f}, {bounds[1]:.4f}]" if value is not None else "—"

    for key, name in (("probe", "冻结探针"), ("recomputed", "重建折线重算"), ("upper", "真值折线重算")):
        row = stats[key]
        score = row["f1_operating"]
        arc = " / ".join(interval(v, ci) for v, ci in zip(row.get("arc_mae", []), row.get("arc_mae_ci95", [])))
        point = interval(row["point_error_median_m"], row["point_error_ci95_m"])
        lines.append(f"| {name} | {interval(row['ap'], row['ap_ci95'])} | {interval(score, row['f1_ci95'])} | "
                     f"{row['f1_fixed']:.4f} | {row['precision']:.4f} / {row['recall']:.4f} | {arc or '—'} | {point} m |")
    threshold = stats["probe"]["operating_threshold"]
    lines.extend([
        "", "方括号为 95% 场景级 bootstrap 区间，重采样时固定训练轮次和阈值。"
        f"探针所用阈值 {threshold:.6f}。重算使用二元分数，PR-AUC 为阶梯 AP。",
        f"重算在 {stats['recomputed']['matched_pairs']} 个匹配无向车道对上计算位置误差。"
        f"探针在 {stats['probe']['matched_directed_edges']} 个命中的有向边上，用重建车道对应弧长两点的中点计算误差。"
        "弧长 MAE 覆盖所有真值正边。真值重算为标签一致性检查。",
        "", f"官方 checkpoint SHA-256 为 `{result['official_checkpoint_sha256']}`。"
        "核对了首个 optimizer step 和训练结束时冻结权重哈希，官方文件哈希在运行前后匹配。",
        "", "## 逐场景正边率", "", "| 场景 | 有向边 | 真值 | 探针 | 假阳性 |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(f"| {row['file']} | {row['edges']} | {row['true']/row['edges']:.2%} | "
                     f"{row['predicted']/row['edges']:.2%} | {row['false_positives']} |")
    lines.extend(["", "## 假阳性最多的五个场景", ""])
    for row in sorted(rows, key=lambda x: -x["false_positives"])[:5]:
        edges = ", ".join(f"{hit['edge'][0]}→{hit['edge'][1]} ({hit['score']:.3f})" for hit in row["false_edges"])
        lines.append(f"- `{row['file']}` · {row['false_positives']} 条 · {edges or '无'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=HERE / "labels")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--arc-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    split = json.loads((args.labels / "split.json").read_text(encoding="utf-8"))
    assert not {r["source_shard"] for r in split["train"]} & {r["source_shard"] for r in split["eval"]}
    official_hash = file_hash(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["hyper_parameters"]["cfg"]
    model = AutoEncoder(cfg.model)
    model.load_state_dict({key.removeprefix("model."): value for key, value in checkpoint["state_dict"].items()})
    del checkpoint
    model.requires_grad_(False).eval().to(device)
    frozen = state_hash(model)
    samples = {}
    for key in ("train", "eval"):
        files = [row["file"] for row in split[key]]
        samples[key] = ProbeScenes(cfg.dataset, files, Path(split["data_dir"]), args.labels)
    train_batches = prepare_batches(model, samples["train"], args.batch_size, device, True, args.seed)
    eval_batches = prepare_batches(model, samples["eval"], args.batch_size, device, False, args.seed)
    eval_features, scenes = prepare_eval(model, eval_batches, samples["eval"])
    del eval_batches
    truth = np.concatenate([scene["target"] for scene in scenes])
    print(f"Prepared {len(samples['train'])} training and {len(scenes)} evaluation scenes", flush=True)

    savedir = args.output / "probe_checkpoints"
    savedir.mkdir(parents=True, exist_ok=True)
    probe = Probe(args.hidden).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_ap, best_epoch = -1.0, 0
    log = []
    for epoch in range(1, args.epochs + 1):
        probe.train()
        loss_total, edge_total = 0.0, 0
        for index in torch.randperm(len(train_batches)).tolist():
            batch, (agent_mu, lane_mu, agent_logvar, lane_logvar) = train_batches[index]
            features, _ = decode(model, batch, (reparameterize(agent_mu, agent_logvar),
                                                 reparameterize(lane_mu, lane_logvar)))
            target = batch[EDGE].cross
            logits, arc = probe(features)
            bce = F.binary_cross_entropy_with_logits(logits, target)
            arc_loss = ((arc - batch[EDGE].arc).abs().mean(dim=1) * target).sum() / target.sum().clamp(min=1)
            loss = bce + args.arc_weight * arc_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if not log and not edge_total:
                assert state_hash(model) == frozen and all(p.grad is None for p in model.parameters())
            loss_total += loss.item() * len(target)
            edge_total += len(target)

        scheduler.step()
        scores, arcs = predict(probe, eval_features)
        score = classification(scores, truth)
        arc_target = np.concatenate([scene["arc"] for scene in scenes])
        row = {"epoch": epoch, "loss": loss_total / edge_total,
               "arc_mae": np.abs(arcs[truth] - arc_target[truth]).mean(axis=0).tolist(), **score}
        log.append(row)
        with (savedir / "training.jsonl").open("a" if epoch > 1 else "w", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if score["ap"] > best_ap:
            best_ap, best_epoch = score["ap"], epoch
            torch.save({"state_dict": probe.state_dict(), "epoch": epoch, "hidden": args.hidden, "seed": args.seed},
                       savedir / "best.pt")
        if epoch - best_epoch >= args.patience:
            break

    assert file_hash(args.checkpoint) == official_hash and state_hash(model) == frozen
    probe.load_state_dict(torch.load(savedir / "best.pt", map_location=device, weights_only=True)["state_dict"])
    scores, arcs = predict(probe, eval_features)
    results, rows = final_metrics(scenes, scores, arcs, args.seed, args.bootstrap)
    run = {"metrics": results, "scenes": rows, "train_scenes": len(samples["train"]),
           "epochs": len(log), "best_epoch": best_epoch, "seed": args.seed, "hidden": args.hidden,
           "bootstrap_replicates": args.bootstrap, "seconds": time.monotonic() - started,
           "official_checkpoint_sha256": official_hash, "frozen_state_sha256": frozen,
           "split_sha256": file_hash(args.labels / "split.json")}
    (args.output / "results.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    write_report(args.output / "RESULTS.md", run)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
