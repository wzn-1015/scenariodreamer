"""Frozen CtRL-Sim history ablation and directed attention-edge pilot."""

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.stats import spearmanr, wasserstein_distance
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from datasets.waymo.dataset_ctrl_sim import CtRLSimDataset
from models.ctrl_sim import CtRLSim
from utils.data_container import CtRLSimData
from utils.geometry import normalize_agents
from utils.k_disks_helpers import forward_k_disks, inverse_k_disks


ARMS = ('all', 'nearest', 'displacement', 'counterfactual', 'graph', 'shuffled',
        'graph_attention', 'shuffled_attention')
MODEL_HASH = '8ed2d3a0546a06907f797224492c44b38013ae804af1de0fe9991814d12d0062'
K = 2
DT = .1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.rename(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare(record, model, vocab, anchor):
    actors = record['actors']
    cfg = model.cfg.dataset
    field = {'center': actors[0, anchor, :2].copy(), 'yaw': actors[0, anchor, 4].copy()}
    count, length, _ = actors.shape
    normalized = normalize_agents(actors.copy(), field)
    states = np.zeros((cfg.max_num_agents, length, 9), dtype=np.float32)
    states[:count, :, :7] = normalized[:, :, :7]
    states[0, :, 7] = 1.
    visible = (actors[:, :, -1] > 0) & (np.abs(normalized[:, :, :2]).max(-1) < cfg.fov / 2)
    states[:count, :, -1] = visible
    states[:count] *= visible[..., None]
    tokens = np.zeros((cfg.max_num_agents, length), dtype=np.int64)
    for i, series in enumerate(actors):
        valid, = np.nonzero(visible[i, :-1] & (series[1:, -1] > 0))
        for time_index in valid:
            tokens[i, time_index] = inverse_k_disks(series[time_index], series[time_index + 1], vocab).item()
    kinds = -np.ones((cfg.max_num_agents, 5), dtype=np.float32)
    kinds[:count] = np.eye(5, dtype=np.float32)[1]
    dataset = object.__new__(CtRLSimDataset)
    dataset.cfg = cfg
    lanes, lane_mask = dataset.get_normalized_lanes_in_fov(record['lanes'].copy(), field)
    lane_input = np.concatenate((np.where(lane_mask[..., None], lanes, 0.), lane_mask[..., None]), axis=-1)
    return (states, tokens, kinds, lane_input.astype(np.float32))


def predict(model, packed, indices, stop, bias=None):
    states, tokens, kinds, lanes = packed
    states = states[:, :stop].copy()
    tokens = tokens[:, :stop].copy()
    kinds = kinds.copy()
    retained = np.isin(np.arange(len(kinds)), [0, 1, *indices])
    states[~retained] = 0.
    tokens[~retained] = 0
    kinds[~retained] = -1.
    rtgs = np.where(states[..., -1:] > 0, model.cfg.dataset.rtg_discretization - 1, 0)
    values = {'agent_states': states, 'agent_types': kinds, 'actions': tokens, 'rtgs': rtgs,
              'rtg_mask': states[:, :, -1:],
              'timesteps': np.broadcast_to(np.arange(stop)[None, :, None], (*states.shape[:2], 1)).copy()}
    d = CtRLSimData({'agent': {key: torch.from_numpy(v)[None].cuda() for key, v in values.items()},
                     'map': {'road_points': torch.from_numpy(lanes)[None].cuda()}})
    decoder = model.decoder
    original_mask = decoder.causal_mask
    size = 3 * len(kinds) * stop
    mask = original_mask[:size, :size]
    if bias is not None:
        # Directed edges change only focal-query attention to source-key tokens.
        node = torch.arange(size, device=mask.device).div(3, rounding_mode='floor') % len(kinds)
        weight = torch.zeros(len(kinds), device=mask.device)
        for index, value in bias.items():
            weight[index] = value
        mask = mask + (node[:, None] == 1) * weight[node][None, :]
    decoder.causal_mask = mask
    try:
        return model(d, eval=True)['action_preds'][0, 1].float().cpu()
    finally:
        decoder.causal_mask = original_mask


def relation(record, anchor, ids):
    a = record['actors']
    lanes = record['lanes']
    links = record['links']
    focal = a[1, anchor]
    current = a[ids, anchor]
    states = np.vstack((focal, current))
    distance = np.linalg.norm(states[:, None, None, :2] - lanes[None], axis=-1).min(-1)
    nearest = distance.argmin(-1)
    near_lane = distance[np.arange(len(states)), nearest] <= 3.
    delta = current[:, :2] - focal[:2]
    velocity = current[:, 2:4] - focal[2:4]
    tca = (-np.sum(delta * velocity, axis=1) / np.maximum(np.sum(velocity**2, axis=1), .1)).clip(0., 3.)
    closest = np.linalg.norm(delta + velocity * tca[:, None], axis=1)
    alignment = np.cos(current[:, 4] - focal[4])
    following = near_lane[0] & near_lane[1:] & (alignment >= .7) & (
        (nearest[0] == nearest[1:]) | ((links[nearest[0], nearest[1:]] & 1) > 0))
    adjacent = near_lane[0] & near_lane[1:] & ((links[nearest[0], nearest[1:]] & 2) > 0)
    crossing = (tca > .25) & (closest < 5.) & (np.abs(alignment) < .7)
    kinds = np.select((crossing, following, adjacent), ('crossing', 'following', 'adjacent'), default='other')
    weight = np.select((crossing, following, adjacent), (1.5, 1.3, 1.15), default=.7)
    return kinds, weight, np.linalg.norm(delta, axis=1)


def jsd(p, q):
    lp, lq = p.log_softmax(-1), q.log_softmax(-1)
    lm = torch.logaddexp(lp, lq) - np.log(2.)
    return float(.5 * ((lp.exp() * (lp - lm)).sum() + (lq.exp() * (lq - lm)).sum()))


def probe(model, packed, ids, anchor):
    full = predict(model, packed, ids, anchor + 1)[-1]
    return full, np.array([jsd(full, predict(model, packed, ids[ids != i], anchor + 1)[-1]) for i in ids])


def orientation_delta(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def centerline_distance(points, lanes):
    a = lanes[:, :-1].reshape(-1, 2)
    v = np.diff(lanes, axis=1).reshape(-1, 2)
    d = points[:, None] - a
    frac = (np.sum(d * v, axis=-1) / np.maximum(np.sum(v**2, axis=-1), 1e-8)).clip(0, 1)
    return np.linalg.norm(d - frac[..., None] * v, axis=-1).min(-1)


def metrics(logits, packed, raw, vocab, start, end):
    target = raw['actors'][1, start:end + 1]
    tokens = logits.argmax(-1).numpy()
    truth = torch.as_tensor(packed[1][1, start:end])
    nll = float(torch.nn.functional.cross_entropy(logits, truth))
    # Each logits row conditions on the recorded past at that time. Integrate its
    # decoded local motion for a trajectory metric, never feeding it back to CtRL-Sim.
    path = [target[0].copy()]
    for token in tokens:
        path.append(forward_k_disks(path[-1][None], np.array([token]), vocab, DT, np.ones(1))[0])
    path = np.asarray(path)
    error = np.linalg.norm(path[1:, :2] - target[1:, :2], axis=-1)
    one_step = forward_k_disks(target[:-1], tokens, vocab, DT, np.ones(len(tokens)))
    road = centerline_distance(path[1:, :2], raw['lanes'])
    def motion(track):
        speed = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1) / DT
        acceleration = (speed[3:] - speed[:-3]) / (.3)
        yaw = np.abs(orientation_delta(np.diff(track[:, 4]))) / DT
        return speed, acceleration, yaw
    x, accel, yaw = motion(path)
    y, ref_accel, ref_yaw = motion(target)
    return {'ade_m': float(error.mean()), 'fde_m': float(error[-1]),
            'one_step_mae_m': float(np.linalg.norm(one_step[:, :2] - target[1:, :2], axis=-1).mean()),
            'token_nll': nll, 'centerline_m': float(road.mean()), 'centerline_over_2_5_pct': float(100 * (road > 2.5).mean()),
            'over_6m_s2_pct': float(100 * (abs(accel) > 6.).mean()),
            'yaw_p95_rad_s': float(np.quantile(yaw, .95)), 'speed_w1_m_s': float(wasserstein_distance(x, y)),
            'accel_w1_m_s2': float(wasserstein_distance(accel, ref_accel)),
            'yaw_w1_rad_s': float(wasserstein_distance(yaw, ref_yaw)),
            'trajectory': path[:, :5].tolist(), 'argmax_tokens': tokens.tolist()}


@torch.inference_mode()
def run_case(raw, manifest, model, vocab, audit_identity):
    first = manifest['first_frame']
    rank = manifest['ranking_frame'] - first
    start = manifest['evaluation_first_frame'] - first
    end = manifest['ground_truth_last_frame'] - first
    packed = prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['actors']))
    early, scores = probe(model, packed, ids, rank)
    late, late_scores = probe(model, packed, ids, start)
    kinds, weight, distance = relation(raw, rank, ids)
    shuffled = weight.copy()
    near_order = np.argsort(distance, kind='stable')
    for index in range(0, len(near_order), 4):
        group = near_order[index:index + 4]
        shuffled[group] = np.roll(weight[group], 1)
    displacement = np.linalg.norm(raw['actors'][ids, rank, :2] - raw['actors'][ids, rank - 10, :2], axis=1)
    def top(values):
        return ids[np.argsort(-values, kind='stable')[:K]]
    selections = {'all': ids, 'nearest': top(-distance), 'displacement': top(displacement),
                  'counterfactual': top(scores), 'graph': top(scores * weight), 'shuffled': top(scores * shuffled)}
    selections['graph_attention'] = selections['graph']
    selections['shuffled_attention'] = selections['graph']
    results = {}
    for arm in ARMS:
        selected = selections[arm]
        edges = None
        if arm in ('graph_attention', 'shuffled_attention'):
            factors = weight if arm == 'graph_attention' else shuffled
            edges = {int(i): float(np.log(factors[i - 2])) for i in selected}
        logits = predict(model, packed, selected, end, bias=edges)
        if arm == 'all':
            torch.testing.assert_close(logits[rank], early, atol=3e-4, rtol=2e-4)
            torch.testing.assert_close(logits[start], late, atol=3e-4, rtol=2e-4)
        if audit_identity and arm == 'graph':
            test = predict(model, packed, selected, end, bias=dict.fromkeys(selected, 0.))
            torch.testing.assert_close(test, logits, atol=1e-6, rtol=1e-6)
        results[arm] = {'neighbors': [str(raw['names'][i]) for i in selected],
                        'edge_bias': edges, **metrics(logits[start:end], packed, raw, vocab, start, end)}
    correlation = spearmanr(scores, late_scores).statistic
    return {'arms': results, 'focal_visible_eval_frames': int(packed[0][1, start:end, -1].sum()),
            'rank_spearman': None if not np.isfinite(correlation) else float(correlation),
            'rank_top2_overlap': len(set(top(scores)) & set(top(late_scores))) / K,
            'candidates': [{'track': str(raw['names'][i]), 'relation': str(kind), 'early_jsd': float(a),
                            'later_jsd': float(b), 'weight': float(w), 'sham_weight': float(s)}
                           for i, kind, a, b, w, s in zip(ids, kinds, scores, late_scores, weight, shuffled, strict=True)],
            'recorded_trajectory': raw['actors'][1, start:end + 1, :5].tolist()}


def report(rows, out):
    keys = [key for key, value in rows[0]['arms']['all'].items() if isinstance(value, float)]
    values = {arm: np.array([[row['arms'][arm][key] for key in keys] for row in rows]) for arm in ARMS}
    means = {arm: dict(zip(keys, matrix.mean(0).tolist(), strict=True)) for arm, matrix in values.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    contrasts = {}
    for first, second in (('counterfactual', 'nearest'), ('counterfactual', 'displacement'),
                          ('graph', 'counterfactual'), ('graph', 'shuffled'), ('graph_attention', 'graph'),
                          ('graph_attention', 'shuffled_attention')):
        interval = np.quantile((values[first] - values[second])[draws].mean(1), [.025, .975], axis=0)
        contrasts[f'{first}-{second}'] = dict(zip(keys, interval.T.tolist(), strict=True))
    summary = {'scenes': len(rows), 'means': means, 'paired_ci95': contrasts,
               'mean_top2_overlap': float(np.mean([row['rank_top2_overlap'] for row in rows])),
               'mean_rank_spearman': float(np.mean([row['rank_spearman'] for row in rows if row['rank_spearman'] is not None])),
               'relation_counts': dict(Counter(edge['relation'] for row in rows for edge in row['candidates'])),
               'graph_changed_selection': sum(row['arms']['graph']['neighbors'] != row['arms']['counterfactual']['neighbors'] for row in rows)}
    if not (out / 'three_line_table.html').exists():
        headers = ''.join(f'<th>{arm}</th>' for arm in ARMS)
        cells = ''.join('<tr><th>' + html.escape(key) + '</th>' + ''.join(f'<td>{means[arm][key]:.5f}</td>' for arm in ARMS)
                        + '</tr>' for key in keys)
        (out / 'three_line_table.html').write_text(
            '<!doctype html><meta charset="utf-8"><title>冻结 CtRL-Sim 离线关系消融</title>'
            '<style>body{font:16px system-ui;margin:32px}table{border-collapse:collapse;border-block:2px solid}'
            'thead{border-bottom:1px solid}td,th{text-align:right;padding:9px}</style>'
            '<h1>冻结 CtRL-Sim 离线关系消融</h1>'
            f'<p>{len(rows)} 个 AV2 开发场景，稀疏组各保留两辆候选车。所有组保留焦点车、记录自车和地图。</p>'
            '<table><thead><tr><th>指标</th>' + headers + '</tr></thead><tbody>' + cells + '</tbody></table>',
            encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--skip', type=int, default=0)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    checkpoint = ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    ckpt_hash = digest(checkpoint)
    if ckpt_hash != MODEL_HASH:
        raise ValueError('CtRL-Sim checkpoint hash mismatch')
    vocab_path = ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    with vocab_path.open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    manifest = load(args.input / 'manifest.json')
    selected = manifest['scenes'][args.skip:][:args.limit or None]
    protocol = {'manifest_sha256': digest(args.input / 'manifest.json'), 'checkpoint_sha256': ckpt_hash,
                'vocab_sha256': digest(vocab_path), 'script_sha256': digest(Path(__file__)),
                'scene_names': [item['scene'] for item in selected], 'budget': K, 'fixed_rtg': 'nominal max bin',
                'closed_loop': False, 'confirmation': False, 'device': torch.cuda.get_device_name()}
    path = out / 'protocol.json'
    if path.exists() and load(path) != protocol:
        raise ValueError('Resume would use a different protocol')
    if not path.exists():
        save(path, protocol)
    model = CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    if model.cfg.dataset.max_num_agents != 24 or len(vocab) != model.action_dim:
        raise ValueError('Input configuration differs from registered settings')
    rows = []
    for item in selected:
        source = args.input / item['file']
        if digest(source) != item['packed_sha256']:
            raise ValueError(f'Input hash mismatch: {source}')
        destination = out / f"{item['scene']}.json"
        if destination.exists():
            result = load(destination)
        else:
            with np.load(source) as handle:
                result = run_case(dict(handle), manifest, model, vocab, audit_identity=not rows)
            result['scene'] = item['scene']
            save(destination, result)
        rows.append(result)
        print(f"{len(rows)}/{len(selected)} {item['scene']} allADE={result['arms']['all']['ade_m']:.4f}", flush=True)
    result = report(rows, out)
    result.update({'elapsed_seconds': time.perf_counter() - start,
                   'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20})
    save(out / 'completion.json', result)
    print(json.dumps(result['means'], indent=2), flush=True)


if __name__ == '__main__':
    main()
