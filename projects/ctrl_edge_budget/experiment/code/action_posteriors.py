"""Evaluate geometry and historical-motion alternatives on cached action posteriors."""

import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import action_edges as edges
import audit


STRENGTH = (.1, .25, .5)
TEMPS = (.75, .9, 1., 1.1, 1.25, 1.5)
METHODS = ('full', 'temperature', 'geometry', 'shuffled_geometry',
           'recent_motion', 'older_motion_control', 'posterior_medoid')


def corners(templates):
    box = templates.new_tensor([[-2.25, -.9], [-2.25, .9], [2.25, -.9], [2.25, .9]])
    theta = templates[..., 2, None]
    cx = theta.cos()*box[:, 0] - theta.sin()*box[:, 1] + templates[..., 0, None]
    cy = theta.sin()*box[:, 0] + theta.cos()*box[:, 1] + templates[..., 1, None]
    return torch.stack((cx, cy), dim=-1)


def distance(left, right):
    return (left[:, None] - right[None]).square().sum(-1).sqrt().mean(-1)


def kernels(vocab):
    d = distance(vocab, vocab)
    nearest_distances, nearest = d.topk(9, largest=False)
    nearest_distances, nearest = nearest_distances[:, 1:], nearest[:, 1:]
    sigma = float(nearest_distances[:, 0].median())
    if sigma <= 0:
        raise ValueError('Repeated or degenerate vocabulary')
    matrices = []
    for scale in (.6, 1.2):
        weights = (-.5 * (nearest_distances / (sigma*scale)).square()).softmax(-1)
        matrices.append(torch.zeros_like(d).scatter_(1, nearest, weights))
    rng = np.random.default_rng(20261211)
    shuffled = torch.as_tensor(rng.permutation(len(vocab)), device=vocab.device)
    return d, matrices, [matrix[shuffled][:, shuffled] for matrix in matrices], sigma


def history_prior(scene, start, end, vocab, older=False):
    target = scene['actors'][1]
    rows = []
    for t in range(start, end):
        final = t - 4 if older else t
        observed = target[final-3:final+1, :5]
        if len(observed) != 4:
            raise ValueError('Missing time history')
        dx, dy = np.median(np.diff(observed[:, :2], axis=0), axis=0)
        angle = target[t, 4]
        yaw = np.median(audit.orientation_delta(np.diff(observed[:, 4])))
        rows.append([dx*np.cos(angle)+dy*np.sin(angle), -dx*np.sin(angle)+dy*np.cos(angle), yaw])
    return distance(corners(torch.as_tensor(rows, device=vocab.device, dtype=vocab.dtype)), vocab)


def set_rows(manifest_dir, logits_dir):
    file = manifest_dir / 'manifest.json'
    manifest = audit.load(file)
    protocol = audit.load(logits_dir / 'protocol.json')
    if protocol['manifest_sha256'] != audit.digest(file) or protocol['checkpoint_sha256'] != audit.MODEL_HASH:
        raise ValueError('Cached input or checkpoint mismatch')
    index = {row['scene']: row for row in manifest['scenes']}
    records = []
    for name in protocol['scene_names']:
        path = manifest_dir / index[name]['file']
        if audit.digest(path) != index[name]['packed_sha256']:
            raise ValueError(f'Packed file changed: {name}')
        with np.load(path) as raw, np.load(logits_dir / f'{name}.npz') as cache:
            records.append((name, dict(raw), dict(cache)))
    return records


def options(record, kernel, sham, vocab):
    _, raw, cache = record
    start, end = int(cache['start']), int(cache['end'])
    scores = torch.as_tensor(cache['full'][start:end], device='cuda')
    p = scores.softmax(-1)
    rel = [history_prior(raw, start, end, vocab, older=old) for old in (False, True)]
    motions = [[(-.5 * (dist / sigma).square()).softmax(-1) for sigma in (.10, .22)] for dist in rel]
    def blend(others):
        return [p.lerp(other, alpha) for other in others for alpha in STRENGTH]
    return {
        'full': [p], 'temperature': [(scores/t).softmax(-1) for t in TEMPS],
        'geometry': blend([p @ k for k in kernel]),
        'shuffled_geometry': blend([p @ k for k in sham]),
        'recent_motion': blend(motions[0]), 'older_motion_control': blend(motions[1]),
    }


def nll(prob, labels):
    return -prob.gather(1, labels[:, None]).clamp_min(1e-30).log().mean()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fit-input', 'fit-cache', 'eval-input', 'eval-cache', 'output'):
        p.add_argument(f'--{name}', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    fit = set_rows(args.fit_input, args.fit_cache)
    test = set_rows(args.eval_input, args.eval_cache)
    if {name for name, _, _ in fit} & {name for name, _, _ in test}:
        raise ValueError('Calibration and evaluation share scene IDs')
    vocab_path = audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    with vocab_path.open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    c = corners(torch.as_tensor(vocab, dtype=torch.float32, device='cuda'))
    d, kernel, sham, median = kernels(c)
    assert all(torch.allclose(k.sum(-1), torch.ones_like(k[:, 0]), atol=2e-6)
               for k in (*kernel, *sham))
    loss = {}
    for record in fit:
        cache = record[2]
        start, end = int(cache['start']), int(cache['end'])
        labels = torch.as_tensor(cache['labels'][start:end], device='cuda').long()
        for arm, menu in options(record, kernel, sham, c).items():
            loss.setdefault(arm, []).append([float(nll(p, labels)) for p in menu])
    rank = {arm: int(np.argmin(np.mean(values, axis=0))) for arm, values in loss.items()}
    protocol = {'fit_checkpoint_protocol_sha256': audit.digest(args.fit_cache / 'protocol.json'),
                'eval_checkpoint_protocol_sha256': audit.digest(args.eval_cache / 'protocol.json'),
                'vocabulary_sha256': audit.digest(vocab_path), 'code_sha256': audit.digest(Path(__file__)),
                'calibration_ids': [name for name, _, _ in fit], 'evaluation_ids': [name for name, _, _ in test],
                'median_token_neighbor_distance_m': median, 'kernel_neighbors': 8, 'mixture_grid': STRENGTH,
                'temperature_grid': TEMPS, 'geometry_bandwidth_multipliers': [.6, 1.2],
                'motion_bandwidth_m': [.10, .22], 'selection_metric': 'prior cohort mean NLL',
                'closed_loop': False, 'confirmation': False, 'selected_indices': rank}
    protocol = json.loads(json.dumps(protocol))
    path = out / 'protocol.json'
    if path.exists() and audit.load(path) != protocol:
        raise ValueError('Changed output protocol')
    if not path.exists():
        audit.save(path, protocol)
    rows = []
    for record in test:
        name, raw, cache = record
        start, end = int(cache['start']), int(cache['end'])
        menu = options(record, kernel, sham, c)
        acts = {arm: entries[rank[arm]] for arm, entries in menu.items()}
        # Keep the raw posterior for scoring. Only the discrete decision changes.
        full = acts['full']
        cost = full @ d
        top = full.topk(8).indices
        medoid = top.gather(1, cost.gather(1, top).argmin(1, keepdim=True))
        scores = {}
        for arm in METHODS:
            posterior = full if arm == 'posterior_medoid' else acts[arm]
            stored = posterior.clamp_min(1e-30).log().cpu()
            decision = stored.clone()
            if arm == 'posterior_medoid':
                decision.scatter_(1, medoid.cpu(), 1.)
            labels = cache['labels'][None].repeat(2, axis=0)
            measured = audit.metrics(decision, (None, labels), raw, vocab, start, end)
            measured['token_nll'] = float(nll(posterior, torch.as_tensor(labels[1, start:end], device='cuda').long()))
            scores[arm] = measured
        rows.append({'scene': name, 'arms': scores})
        print(f'{len(rows)}/{len(test)} {name}', flush=True)
    keys = [k for k, value in rows[0]['arms']['full'].items() if isinstance(value, float)]
    values = {arm: np.array([[row['arms'][arm][k] for k in keys] for row in rows]) for arm in METHODS}
    means = {arm: dict(zip(keys, matrix.mean(0).tolist(), strict=True)) for arm, matrix in values.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    paired = {}
    for a, b in [(m, 'full') for m in METHODS[1:]] + [('geometry', 'shuffled_geometry'),
                                                       ('recent_motion', 'older_motion_control')]:
        interval = np.quantile((values[a]-values[b])[draws].mean(1), [.025, .975], axis=0)
        paired[f'{a}-{b}'] = dict(zip(keys, interval.T.tolist(), strict=True))
    edges.table(out / 'three_line_table.html', means, '动作概率几何与历史先验')
    audit.save(out / 'completion.json', {'means': means, 'paired_ci95': paired,
                                        'fit_nll_grid': {arm: np.mean(values, axis=0).tolist() for arm, values in loss.items()},
                                        'rows': rows, 'seconds': time.perf_counter() - started,
                                        'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20})
    print({k: (v['ade_m'], v['token_nll']) for k, v in means.items()}, flush=True)


if __name__ == '__main__':
    main()
