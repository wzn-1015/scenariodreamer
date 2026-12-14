"""Motion-constrained risk decoding using disjoint calibration data and cached logits."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import action_edges as edges
import action_posteriors as posterior
import action_trajectory_risk as risk
import audit


PENALTIES = (0., .025, .05, .1, .2, .4)


def dynamic_cost(traces, origin, steps, vocabulary, track, start):
    earlier = track[start-8:start+1]
    prior_v = np.linalg.norm(np.diff(earlier[:, :2], axis=0), axis=-1) / audit.DT
    prior_accel = np.abs(prior_v[3:]-prior_v[:-3]) / .3
    prior_yaw = np.abs(audit.orientation_delta(np.diff(earlier[:, 4]))) / audit.DT
    origin_xy = np.broadcast_to(origin[None, None, :2], (len(traces), 1, 2))
    v = np.linalg.norm(np.diff(np.concatenate((origin_xy, traces), axis=1), axis=1), axis=-1) / audit.DT
    accel = np.abs(v[:, 3:]-v[:, :-3]) / .3
    yaw = np.abs(vocabulary[steps, 2]) / audit.DT
    excess_acc = np.maximum(accel - max(2.5, np.quantile(prior_accel, .9)+.75), 0.).mean(1)
    excess_yaw = np.maximum(yaw - max(.20, np.quantile(prior_yaw, .9)+.05), 0.).mean(1)
    return excess_acc + 4.*excess_yaw


@torch.inference_mode()
def scene_scores(record, vocabulary, matrix, alpha):
    scene, raw, cache = record
    start, end = (int(cache[k]) for k in ('start', 'end'))
    full = torch.as_tensor(cache['full'][start:end], device='cuda').softmax(-1)
    pc = full.lerp(full @ matrix, alpha)
    observed = raw['actors'][1]
    truth = torch.as_tensor(cache['labels'][start:end], device='cuda')
    seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:8], 'little')
    uniform = np.random.default_rng(seed).random((risk.SAMPLES, end-start))
    cdf = pc.double().cumsum(-1).cpu().numpy()
    cdf[:, -1] = 1.
    samples = np.stack([np.searchsorted(row, uniform[:, i]) for i, row in enumerate(cdf)], axis=1)
    steps = np.vstack((full.argmax(-1).cpu().numpy(), pc.argmax(-1).cpu().numpy(), samples))
    origin = observed[start]
    traces = risk.integrate(steps, origin, vocabulary)
    dist = np.linalg.norm(traces[:, None]-traces[None, 2:], axis=-1).mean((1, 2))
    dyn = dynamic_cost(traces, origin, steps, vocabulary, observed, start)
    indices = {'native': 0, 'geometry_argmax': 1,
               **{f'penalty_{weight:g}': int(np.argmin(dist + weight*dyn)) for weight in PENALTIES}}
    packed = (None, cache['labels'][None].repeat(2, axis=0))
    result = {}
    for name, idx in indices.items():
        p = full if name == 'native' else pc
        decision = p.clamp_min(1e-30).log().cpu().scatter(1, torch.as_tensor(steps[idx,:,None]), 1.)
        scored = audit.metrics(decision, packed, raw, vocabulary, start, end)
        scored['token_nll'] = float(posterior.nll(p, truth))
        result[name] = scored
    return {'scene': scene, 'arms': result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('fit-input', 'fit-cache', 'eval-input', 'eval-cache', 'frozen-calibration', 'output'):
        p.add_argument(f'--{flag}', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    calibration = audit.load(args.frozen_calibration)
    fit = posterior.set_rows(args.fit_input, args.fit_cache)
    test = posterior.set_rows(args.eval_input, args.eval_cache)
    if ({row[0] for row in fit} != set(calibration['calibration_ids']) or
            {row[0] for row in test} != set(calibration['evaluation_ids'])):
        raise ValueError('Wrong calibration/evaluation cohort')
    file = audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    if audit.digest(file) != calibration['vocabulary_sha256']:
        raise ValueError('Changed vocabulary')
    with file.open('rb') as handle:
        vocabulary = np.asarray(pickle.load(handle)['V'])
    _, kernels, _, _ = posterior.kernels(posterior.corners(torch.as_tensor(vocabulary, dtype=torch.float32, device='cuda')))
    index, weight = divmod(calibration['selected_indices']['geometry'], len(posterior.STRENGTH))
    parameters = (vocabulary, kernels[index], posterior.STRENGTH[weight])
    fit_rows = [scene_scores(row, *parameters) for row in fit]
    keys = ('ade_m', 'fde_m', 'token_nll', 'accel_w1_m_s2', 'yaw_w1_rad_s', 'over_6m_s2_pct')
    def matrix(rows, arm):
        return np.array([[row['arms'][arm][key] for key in keys] for row in rows])
    arms = fit_rows[0]['arms'].keys()
    fit_means = {arm: matrix(fit_rows, arm).mean(0) for arm in arms}
    native = fit_means['native']
    eligible = [a for a in arms if a.startswith('penalty_') and (fit_means[a][3:5] <= native[3:5]).all()]
    winner = min(eligible, key=lambda a: fit_means[a][0]) if eligible else 'geometry_argmax'
    params = audit.digest(args.frozen_calibration)
    protocol = {'source_sha256': audit.digest(Path(__file__)), 'frozen_calibration_sha256': params,
                'selected': winner, 'eligible': eligible, 'penalties': PENALTIES,
                'calibration_rule': 'minimum ADE only among penalties passing native acceleration/yaw W1 bounds',
                'closed_loop': False, 'confirmation': False}
    protocol = json.loads(json.dumps(protocol))
    proc_path = out / 'protocol.json'
    if proc_path.exists() and audit.load(proc_path) != protocol:
        raise ValueError('Changed protocol')
    if not proc_path.exists():
        audit.save(proc_path, protocol)
    rows = [scene_scores(row, *parameters) for row in test]
    named = {'native': 'native', 'geometry_argmax': 'geometry_argmax', 'unconstrained': 'penalty_0',
             'selected_dynamics': winner}
    data = {name: matrix(rows, arm) for name, arm in named.items()}
    means = {a: dict(zip(keys, v.mean(0).tolist(), strict=True)) for a, v in data.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    contrasts = {name: dict(zip(keys, np.quantile((v-data['native'])[draws].mean(1), [.025,.975], axis=0).T.tolist(),
                                 strict=True)) for name, v in data.items()}
    edges.table(out / 'three_line_table.html', means, '按自然性约束的后验轨迹解码')
    audit.save(out / 'completion.json', {'means': means, 'ci95_vs_native': contrasts, 'selected': winner,
                                        'fit_means': {a: dict(zip(keys, v.tolist(), strict=True)) for a, v in fit_means.items()},
                                        'rows': rows, 'seconds': time.perf_counter()-start})
    print(json.dumps({'selected': winner, 'means': means}, indent=2), flush=True)


if __name__ == '__main__':
    main()
