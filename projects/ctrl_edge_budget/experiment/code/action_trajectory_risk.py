"""Replicate posterior calibration and test trajectory-level posterior decoding."""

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
import audit


ARMS = ('native_argmax', 'geometry_argmax', 'native_token_medoid', 'geometry_token_medoid',
        'native_trajectory_medoid', 'geometry_trajectory_medoid')
SAMPLES = 128
K_MEDOID = 8


def integrate(tokens, origin, vocabulary):
    sequence = np.repeat(origin[None, :], len(tokens), axis=0)
    output = []
    for step in tokens.T:
        sequence = audit.forward_k_disks(sequence, step, vocabulary, audit.DT, np.ones(len(tokens)))
        output.append(sequence[:, :2])
    return np.stack(output, axis=1)


def decode(probabilities, distance, origin, target, vocabulary, uniforms):
    argmax = probabilities.argmax(-1)
    cost = probabilities @ distance
    top = probabilities.topk(K_MEDOID).indices
    medoid = top.gather(1, cost.gather(1, top).argmin(1, keepdim=True))[:, 0]
    cdf = probabilities.double().cumsum(-1).cpu().numpy()
    cdf[:, -1] = 1.
    samples = np.stack([np.searchsorted(row, uniforms[:, i]) for i, row in enumerate(cdf)], axis=1)
    candidates = np.vstack((argmax.cpu().numpy(), medoid.cpu().numpy(), samples))
    trajectories = integrate(candidates, origin, vocabulary)
    sim = trajectories[2:]
    risk = np.linalg.norm(trajectories[:, None] - sim[None, :], axis=-1).mean((1, 2))
    energy = np.linalg.norm(sim - target[None, :], axis=-1).mean() - .5 * risk[2:].mean()
    outputs = (argmax, medoid, torch.as_tensor(candidates[risk.argmin()], device=argmax.device))
    return outputs, float(energy)


@torch.inference_mode()
def evaluate(model, raw, row, manifest, vocabulary, kernel, distance, alpha):
    first = manifest['first_frame']
    rank, start, end = (manifest[k] - first for k in
                        ('ranking_frame', 'evaluation_first_frame', 'ground_truth_last_frame'))
    packed = audit.prepare(raw, model, vocabulary, rank)
    ids = np.arange(2, len(raw['names']))
    logits = audit.predict(model, packed, ids, end)[start:end].cuda()
    full = logits.softmax(-1)
    geometry = full.lerp(full @ kernel, alpha)
    seed = int.from_bytes(hashlib.sha256(row['scene'].encode()).digest()[:8], 'little')
    uniforms = np.random.default_rng(seed).random((SAMPLES, end-start))
    ground = raw['actors'][1, start:end+1]
    trajectory_args = (distance, ground[0], ground[1:, :2], vocabulary, uniforms)
    results = {}
    for prefix, probabilities in (('native', full), ('geometry', geometry)):
        choices, energy = decode(probabilities, *trajectory_args)
        proper = probabilities.clamp_min(1e-30).log()
        labels = torch.as_tensor(packed[1][1, start:end], device='cuda')
        score = float(posterior.nll(probabilities, labels))
        for decoder, tokens in zip(('argmax', 'token_medoid', 'trajectory_medoid'), choices, strict=True):
            decision_logits = proper.scatter(1, tokens[:, None], 1.).cpu()
            result = audit.metrics(decision_logits, packed, raw, vocabulary, start, end)
            result.update(token_nll=score, sample_energy_m=energy)
            results[f'{prefix}_{decoder}'] = result
    return {'scene': row['scene'], 'stratum': row['relation_cohort'], 'arms': results,
            'visible': int(packed[0][1, start:end, -1].sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--frozen-calibration', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    calibration = audit.load(args.frozen_calibration)
    manifest_path = args.input / 'manifest.json'
    manifest = audit.load(manifest_path)
    ids = [row['scene'] for row in manifest['scenes']]
    if set(ids) & set(calibration['calibration_ids'] + calibration['evaluation_ids']):
        raise ValueError('Fresh development cohort overlaps prior data')
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    vocabulary_path = audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    if audit.digest(checkpoint) != audit.MODEL_HASH or audit.digest(vocabulary_path) != calibration['vocabulary_sha256']:
        raise ValueError('Published checkpoint or k-disks changed')
    chosen = calibration['selected_indices']['geometry']
    index, strength = divmod(chosen, len(posterior.STRENGTH))
    alpha = posterior.STRENGTH[strength]
    protocol = {'calibration_protocol_sha256': audit.digest(args.frozen_calibration),
                'manifest_sha256': audit.digest(manifest_path), 'checkpoint_sha256': audit.MODEL_HASH,
                'code_sha256': audit.digest(Path(__file__)), 'scene_names': ids, 'samples': SAMPLES,
                'alpha': alpha, 'kernel_index': index, 'closed_loop': False, 'confirmation': False}
    f = out / 'protocol.json'
    if f.exists() and audit.load(f) != protocol:
        raise ValueError('Resume protocol mismatch')
    if not f.exists():
        audit.save(f, protocol)
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    with vocabulary_path.open('rb') as handle:
        vocabulary = np.asarray(pickle.load(handle)['V'])
    distance, kernels, _, _ = posterior.kernels(posterior.corners(
        torch.as_tensor(vocabulary, dtype=torch.float32, device='cuda')))
    rows = []
    for row in manifest['scenes']:
        file = out / f'{row["scene"]}.json'
        if file.exists():
            result = audit.load(file)
        else:
            packed = args.input / row['file']
            if audit.digest(packed) != row['packed_sha256']:
                raise ValueError(f'Bad packed record: {packed}')
            with np.load(packed) as raw:
                result = evaluate(model, dict(raw), row, manifest, vocabulary, kernels[index], distance, alpha)
            audit.save(file, result)
        rows.append(result)
        print(f'{len(rows)}/{len(ids)} {row["relation_cohort"]} {row["scene"]}', flush=True)
    keys = [k for k, v in rows[0]['arms']['native_argmax'].items() if isinstance(v, float)]
    values = {a: np.array([[row['arms'][a][k] for k in keys] for row in rows]) for a in ARMS}
    means = {a: dict(zip(keys, arr.mean(0).tolist(), strict=True)) for a, arr in values.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    contrasts = {}
    for arm in ARMS[1:]:
        delta = (values[arm] - values['native_argmax'])[draws].mean(1)
        contrasts[arm] = dict(zip(keys, np.quantile(delta, [.025, .975], axis=0).T.tolist(), strict=True))
    edges.table(out / 'three_line_table.html', means, '新开发集 · 轨迹后验决策')
    audit.save(out / 'completion.json', {'scenes': len(rows), 'means': means, 'ci95_vs_native': contrasts,
                                        'visible_all': sum(row['visible']==10 for row in rows),
                                        'runtime_s': time.perf_counter()-started,
                                        'peak_gpu_mib': torch.cuda.max_memory_allocated()/2**20})
    print({a: (m['ade_m'], m['token_nll']) for a, m in means.items()}, flush=True)


if __name__ == '__main__':
    main()
