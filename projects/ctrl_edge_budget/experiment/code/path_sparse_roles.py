"""Test whether role-specific, late-layer history budgets preserve the native policy."""

import argparse
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit
from path_audit import js_rows


ARMS = ('nearest_state_action', 'influence_state_action', 'typed_state_action',
        'influence_all_roles', 'influence_all_layers')


@torch.inference_mode()
def run(model, scene, raw, cache, scored, vocab):
    rank, start, stop = (int(cache[name]) for name in ('rank', 'start', 'end'))
    inputs = audit.prepare(raw, model, vocab, rank)
    candidates = np.arange(2, len(raw['names']))
    lookup = {str(key): i for i, key in enumerate(raw['names'])}
    anchor = raw['actors'][:, rank, :2]
    nearest = candidates[np.argsort(np.linalg.norm(anchor[candidates] - anchor[1], axis=1), kind='stable')[:audit.K]]
    influence = [lookup[key] for key in scored['edge_tracks']]
    typed = [lookup[key] for key in scored['graph_tracks']]
    schemes = ((nearest, (0, 2), (2, 3)), (influence, (0, 2), (2, 3)), (typed, (0, 2), (2, 3)),
               (influence, (0, 1, 2), (2, 3)), (influence, (0, 2), (0, 1, 2, 3)))
    slots = len(inputs[2])
    n = slots * stop * 3
    initial = model.decoder.causal_mask[:n, :n]
    token = torch.arange(n, device=initial.device)
    slot, frame, role = token // 3 % slots, token // (3 * slots), token % 3
    historical = (slot[:, None] == 1) & (frame[None, :] < frame[:, None])
    baseline = torch.from_numpy(cache['full'][start:stop])
    results = {'full': scored['arms']['all'], 'two_vehicle_influence': scored['arms']['edge_keep']}
    for name, (preserved, roles, layer_ids) in zip(ARMS, schemes, strict=True):
        masked = np.setdiff1d(candidates, preserved)
        source = torch.isin(slot, torch.as_tensor(masked, device=initial.device))
        roles = torch.isin(role, torch.as_tensor(roles, device=initial.device))
        mask = initial.masked_fill(historical & (source & roles)[None, :], float('-inf'))
        def gate(module, args, kwargs):
            return args, {**kwargs, 'tgt_mask': mask, 'tgt_is_causal': False}
        layers = model.decoder.transformer_decoder.layers
        hooks = [layers[i].register_forward_pre_hook(gate, with_kwargs=True) for i in layer_ids]
        try:
            prediction = audit.predict(model, inputs, candidates, stop)[start:stop]
        finally:
            for h in hooks:
                h.remove()
        results[name] = {**audit.metrics(prediction, inputs, raw, vocab, start, stop),
                         'late_jsd': float(np.mean(js_rows(baseline, prediction))),
                         'retained_source_tracks': [str(raw['names'][i]) for i in preserved]}
    return {'scene': scene, 'arms': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'cache', 'output'):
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
    manifest = audit.load(args.input / 'manifest.json')
    ref = audit.load(args.cache / 'protocol.json')
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if (audit.digest(checkpoint) != ref['checkpoint_sha256'] or
            audit.digest(args.input / 'manifest.json') != ref['manifest_sha256']):
        raise ValueError('Data or checkpoint changed')
    protocol = {'code_sha256': audit.digest(Path(__file__)), 'prior_protocol_sha256': audit.digest(args.cache / 'protocol.json'),
                'budget': audit.K, 'closed_loop': False, 'confirmation': False}
    path = out / 'protocol.json'
    if path.exists() and audit.load(path) != protocol:
        raise ValueError('Resume protocol mismatch')
    if not path.exists():
        audit.save(path, protocol)
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    rows = []
    for item in manifest['scenes']:
        name = item['scene']
        if name not in ref['scene_names']:
            continue
        output = out / f'{name}.json'
        if output.exists():
            metrics = audit.load(output)
        else:
            data_path = args.input / item['file']
            if audit.digest(data_path) != item['packed_sha256']:
                raise ValueError(f'Changed input: {name}')
            with np.load(data_path) as raw, np.load(args.cache / f'{name}.npz') as cache:
                metrics = run(model, name, dict(raw), dict(cache), audit.load(args.cache / output.name), vocab)
            audit.save(output, metrics)
        rows.append(metrics)
        print(f'{len(rows)}/{len(ref["scene_names"])} {name}', flush=True)
    keys = ('late_jsd', 'token_nll', 'ade_m', 'fde_m', 'accel_w1_m_s2', 'centerline_over_2_5_pct')
    arms = rows[0]['arms']
    vectors = {a: np.array([[r['arms'][a][k] for k in keys] for r in rows]) for a in arms}
    means = {a: dict(zip(keys, vec.mean(axis=0).tolist(), strict=True)) for a, vec in vectors.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    comparisons = [('influence_state_action', a) for a in ('full', 'nearest_state_action',
                   'typed_state_action', 'influence_all_roles', 'influence_all_layers', 'two_vehicle_influence')]
    ci = {f'{a}-{b}': dict(zip(keys, np.quantile((vectors[a]-vectors[b])[draws].mean(1),
                                               [.025, .975], axis=0).T.tolist(), strict=True)) for a, b in comparisons}
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>按角色限制晚层历史图</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:8px;text-align:right}</style><h1>按角色限制晚层历史图</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in arms) +
        '</tr></thead><tbody>' + ''.join(f'<tr><th>{k}</th>' + ''.join(
            f'<td>{means[a][k]:.6g}</td>' for a in arms) + '</tr>' for k in keys) + '</tbody></table>',
        encoding='utf-8')
    audit.save(out / 'completion.json', {'means': means, 'paired_ci95': ci, 'scenes': len(rows),
                                        'elapsed_seconds': time.perf_counter() - started,
                                        'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20})
    print({a: means[a]['token_nll'] for a in arms}, flush=True)


if __name__ == '__main__':
    main()
