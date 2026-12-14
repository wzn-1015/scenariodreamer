"""Localize direct edge sensitivity across the frozen decoder layers."""

import argparse
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit
from path_audit import cut_mask, js_rows


ARMS = {'early_half': (0, 1), 'late_half': (2, 3), 'layer_0': (0,), 'layer_1': (1,),
        'layer_2': (2,), 'layer_3': (3,)}


@torch.inference_mode()
def evaluate(model, raw, old, logits, vocab, verify):
    rank, start, end = (int(logits[key]) for key in ('rank', 'start', 'end'))
    inputs = audit.prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['names']))
    lookup = {str(name): i for i, name in enumerate(raw['names'])}
    sources = [lookup[name] for name in old['edge_tracks']]
    limit = 3 * len(inputs[2]) * end
    gated = cut_mask(model.decoder.causal_mask[:limit, :limit], len(inputs[2]), sources)
    layers = model.decoder.transformer_decoder.layers
    reference = torch.from_numpy(logits['full'][start:end])
    def hook(module, args, kwargs):
        return args, {**kwargs, 'tgt_mask': gated, 'tgt_is_causal': False}
    def predict(selected):
        hooks = [layers[i].register_forward_pre_hook(hook, with_kwargs=True) for i in selected]
        try:
            return audit.predict(model, inputs, ids, end)[start:end]
        finally:
            for handle in hooks:
                handle.remove()
    if verify:
        every_layer = predict(tuple(range(len(layers))))
        expected = old['arms']['edge_cut']['late_jsd']
        np.testing.assert_allclose(np.mean(js_rows(reference, every_layer)), expected, rtol=1e-4, atol=1e-7)
    results = {'native': old['arms']['all'], 'all_layers': old['arms']['edge_cut']}
    for name, selected in ARMS.items():
        prediction = predict(selected)
        results[name] = {**audit.metrics(prediction, inputs, raw, vocab, start, end),
                         'late_jsd': float(np.mean(js_rows(reference, prediction)))}
    return {'scene': old['scene'], 'relation': old['relation'], 'arms': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest = audit.load(args.input / 'manifest.json')
    cached = audit.load(args.cache / 'protocol.json')
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if (cached['manifest_sha256'] != audit.digest(args.input / 'manifest.json') or
            cached['checkpoint_sha256'] != audit.digest(checkpoint)):
        raise ValueError('Data or checkpoint do not match the path audit')
    protocol = {'script_sha256': audit.digest(Path(__file__)), 'prior_protocol_sha256': audit.digest(args.cache / 'protocol.json'),
                'arms': {name: list(layers) for name, layers in ARMS.items()}, 'closed_loop': False, 'confirmation': False}
    file = out / 'protocol.json'
    if file.exists() and audit.load(file) != protocol:
        raise ValueError('Changed protocol')
    if not file.exists():
        audit.save(file, protocol)
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    rows = []
    for item in manifest['scenes']:
        name = item['scene']
        if name not in cached['scene_names']:
            continue
        output = out / f'{name}.json'
        if output.exists():
            row = audit.load(output)
        else:
            packed = args.input / item['file']
            if audit.digest(packed) != item['packed_sha256']:
                raise ValueError(f'Bad input: {name}')
            with np.load(packed) as raw, np.load(args.cache / f'{name}.npz') as logits:
                row = evaluate(model, dict(raw), audit.load(args.cache / output.name), dict(logits), vocab, verify=not rows)
            audit.save(output, row)
        rows.append(row)
        print(f'{len(rows)}/{len(cached["scene_names"])} {name}', flush=True)
    keys = ('late_jsd', 'token_nll', 'ade_m', 'fde_m', 'accel_w1_m_s2')
    arms = rows[0]['arms']
    values = {arm: np.array([[row['arms'][arm][key] for key in keys] for row in rows]) for arm in arms}
    means = {arm: dict(zip(keys, matrix.mean(0).tolist(), strict=True)) for arm, matrix in values.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    interval = np.quantile((values['late_half'] - values['early_half'])[draws].mean(1), [.025, .975], axis=0)
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>边影响的层定位</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:8px;text-align:right}</style><h1>边影响的层定位</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in arms) +
        '</tr></thead><tbody>' + ''.join(f'<tr><th>{k}</th>' + ''.join(
            f'<td>{means[a][k]:.6g}</td>' for a in arms) + '</tr>' for k in keys) + '</tbody></table>',
        encoding='utf-8')
    audit.save(out / 'completion.json', {'scenes': len(rows), 'means': means,
                                        'late_minus_early_ci95': dict(zip(keys, interval.T.tolist(), strict=True)),
                                        'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20,
                                        'elapsed_seconds': time.perf_counter() - started})
    print({name: means[name]['late_jsd'] for name in arms}, flush=True)


if __name__ == '__main__':
    main()
