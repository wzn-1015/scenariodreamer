"""Isolate which historical token roles carry the measured incoming-edge signal."""

import argparse
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit
from path_audit import js_rows


ROLES = {'historical_state': (0, 'past'), 'historical_action': (2, 'past'),
         'historical_rtg': (1, 'past'), 'same_frame_state': (0, 'same')}


@torch.inference_mode()
def run(model, raw, old, logits, vocab):
    rank, start, end = (int(logits[k]) for k in ('rank', 'start', 'end'))
    inputs = audit.prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['names']))
    lookup = {str(name): i for i, name in enumerate(raw['names'])}
    source = torch.as_tensor([lookup[name] for name in old['edge_tracks']], device='cuda')
    original = model.decoder.causal_mask
    token = torch.arange(len(original), device=original.device)
    slot = token // 3 % len(inputs[2])
    frame = token // (3 * len(inputs[2]))
    direct = (slot[:, None] == 1) & torch.isin(slot, source)[None, :]
    horizons = {'past': frame[None, :] < frame[:, None], 'same': frame[None, :] == frame[:, None]}
    reference = torch.from_numpy(logits['full'][start:end])
    results = {'native': old['arms']['all'], 'all_history_roles': old['arms']['edge_cut']}
    for name, (role, condition) in ROLES.items():
        changes = direct & horizons[condition] & (token[None, :] % 3 == role)
        model.decoder.causal_mask = original.masked_fill(changes, float('-inf'))
        try:
            prediction = audit.predict(model, inputs, ids, end)[start:end]
        finally:
            model.decoder.causal_mask = original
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
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest = audit.load(args.input / 'manifest.json')
    cached = audit.load(args.cache / 'protocol.json')
    if cached['manifest_sha256'] != audit.digest(args.input / 'manifest.json'):
        raise ValueError('Cached rows are for another manifest')
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if cached['checkpoint_sha256'] != audit.digest(checkpoint):
        raise ValueError('Checkpoint does not match cached outputs')
    protocol = {'code_sha256': audit.digest(Path(__file__)), 'cache_sha256': audit.digest(args.cache / 'protocol.json'),
                'budget': audit.K, 'closed_loop': False, 'confirmation': False}
    if (out / 'protocol.json').exists():
        if audit.load(out / 'protocol.json') != protocol:
            raise ValueError('Resume protocol differs')
    else:
        audit.save(out / 'protocol.json', protocol)
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    rows = []
    for item in manifest['scenes']:
        name = item['scene']
        if name not in cached['scene_names']:
            continue
        path = out / f'{name}.json'
        if path.exists():
            row = audit.load(path)
        else:
            packed = args.input / item['file']
            if audit.digest(packed) != item['packed_sha256']:
                raise ValueError(f'Bad input hash for {name}')
            with np.load(packed) as raw, np.load(args.cache / f'{name}.npz') as logits:
                row = run(model, dict(raw), audit.load(args.cache / f'{name}.json'), dict(logits), vocab)
            audit.save(path, row)
        rows.append(row)
        print(f'{len(rows)}/{len(cached["scene_names"])} {row["relation"]} {name}', flush=True)
    arms = list(rows[0]['arms'])
    keys = [key for key, value in rows[0]['arms']['native'].items() if isinstance(value, float)]
    def means(group):
        return {arm: {key: float(np.mean([row['arms'][arm][key] for row in group])) for key in keys}
                for arm in arms}
    metrics = means(rows)
    indices = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    def intervals(key):
        compare = (('historical_state', 'historical_action'), ('historical_state', 'historical_rtg'),
                   ('same_frame_state', 'all_history_roles'))
        return {f'{a}-{b}': np.quantile(np.array([
            row['arms'][a][key] - row['arms'][b][key] for row in rows
        ])[indices].mean(1), [.025, .975]).tolist() for a, b in compare}
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>注意力消息类型消融</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:8px;text-align:right}</style><h1>相同两条边的消息类型消融</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in arms) +
        '</tr></thead><tbody>' + ''.join(f'<tr><th>{k}</th>' + ''.join(
            f'<td>{metrics[a][k]:.6g}</td>' for a in arms) + '</tr>' for k in keys) + '</tbody></table>',
        encoding='utf-8')
    audit.save(out / 'completion.json', {
        'scenes': len(rows), 'means': metrics,
        'by_relation': {k: means([row for row in rows if row['relation'] == k])
                        for k in sorted({row['relation'] for row in rows})},
        'paired_ci95': {key: intervals(key) for key in ('late_jsd', 'token_nll')},
        'elapsed_seconds': time.perf_counter() - start, 'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20,
    })
    print({key: value['late_jsd'] for key, value in metrics.items()}, flush=True)


if __name__ == '__main__':
    main()
