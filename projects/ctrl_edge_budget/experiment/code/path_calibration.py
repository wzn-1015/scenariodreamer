"""Evaluate signed history-calibrated attention corrections on cached logits."""

import argparse
from collections import Counter
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit


ARMS = ('full', 'unsigned', 'signed', 'stable_signed', 'typed_stable_signed')
MIX = .5
MIN_GAIN = .002


def edge_blends(full, cuts):
    joined = np.logaddexp(full.log_softmax(-1).numpy() + np.log1p(-MIX),
                          cuts.log_softmax(-1).numpy() + np.log(MIX))
    return torch.from_numpy(joined)


def choose(gain, allowed=None, minimum=0.):
    eligible = np.arange(len(gain)) if allowed is None else np.asarray(allowed, dtype=int)
    if not len(eligible):
        return None
    position = int(eligible[np.argmax(gain[eligible])])
    return position if gain[position] > minimum else None


def assess(raw, cached, data, manifest_entry, vocab):
    full = torch.from_numpy(data['full'])
    cuts = torch.from_numpy(data['cuts'])
    blended = edge_blends(full, cuts)
    rank, start, end = (int(data[k]) for k in ('rank', 'start', 'end'))
    current = torch.from_numpy(data['labels']).long()
    index = np.arange(rank - 7, rank)
    index = index[data['visible'][index] > 0]
    if len(index) < 5:
        raise ValueError('Too few visible historical actions for signed calibration')
    gains = blended[:, index].gather(-1, current[index][None, :, None].expand(len(cuts), -1, 1)).squeeze(-1)
    gains -= full[index].log_softmax(-1).gather(-1, current[index, None]).squeeze(-1)
    halves = torch.tensor_split(gains, 2, dim=1)
    stable = torch.stack([half.mean(1) for half in halves]).min(dim=0).values.numpy()
    typed = sorted({int(entry[0]) - 2 for items in manifest_entry['history_edges'].values() for entry in items})
    unsigned = int(np.argmax([edge['edge_jsd_early'] for edge in cached['candidates']]))
    positions = {
        'full': None, 'unsigned': unsigned, 'signed': choose(gains.mean(1).numpy(), minimum=MIN_GAIN),
        'stable_signed': choose(stable, minimum=MIN_GAIN),
        'typed_stable_signed': choose(stable, allowed=typed, minimum=MIN_GAIN),
    }
    scores, selected = {}, {}
    for name, idx in positions.items():
        distribution = full if idx is None else blended[idx]
        scores[name] = audit.metrics(distribution[start:end], (None, data['labels'][None].repeat(2, axis=0)),
                                     raw, vocab, start, end)
        selected[name] = None if idx is None else str(raw['names'][idx + 2])
    if not np.isclose(scores['full']['token_nll'], cached['arms']['all']['token_nll'], atol=1e-7):
        raise ValueError('Cached full-context NLL no longer matches the original evaluation')
    np.testing.assert_allclose(scores['full']['trajectory'], cached['arms']['all']['trajectory'], atol=1e-8, rtol=0)
    return {'scene': manifest_entry['scene'], 'relation': manifest_entry['relation_cohort'],
            'selected': selected, 'arms': scores, 'history_gains': gains.mean(1).numpy().tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}')
        return
    started = time.perf_counter()
    torch.set_num_threads(2)
    protocol = audit.load(args.cache / 'protocol.json')
    prior = audit.digest(args.input / 'manifest.json')
    if protocol['manifest_sha256'] != prior:
        raise ValueError('Cohort changed since the GPU run')
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    manifest = audit.load(args.input / 'manifest.json')
    selected = set(protocol['scene_names'])
    rows = []
    for item in manifest['scenes']:
        name = item['scene']
        if name not in selected:
            continue
        with np.load(args.input / item['file']) as raw, np.load(args.cache / f'{name}.npz') as data:
            rows.append(assess(dict(raw), audit.load(args.cache / f'{name}.json'), dict(data), item, vocab))
    reference = rows[0]['arms']['full']
    keys = [key for key, value in reference.items() if isinstance(value, float)]
    matrices = {a: np.array([[row['arms'][a][key] for key in keys] for row in rows]) for a in ARMS}
    indices = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    summary = {
        'settings': {'mix': MIX, 'min_signed_gain': MIN_GAIN, 'history_steps': 7,
                     'source_sha256': audit.digest(Path(__file__)), 'cache_sha256': audit.digest(args.cache / 'protocol.json'),
                     'closed_loop': False, 'confirmation': False},
        'means': {arm: dict(zip(keys, matrix.mean(0).tolist(), strict=True)) for arm, matrix in matrices.items()},
        'contrasts_vs_full_ci95': {arm: dict(zip(keys, np.quantile((matrix - matrices['full'])[indices].mean(1),
                                                                 [.025, .975], axis=0).T.tolist(), strict=True))
                                   for arm, matrix in matrices.items() if arm != 'full'},
        'selected_counts': {name: dict(Counter(row['selected'][name] is not None for row in rows)) for name in ARMS},
        'scenes': len(rows), 'rows': rows, 'elapsed_seconds': time.perf_counter() - started,
    }
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>历史有符号边校准</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'th,td{text-align:right;padding:8px}</style><h1>历史有符号边校准</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in ARMS) + '</tr></thead><tbody>' +
        ''.join(f'<tr><th>{key}</th>' + ''.join(f'<td>{summary["means"][a][key]:.6g}</td>' for a in ARMS)
                + '</tr>' for key in keys) + '</tbody></table>', encoding='utf-8')
    audit.save(out / 'completion.json', summary)
    print({name: summary['means'][name]['token_nll'] for name in ARMS})


if __name__ == '__main__':
    main()
