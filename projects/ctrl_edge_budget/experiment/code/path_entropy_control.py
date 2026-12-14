"""Separate neighbor-specific attenuation from logit-temperature calibration."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

import audit


TEMPERATURES = np.array([.75, .9, 1., 1.1, 1.25, 1.5, 2.])
ARMS = ('native', 'history_temperature', 'edge_mixture', 'entropy_matched_temperature')


def entropy(log_prob):
    return -(np.exp(log_prob) * log_prob).sum(axis=-1)


def match_temperature(logits, target):
    lower = np.full(len(logits), .05)
    upper = np.full(len(logits), 20.)
    for _ in range(28):
        mid = (lower + upper) * .5
        low_entropy = entropy(log_softmax(logits / mid[:, None], axis=-1)) < target
        lower = np.where(low_entropy, mid, lower)
        upper = np.where(low_entropy, upper, mid)
    return log_softmax(logits / ((upper + lower) * .5)[:, None], axis=-1)


def evaluate(data, row):
    native = data['full']
    rank, start, end = (int(data[k]) for k in ('rank', 'start', 'end'))
    history = np.arange(rank - 7, rank)
    history = history[data['visible'][history] > 0]
    labels = data['labels']
    losses = [-log_softmax(native[history] / temp, axis=-1)[np.arange(len(history)), labels[history]].mean()
              for temp in TEMPERATURES]
    temp = TEMPERATURES[int(np.argmin(losses))]
    candidate = int(np.argmax([edge['edge_jsd_early'] for edge in row['candidates']]))
    full = log_softmax(native[start:end], axis=-1)
    attenuated = log_softmax(data['cuts'][candidate, start:end], axis=-1)
    blended = np.logaddexp(full, attenuated) - np.log(2.)
    target_entropy = entropy(blended)
    entropy_control = match_temperature(native[start:end], target_entropy)
    np.testing.assert_allclose(entropy(entropy_control), target_entropy, atol=2e-4)
    historic = log_softmax(native[start:end] / temp, axis=-1)
    distributions = (full, historic, blended, entropy_control)
    target = labels[start:end]
    def score(p):
        return {'nll': float(-p[np.arange(len(p)), target].mean()), 'entropy': float(entropy(p).mean()),
                'accuracy': float((p.argmax(-1) == target).mean() * 100.)}
    return {'scene': row['scene'], 'history_temperature': float(temp),
            'arms': {a: score(p) for a, p in zip(ARMS, distributions, strict=True)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}')
        return
    protocol = audit.load(args.cache / 'protocol.json')
    rows = []
    for name in protocol['scene_names']:
        with np.load(args.cache / f'{name}.npz') as handle:
            rows.append(evaluate(dict(handle), audit.load(args.cache / f'{name}.json')))
    keys = ('nll', 'entropy', 'accuracy')
    matrices = {arm: np.array([[r['arms'][arm][key] for key in keys] for r in rows]) for arm in ARMS}
    means = {arm: dict(zip(keys, matrix.mean(axis=0).tolist(), strict=True)) for arm, matrix in matrices.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    pairs = (('edge_mixture', 'native'), ('edge_mixture', 'entropy_matched_temperature'),
             ('history_temperature', 'native'))
    ci = {f'{a}-{b}': dict(zip(keys, np.quantile((matrices[a] - matrices[b])[draws].mean(1),
                                               [.025, .975], axis=0).T.tolist(), strict=True)) for a, b in pairs}
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>边抑制与温度校准</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:8px;text-align:right}</style><h1>边抑制与温度校准对照</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in ARMS) +
        '</tr></thead><tbody>' + ''.join(f'<tr><th>{k}</th>' + ''.join(
            f'<td>{means[a][k]:.6g}</td>' for a in ARMS) + '</tr>' for k in keys) + '</tbody></table>',
        encoding='utf-8')
    audit.save(out / 'completion.json', {'means': means, 'paired_ci95': ci, 'rows': rows,
                                        'cache_sha256': audit.digest(args.cache / 'protocol.json'),
                                        'temperature_grid': TEMPERATURES.tolist(),
                                        'closed_loop': False, 'confirmation': False})
    print({name: means[name]['nll'] for name in ARMS})


if __name__ == '__main__':
    main()
