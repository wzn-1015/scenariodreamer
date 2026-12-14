"""Replay a geometry-agreement fallback on already scored graph predictions."""

import argparse
from pathlib import Path

import numpy as np

import audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--scored', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}')
        return
    control = audit.load(args.cache / 'protocol.json')
    scored = audit.load(args.scored / 'protocol.json')
    if scored['prior_protocol_sha256'] != audit.digest(args.cache / 'protocol.json'):
        raise ValueError('Cached prediction protocol mismatch')
    keys = ('ade_m', 'token_nll', 'accel_w1_m_s2', 'late_jsd')
    rows = []
    for name in control['scene_names']:
        graph = audit.load(args.cache / f'{name}.json')
        variants = audit.load(args.scored / f'{name}.json')['arms']
        agreement = len(set(graph['edge_tracks']) & set(graph['graph_tracks']))
        rows.append({'scene': name, 'agreement': agreement,
                     'full': [variants['full'][k] for k in keys],
                     'influence': [variants['influence_state_action'][k] for k in keys],
                     'nearest': [variants['nearest_state_action'][k] for k in keys]})
    baseline = np.array([row['full'] for row in rows])
    influence = np.array([row['influence'] for row in rows])
    nearest = np.array([row['nearest'] for row in rows])
    agreement = np.array([row['agreement'] for row in rows])
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    arms = {'always_full': (baseline, 0), 'always_influence': (influence, len(rows)),
            'always_nearest': (nearest, len(rows))}
    for minimum in (1, 2):
        selected = agreement >= minimum
        arms[f'agreement_{minimum}'] = (np.where(selected[:, None], influence, baseline), int(selected.sum()))
    summary = {}
    for arm, (value, count) in arms.items():
        interval = np.quantile((value - baseline)[draws].mean(1), [.025, .975], axis=0)
        summary[arm] = {'selected': count, 'metrics': dict(zip(keys, value.mean(0).tolist(), strict=True)),
                        'ci95_difference_vs_full': dict(zip(keys, interval.T.tolist(), strict=True))}
    (out / 'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>几何一致时采用晚层历史图</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:7px;text-align:right}</style><h1>几何一致时采用晚层历史图</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in arms) +
        '</tr></thead><tbody><tr><th>应用图的场景数</th>' + ''.join(
            f'<td>{summary[a]["selected"]}</td>' for a in arms) + '</tr>' +
        ''.join(f'<tr><th>{k}</th>' + ''.join(
            f'<td>{summary[a]["metrics"][k]:.6g}</td>' for a in arms) + '</tr>' for k in keys)
        + '</tbody></table>', encoding='utf-8')
    audit.save(out / 'completion.json', {'exploratory': True, 'closed_loop': False, 'confirmation': False,
                                        'source_sha256': audit.digest(Path(__file__)), 'rows': rows,
                                        'input_protocol_sha256': audit.digest(args.scored / 'protocol.json'),
                                        'arms': summary})
    print({a: (stats['selected'], stats['metrics']['token_nll']) for a, stats in summary.items()})


if __name__ == '__main__':
    main()
