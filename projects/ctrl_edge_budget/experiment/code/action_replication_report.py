"""Pool paired comparisons while preserving the two development cohort sizes."""

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ('native_argmax', 'geometry_argmax', 'native_token_medoid', 'geometry_token_medoid',
        'native_trajectory_medoid', 'geometry_trajectory_medoid')
KEYS = ('ade_m', 'fde_m', 'token_nll', 'sample_energy_m', 'one_step_mae_m', 'speed_w1_m_s',
        'accel_w1_m_s2', 'yaw_w1_rad_s', 'over_6m_s2_pct', 'centerline_over_2_5_pct')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--general', type=Path, required=True)
    p.add_argument('--balanced', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    result_path = out / 'completion.json'
    if result_path.exists():
        return
    protocols = [read(path / 'protocol.json') for path in (args.general, args.balanced)]
    ids = [proto['scene_names'] for proto in protocols]
    if set(ids[0]) & set(ids[1]) or any(protocols[0][key] != protocols[1][key] for key in (
            'calibration_protocol_sha256', 'code_sha256', 'checkpoint_sha256', 'samples', 'alpha', 'kernel_index')):
        raise ValueError('Replication cohorts overlap or change frozen settings')
    groups = [[read(path / f'{name}.json') for name in names]
              for path, names in zip((args.general, args.balanced), ids, strict=True)]
    rng = np.random.default_rng(20261211)
    indices = [rng.integers(len(rows), size=(2000, len(rows))) for rows in groups]
    output = {}
    for a in ARMS:
        sets = [np.array([[row['arms'][a][k] for k in KEYS] for row in rows]) for rows in groups]
        base = [np.array([[row['arms']['native_argmax'][k] for k in KEYS] for row in rows]) for rows in groups]
        paired_sum = sum((arr-ref)[draws].sum(1) for arr, ref, draws in zip(sets, base, indices, strict=True))
        ci = np.quantile(paired_sum / sum(map(len, groups)), [.025, .975], axis=0)
        output[a] = {'pooled': dict(zip(KEYS, np.concatenate(sets).mean(0).tolist(), strict=True)),
                     'general': dict(zip(KEYS, sets[0].mean(0).tolist(), strict=True)),
                     'balanced': dict(zip(KEYS, sets[1].mean(0).tolist(), strict=True)),
                     'paired_ci95_vs_native': dict(zip(KEYS, ci.T.tolist(), strict=True))}
    metrics = ['ade_m', 'token_nll', 'sample_energy_m', 'accel_w1_m_s2', 'yaw_w1_rad_s']
    table = '<!doctype html><meta charset=utf-8><title>两批开发复测</title><style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}th,td{padding:8px;text-align:right}</style><h1>两批开发复测 · 合并读数</h1>'
    table += '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in ARMS) + '</tr></thead><tbody>'
    table += ''.join(f'<tr><th>{k}</th>' + ''.join(f'<td>{output[a]["pooled"][k]:.6g}</td>' for a in ARMS)
                     + '</tr>' for k in metrics) + '</tbody></table>'
    (out / 'three_line_table.html').write_text(table, encoding='utf-8')
    payload = {'scenes': list(map(len, groups)), 'bootstrap': '2000 paired draws, stratified by cohort',
               'arms': output, 'closed_loop': False, 'confirmation': False}
    temp = result_path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    temp.rename(result_path)


if __name__ == '__main__':
    main()
