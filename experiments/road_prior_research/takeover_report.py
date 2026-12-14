"""Assemble the verified fixed-step and generated-pool results."""

import json
from pathlib import Path

import numpy as np

from bounded_centerline import distances, reference, write_result


HERE = Path(__file__).resolve().parent
STATIC = HERE / 'equal_step_pool_validation'
RESPONSE = HERE / 'equal_step_response_exact'
PROJECTION = HERE / 'bounded_centerline_validation'
RMS = 'difference_from_original_response_rms_m'
SQUARED = 'response_difference_squared_m2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def response_results(audits):
    names = audits[0]['validation_names']
    expected_identity = (audits[0]['noise_sha256'], audits[0]['validation_posterior_std_sha256'])
    for audit in audits:
        if audit['validation_names'] != names or (audit['noise_sha256'], audit['validation_posterior_std_sha256']) != expected_identity:
            raise ValueError('Fixed-step response inputs differ between seeds')
        if audit['scenes_without_vehicles'] or set(audit['decoder_forward_calls'].values()) != {72}:
            raise ValueError('Incomplete response readout')
    selections = np.random.default_rng(20261211).integers(len(names), size=(2000, len(names)))
    summary = {}
    for kind in ('inactive_agent', 'full_posterior'):
        matrices = {}
        for arm in ('mean_step', 'posterior_step'):
            matrices[arm] = np.array([[np.mean([
                row[SQUARED] for row in audit['rows']
                if (row['scene'], row['kind'], row['model']) == (scene, kind, arm)
            ]) for scene in names] for audit in audits])
        draws = {arm: np.sqrt(matrix[:, selections].mean(-1)).mean(0) for arm, matrix in matrices.items()}
        contrast = draws['posterior_step'] - draws['mean_step']
        summary[kind] = {
            'mean_step_rms_m': [audit['summary'][kind]['mean_step'][RMS] for audit in audits],
            'posterior_step_rms_m': [audit['summary'][kind]['posterior_step'][RMS] for audit in audits],
            'posterior_minus_mean_rms_m_ci95': np.quantile(contrast, [.025, .975]).tolist(),
        }
    return {'shared_noise_sha256': expected_identity[0], 'bootstrap_draws': 2000, 'summary': summary}


def projection_interval():
    scene_totals = []
    for name in read(PROJECTION / 'protocol.json')['files']:
        original, projected, _ = reference.read(PROJECTION / Path(name).with_suffix('.pkl'))
        for first, second in zip(original, projected, strict=True):
            first_distance, second_distance = distances(first), distances(second)
            if len(first_distance) != len(second_distance):
                raise ValueError('Road metric support changed')
            scene_totals.append((len(first_distance), (second_distance - first_distance).sum(),
                                 int((second_distance > 1.5).sum()) - int((first_distance > 1.5).sum())))
    totals = np.array(scene_totals)
    indices = np.random.default_rng(20261211).integers(len(totals), size=(2000, len(totals)))
    draws = totals[indices].sum(1)
    return {
        'mean_distance_difference_m_ci95': np.quantile(draws[:, 1] / draws[:, 0], [.025, .975]).tolist(),
        'over_1_5m_difference_pp_ci95': np.quantile(draws[:, 2] / draws[:, 0] * 100, [.025, .975]).tolist(),
    }


def main():
    audits = [read(RESPONSE / f'seed{seed}.json') for seed in range(3)]
    static = [read(STATIC / f'seed{seed}.json') for seed in range(3)]
    pilot = read(PROJECTION / 'completion.json')
    official, projection = (pilot['arms'][key] for key in ('official', 'projection'))
    summary = {
        'response': response_results(audits), 'projection_intervals': projection_interval(),
        'scope': 'exploratory scene-cluster bootstrap, conditional on the checkpoints and cohorts',
        'static': {},
    }
    rows = []
    for key, base in official.items():
        values = [[row['arms'][arm][key] for row in static] for arm in ('mean_step', 'posterior_step')]
        summary['static'][key] = dict(official=base, mean_step=values[0], posterior_step=values[1],
                                     projection=projection[key])
        cells = [f'{base:.6g}', *(f'{np.mean(v):.6g} ± {np.std(v, ddof=1):.3g}' for v in values),
                 f'{projection[key]:.6g}']
        rows.append(f'<tr><th>{key}</th>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>')
    write_result(HERE / 'takeover_summary.json', summary)
    with (HERE / 'takeover_three_line_table.html').open('x', encoding='utf-8') as handle:
        handle.write('''<!doctype html><meta charset="utf-8"><title>Scenario Dreamer 独立校准池静态评估</title>
<style>body{font:16px system-ui;margin:32px auto;padding:0 24px;max-width:1100px}
table{border-collapse:collapse;width:100%;border-top:2px solid;border-bottom:2px solid}
thead{border-bottom:1px solid}th,td{padding:8px;text-align:right}
th:first-child{text-align:left}tbody th{font-weight:400}</style>
<h1>独立生成校准池静态评估</h1>
<p>共用 64 个未按质量筛选的生成场景与 64 个真实参考。固定步数两列为均值 ± 种子间样本标准差。道路距离采用中心线代理。此表用于探索性开发评估。</p>
<table><thead><tr><th>指标</th><th>官方</th><th>均值 1000 步</th><th>后验 1000 步</th><th>限幅几何投影</th></tr></thead><tbody>''')
        handle.write('\n'.join(rows) + '</tbody></table>')


if __name__ == '__main__':
    main()
