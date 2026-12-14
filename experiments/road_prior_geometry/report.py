"""Produce the three-line table only after all planned static runs finish."""

import html
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {
    'route_length_mean': '路线长度均值', 'route_length_std': '路线长度标准差',
    'endpoint_dist_mean': '端点距离均值', 'endpoint_dist_std': '端点距离标准差',
    'frechet_connectivity': '连通性 Fréchet ↓', 'frechet_density': '密度 Fréchet ↓',
    'frechet_reach': '可达性 Fréchet ↓', 'frechet_convenience': '便利性 Fréchet ↓',
    'nearest_dist_jsd': '车辆间距 JSD ↓', 'lat_dev_jsd': '横向偏差 JSD ↓',
    'ang_dev_jsd': '航向偏差 JSD ↓', 'length_jsd': '车长 JSD ↓',
    'width_jsd': '车宽 JSD ↓', 'speed_jsd': '速度 JSD ↓',
    'collision_rate': '初始碰撞率（%）↓',
    'vehicle_centerline_distance_m': '全体车辆中心线距离（m）↓',
    'vehicle_centerline_over_1_5m_percent': '中心线距离＞1.5m 比例（%）↓',
}
ARMS = {'official': '官方权重参考', 'control': '同条件微调对照',
        'geometry': '几何关联＋通道门控', 'geometry_loss': '几何关联＋通道门控＋道路损失'}


def main(directory=HERE, arms=ARMS, pairs=None, title='几何道路先验静态实验'):
    if pairs is None:
        pairs = (('geometry', 'control'), ('geometry_loss', 'control'),
                 ('geometry_loss', 'geometry'), ('geometry_loss', 'official'))
    results = [json.loads((directory / f'static_seed{seed}/static_metrics.json').read_text()) for seed in (0, 1, 2)]
    for result in results:
        assert result['generated_per_arm'] == result['real_reference_count'] == 500
        assert set(result['arms']) == set(arms)
        for group in result['arms'].values():
            assert len(group) == 15 and np.isfinite(list(group.values())).all()
    for seed, result in enumerate(results):
        additional = json.loads((directory / f'static_seed{seed}/supplementary_road_metrics.json').read_text())
        for arm in arms:
            result['arms'][arm].update(additional[arm])
            assert set(result['arms'][arm]) == set(LABELS)
    manifests = [json.loads((directory / f'static_seed{seed}/scene_manifest.json').read_text())['sources']
                 for seed in (0, 1, 2)]
    assert manifests[0] == manifests[1] == manifests[2]
    summary = {}
    rows = []
    for key, label in LABELS.items():
        summary[key] = {}
        cells = []
        for arm in arms:
            values = [result['arms'][arm][key] for result in results]
            mean, std = float(np.mean(values)), float(np.std(values, ddof=1))
            summary[key][arm] = {'mean': mean, 'std_between_training_seeds': std, 'values': values}
            cells.append(f'<td>{mean:.4f} ± {std:.4f}</td>')
        rows.append('<tr><th>' + html.escape(label) + '</th>' + ''.join(cells) + '</tr>')
    report = '''<!doctype html><meta charset="utf-8"><title>几何道路先验静态实验</title>
<style>body{font-family:"Microsoft YaHei",sans-serif;margin:35px auto;max-width:1200px;padding:20px}
table{border-collapse:collapse;width:100%;border-top:2px solid;border-bottom:2px solid;font-variant-numeric:tabular-nums}
thead{border-bottom:1px solid}th,td{padding:9px;text-align:right}th:first-child{text-align:left}tbody th{font-weight:400}
p{line-height:1.8}@media print{body{margin:0;padding:0}tr{break-inside:avoid}}</style>
<h2>几何道路先验静态实验</h2>
<p>同一批 500 个新配对生成场景，通过官方基线的地图和路线有效性筛选，三种训练种子。表中为跨训练种子的均值 ± 样本标准差。
这 500 个源场景在三种训练种子间复用。参考真值为固定 500 个真实场景。
↓ 越小越好，保留官方指标缩放口径。闭环按用户要求暂停。</p>
<table><thead><tr><th>指标</th>'''
    report = report.replace('几何道路先验静态实验', html.escape(title))
    report += ''.join('<th>' + html.escape(label) + '</th>' for label in arms.values())
    report += '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
    report += '<p>车道分支保持冻结，共用地图，车道指标应一致。末两项为补充指标，统计全部车辆到中心线的距离，不等同于道路边界越界率。标准差反映三个训练种子的波动，不等同于置信区间。所有结果均按预先固定的验证重建规则选择检查点。</p>'
    (directory / 'three_line_table.html').write_text(report, encoding='utf-8')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    rng = np.random.default_rng(20261211)
    counts = rng.multinomial(500, np.full(500, 1 / 500), size=2000)
    road_totals = [json.loads((directory / f'static_seed{seed}/road_scene_totals.json').read_text())
                   for seed in (0, 1, 2)]
    bootstrap = {}
    for arm in arms:
        values = []
        for seed in (0, 1, 2):
            totals = counts @ np.asarray(road_totals[seed][arm])
            values.append(np.column_stack((totals[:, 0] / totals[:, 1],
                                           totals[:, 2] / totals[:, 1] * 100)))
        bootstrap[arm] = np.mean(values, axis=0)
    contrasts = {}
    for arm, comparator in pairs:
        delta = bootstrap[arm] - bootstrap[comparator]
        keys = ('vehicle_centerline_distance_m', 'vehicle_centerline_over_1_5m_percent')
        contrasts[f'{arm}-{comparator}'] = {
            key: {'difference': summary[key][arm]['mean'] - summary[key][comparator]['mean'],
                  'ci95': np.quantile(delta[:, index], [.025, .975]).tolist()}
            for index, key in enumerate(keys)}
    (directory / 'road_paired_intervals.json').write_text(json.dumps({
        'method': '2000 paired scene-cluster bootstrap draws, averaged over three fixed training seeds',
        'scope': 'Pointwise intervals conditional on these three trained checkpoints',
        'contrasts': contrasts}, indent=2), encoding='utf-8')
    (directory / 'completion.json').write_text(json.dumps({'complete': True, 'training_seeds': [0, 1, 2],
        'paired_sources_per_seed': 500, 'closed_loop': False}), encoding='utf-8')
    print('Verified all three-seed static runs and generated the three-line table.', flush=True)


if __name__ == '__main__':
    main()
