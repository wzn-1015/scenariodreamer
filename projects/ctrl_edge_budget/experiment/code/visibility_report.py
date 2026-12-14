"""Post-process cached trajectories for AV2 drivable areas and visibility sensitivity."""

import argparse
from pathlib import Path

import numpy as np

import audit


def inside(points, polygons):
    result = np.zeros(len(points), dtype=bool)
    for coordinates in polygons:
        polygon = np.array([(p['x'], p['y']) for p in coordinates])
        if len(polygon) < 3:
            continue
        first, second = polygon, np.roll(polygon, -1, axis=0)
        x, y = points[:, None, 0], points[:, None, 1]
        h = (first[:, 1] > y) != (second[:, 1] > y)
        delta_y = second[:, 1] - first[:, 1]
        cross = first[:, 0] + (y - first[:, 1]) * (second[:, 0] - first[:, 0]) / np.where(delta_y == 0., 1., delta_y)
        result |= np.count_nonzero(h & (x < cross), axis=1) % 2 == 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--pair', type=Path, required=True)
    args = parser.parse_args()
    path = args.pair / 'visibility_and_drivable_area.json'
    if path.exists():
        return
    baseline = audit.load(args.baseline / 'protocol.json')
    keys = ('ade_m', 'fde_m', 'token_nll', 'over_6m_s2_pct', 'accel_w1_m_s2')
    rows = []
    for name in baseline['scene_names']:
        first = audit.load(args.baseline / f'{name}.json')
        second = audit.load(args.pair / f'{name}.json')
        location = audit.ROOT / f'datasets/argoverse2/forecast_validation/{name}/log_map_archive_{name}.json'
        areas = audit.load(location)['drivable_areas']
        polygons = [area['area_boundary'] for area in areas.values()]
        measure = {}
        for arm, values in {**first['arms'], **second['arms']}.items():
            trace = np.asarray(values['trajectory'])[1:, :2]
            measure[arm] = {**{key: values[key] for key in keys},
                            'center_outside_drivable_pct': float(100. * (~inside(trace, polygons)).mean())}
        rows.append({'scene': name, 'visible': first['focal_visible_eval_frames'], 'metrics': measure,
                     'recorded_outside_pct': float(100 * (~inside(np.asarray(first['recorded_trajectory'])[1:, :2], polygons)).mean())})
    samples = {'all': rows, 'fully_visible': [row for row in rows if row['visible'] == 10]}
    arms = rows[0]['metrics']
    summary = {}
    for name, cohort in samples.items():
        summary[name] = {'scenes': len(cohort), 'recorded_outside_pct': float(np.mean([r['recorded_outside_pct'] for r in cohort])),
                         'means': {arm: {key: float(np.mean([r['metrics'][arm][key] for r in cohort]))
                                         for key in values} for arm, values in arms.items()}}
    audit.save(path, {'summary': summary, 'rows': rows})
    with (args.pair / 'visibility_three_line_table.html').open('x', encoding='utf-8') as handle:
        handle.write('<!doctype html><meta charset=utf-8><title>地图可行性和可见性敏感度</title>'
                     '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
                     'td,th{padding:7px;text-align:right}</style><h1>地图可行性和完全可见子集</h1>'
                     '<table><thead><tr><th>方法</th><th>全部场景，多边形外位置 %</th><th>完全可见组 ADE m</th>'
                     '<th>完全可见组动作 NLL</th></tr></thead><tbody>')
        for arm in arms:
            metrics = summary['fully_visible']['means'][arm]
            outside = summary['all']['means'][arm]['center_outside_drivable_pct']
            handle.write(f'<tr><th>{arm}</th><td>{outside:.4f}</td><td>{metrics["ade_m"]:.4f}</td>'
                         f'<td>{metrics["token_nll"]:.4f}</td></tr>')
        handle.write('</tbody></table>')


if __name__ == '__main__':
    main()
