"""Paired static ablations for conditional lateral-offset calibration."""

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import time

import numpy as np
import torch

import bounded_centerline as base


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE / 'bounded_centerline_validation'
SPEED_BINS = (2., 8.)
QUANTILES = np.linspace(0, 1, 101)
ARMS = ('tail', 'conditional', 'conditional_graph')
SCREEN = {'road_mean_gain_m': 0.005, 'max_lateral_jsd_increase': 0.005,
          'max_spacing_jsd_increase': 0.005}


def offsets(scene):
    vehicles = scene['vehicles']
    if not len(vehicles) or not len(scene['lanes']):
        return np.empty(0), np.empty((0, 2)), np.empty(0, dtype=bool)
    offset, distance, direction = base.projections(vehicles[:, :2], np.asarray(scene['lanes']))
    headings = vehicles[:, 3:5]
    headings = headings / np.maximum(np.linalg.norm(headings, axis=-1, keepdims=True), 1e-5)
    aligned = np.where(headings @ direction.T >= base.MIN_ALIGNMENT, distance, np.inf)
    best = aligned.argmin(-1)
    rows = np.arange(len(vehicles))
    chosen = aligned[rows, best]
    valid = np.isfinite(chosen) & (chosen <= base.MAX_DISTANCE) & (chosen <= distance.min(-1) + 0.10)
    return chosen, offset[rows, best], valid


def calibration_values(scene):
    values, _, valid = offsets(scene)
    return np.column_stack((scene['vehicles'][valid, 2], values[valid])) if len(valid) else np.empty((0, 2))


def fit_curve(source, target):
    return {'source': np.quantile(source, QUANTILES).tolist(),
            'target': np.quantile(target, QUANTILES).tolist(), 'counts': [len(source), len(target)]}


def fit(source, target):
    curves = {'global': fit_curve(source[:, 1], target[:, 1])}
    for speed in range(3):
        a = source[np.digitize(source[:, 0], SPEED_BINS) == speed, 1]
        b = target[np.digitize(target[:, 0], SPEED_BINS) == speed, 1]
        curves[str(speed)] = fit_curve(a, b) if min(len(a), len(b)) >= 30 else curves['global']
    return curves


def proposed(vehicles, distance, offsets_to_lane, valid, curves, arm):
    step = np.zeros(len(vehicles))
    speed_groups = np.digitize(vehicles[:, 2], SPEED_BINS) if arm != 'tail' else np.zeros(len(vehicles), dtype=int)
    for group in np.unique(speed_groups):
        curve = curves['global' if arm == 'tail' else str(group)]
        selected = valid & (speed_groups == group) & (distance > .025)
        current = distance[selected]
        rank = np.interp(current, curve['source'], QUANTILES)
        displacement = current - np.interp(rank, QUANTILES, curve['target'])
        if arm == 'tail':
            displacement = np.where(rank >= .8, np.maximum(displacement, 0.), 0.)
        step[selected] = (.75 * displacement).clip(-base.MAX_SHIFT, base.MAX_SHIFT)
    position = vehicles[:, :2].copy()
    position[valid] = (position[valid] + offsets_to_lane[valid] *
                       (step[valid] / np.maximum(distance[valid], 1e-6))[:, None]).clip(-32., 32.)
    return position, np.abs(step)


def apply_constraint(scene, curves, arm):
    original = scene['vehicles']
    corrected = original.copy()
    distance, toward, valid = offsets(scene)
    if not valid.any() or not np.isfinite(original).all() or (original[:, 5:] <= 0).any():
        return scene, {'moved': 0, 'no_candidate': 1}
    positions, priority = proposed(original, distance, toward, valid, curves, arm)
    collisions = base.collision_pairs(original)
    candidates = np.flatnonzero(priority > 1e-5)
    stats = Counter(candidates=len(candidates))
    if arm == 'conditional_graph':
        # Sparse interaction edges preserve the distances of nearby vehicle pairs.
        gaps = np.linalg.norm(original[:, None, :2] - original[None, :, :2], axis=-1)
        for index in candidates[np.argsort(-priority[candidates], kind='stable')]:
            neighbors = (gaps[index] <= 8.) & (np.arange(len(original)) != index)
            trial = corrected.copy()
            trial[index, :2] = positions[index]
            new_gaps = np.linalg.norm(trial[neighbors, :2] - trial[index, :2], axis=-1)
            if np.any(np.abs(new_gaps - gaps[index, neighbors]) > .15):
                stats['spacing_rejected'] += 1
            elif base.collision_pairs(trial) - collisions:
                stats['collision_rejected'] += 1
            else:
                corrected = trial
    else:
        corrected[candidates, :2] = positions[candidates]
        if base.collision_pairs(corrected) - collisions:
            stats['collision_rejected'] = len(candidates)
            corrected = original
    np.testing.assert_array_equal(original[:, 2:], corrected[:, 2:])
    shift = np.linalg.norm(corrected[:, :2] - original[:, :2], axis=-1)
    if (shift > base.MAX_SHIFT + 5e-6).any() or base.collision_pairs(corrected) - collisions:
        raise ValueError('A vehicle move violated the transport bound')
    stats['moved'] = int((shift > 0).sum())
    return {**scene, 'vehicles': corrected}, dict(stats)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def output_table(path, metrics):
    labels = {'official': '官方', 'projection': '限幅投影', 'tail': '只修正分布尾部',
              'conditional': '速度条件分位数', 'conditional_graph': '速度条件＋车辆关系'}
    header = ''.join(f'<th>{labels.get(arm, arm)}</th>' for arm in metrics)
    rows = []
    for key in metrics['official']:
        cells = ''.join(f'<td>{values[key]:.6g}</td>' for values in metrics.values())
        rows.append(f'<tr><th>{html.escape(key)}</th>{cells}</tr>')
    with path.open('x', encoding='utf-8') as handle:
        handle.write('''<!doctype html><meta charset="utf-8"><title>横向偏移校准消融</title>
<style>body{font:16px system-ui;max-width:1200px;margin:32px auto}table{border-collapse:collapse;width:100%;
border-top:2px solid;border-bottom:2px solid}thead{border-bottom:1px solid}th,td{padding:8px;text-align:right}
tbody th{font-weight:400}th:first-child{text-align:left}</style>
<h1>独立生成池 · 静态横向偏移校准</h1>
<p>各组使用相同池潜变量、地图和真实参考。JSD 使用官方缩放，中心线距离为道路代理。</p>
<table><thead><tr><th>指标</th>''' + header + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')


def screen(official, result):
    checks = {
        'road': official['vehicle_centerline_distance_m'] - result['vehicle_centerline_distance_m'] >= SCREEN['road_mean_gain_m'],
        'lateral': result['lat_dev_jsd'] - official['lat_dev_jsd'] <= SCREEN['max_lateral_jsd_increase'],
        'spacing': result['nearest_dist_jsd'] - official['nearest_dist_jsd'] <= SCREEN['max_spacing_jsd_increase'],
        'collisions': result['collision_rate'] <= official['collision_rate'],
        'attributes': all(result[key] == official[key] for key in
                          ('vehicles', 'length_jsd', 'width_jsd', 'speed_jsd')),
    }
    return {name: bool(value) for name, value in checks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest_path = base.POOL / 'completion.json'
    manifest = read_json(manifest_path)
    baseline = read_json(BASELINE / 'protocol.json')
    val_files = baseline['files'][:2] if args.smoke else baseline['files']
    train_files = [name for name in manifest['files'] if name not in baseline['files']]
    if args.smoke:
        train_files = train_files[:8]
    train_names = read_json(ROOT / 'experiments/road_prior_l2o_v3/manifest.json')['train'][:4*len(train_files)]
    real_names = baseline['real_reference_names'][:4*len(val_files)]
    ae_hash = base.reference.sha(ROOT / 'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt')
    if ae_hash != baseline['ae_sha256'] or set(train_names) & set(real_names):
        raise ValueError('Checkpoint or cohort mismatch')
    protocol = {
        'source_sha256': base.reference.sha(Path(__file__)), 'pool_sha256': base.reference.sha(manifest_path),
        'official_protocol_sha256': base.reference.sha(BASELINE / 'protocol.json'), 'ae_sha256': ae_hash,
        'fit_generated': train_files, 'fit_real': train_names, 'validation_generated': val_files,
        'validation_real': real_names, 'speed_bins_mps': SPEED_BINS, 'quantile_grid_size': len(QUANTILES),
        'mix': .75, 'bound_m': base.MAX_SHIFT, 'graph': {'radius_m': 8., 'max_change_m': .15},
        'screen_vs_official': SCREEN, 'closed_loop': False, 'confirmation': False,
    }
    protocol = json.loads(json.dumps(protocol))
    if (out / 'protocol.json').exists():
        if protocol != read_json(out / 'protocol.json'):
            raise ValueError('Resume protocol mismatch')
    else:
        base.write_result(out / 'protocol.json', protocol)
    curve_path = out / 'calibration.json'
    if curve_path.exists():
        curves = read_json(curve_path)
    else:
        model, cfg = base.load_model()
        fit_dir = out / 'fit_batches'
        fit_dir.mkdir(exist_ok=True)
        source = []
        for index, name in enumerate(train_files):
            target = fit_dir / Path(name).with_suffix('.npy')
            if target.exists():
                source.append(np.load(target))
                continue
            path = base.POOL / name
            if base.reference.sha(path) != manifest['sha256'][name]:
                raise ValueError(f'Pool batch SHA mismatch: {name}')
            batch = torch.load(path, map_location='cpu', weights_only=False)
            if batch['split'] != 'training':
                raise ValueError(f'Unexpected split for {name}')
            scenes = base.pool_scenes(path, batch, model, cfg)
            values = np.concatenate([calibration_values(scene) for scene in scenes.values()])
            temp = target.with_suffix('.tmp')
            with temp.open('wb') as handle:
                np.save(handle, values)
            temp.rename(target)
            source.append(values)
            if index % 16 == 0:
                print(f'GPU decode for calibration batch {index + 1}/{len(train_files)}', flush=True)
        target = [calibration_values(base.METRICS.convert_data_to_unified_format(base.reference.read(
            ROOT / 'scenario_dreamer_ae_preprocess_waymo/train' / name), 'waymo_gt')) for name in train_names]
        curves = fit(np.concatenate(source), np.concatenate(target))
        base.write_result(curve_path, curves)
    scenarios = {key: [] for key in ('official', 'projection', *ARMS)}
    rows = []
    for name in val_files:
        original, projection, identities = base.reference.read(BASELINE / Path(name).with_suffix('.pkl'))
        batch_rows = []
        arms = {key: [] for key in ARMS}
        for scene, identity in zip(original, identities, strict=True):
            detail = {'scene': identity['scene']}
            for arm in ARMS:
                result, evidence = apply_constraint(scene, curves, arm)
                arms[arm].append(result)
                detail[arm] = evidence
            batch_rows.append(detail)
        chunk = out / Path(name).with_suffix('.pkl')
        if not chunk.exists():
            base.reference.dump(chunk, (arms, batch_rows))
        scenarios['official'].extend(original)
        scenarios['projection'].extend(projection)
        for arm, group in arms.items():
            scenarios[arm].extend(group)
        rows.extend(batch_rows)
    real = [base.METRICS.convert_data_to_unified_format(base.reference.read(
        ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt') for name in real_names]
    if len(rows) != len(real) or len({row['scene'] for row in rows}) != len(rows):
        raise ValueError('Incomplete comparison cohort')
    map_keys = ('route_length_mean', 'route_length_std', 'endpoint_dist_mean', 'endpoint_dist_std',
                'frechet_connectivity', 'frechet_density', 'frechet_reach', 'frechet_convenience')
    if args.smoke:
        maps = {key: float(value) for key, value in base.METRICS.compute_lane_metrics(scenarios['official'], real).items()}
        metrics = {key: {**maps, **base.evaluate(scenarios[key], real)} for key in ('official', 'projection')}
    else:
        previous = read_json(BASELINE / 'completion.json')['arms']
        maps = {key: previous['official'][key] for key in map_keys}
        metrics = {key: previous[key] for key in ('official', 'projection')}
    metrics.update({key: {**maps, **base.evaluate(scenarios[key], real)} for key in ARMS})
    totals = {arm: dict(sum((Counter(row[arm]) for row in rows), Counter())) for arm in ARMS}
    table = out / 'three_line_table.html'
    if not table.exists():
        output_table(table, metrics)
    base.write_result(out / 'completion.json', {
        'arms': metrics, 'screen': {key: screen(metrics['official'], metrics[key]) for key in ('projection', *ARMS)},
        'totals': totals, 'scenes': rows, 'fit_count': len(train_names), 'validation_count': len(rows),
        'seconds': time.perf_counter() - start, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
    })
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == '__main__':
    main()
