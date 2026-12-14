"""Follow-up ablation with exact nearest-gap bins and bounded continuous drift."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wasserstein_distance

import lateral_calibration as cal


BASE = cal.base
HERE = cal.HERE
CALIBRATION = HERE / 'lateral_validation'
READOUT = HERE / 'lateral_readout_validation'
MAX_GAP_DELTA = .15
MAX_LOCAL_EDGE_DELTA = .20
ARM = 'conditional_exact_spacing'


def nearest(vehicles):
    return BASE.METRICS.get_nearest_dists(vehicles) if len(vehicles) > 1 else np.empty(0)


def gap_bins(gaps):
    # Official histogram has 1 m bins, with the clipped upper endpoint inside the last bin.
    return np.minimum(np.clip(gaps, 0., 50.).astype(int), 49)


def accept(scene, proposal):
    vehicles = scene['vehicles']
    result = vehicles.copy()
    move = proposal['vehicles'][:, :2] - result[:, :2]
    order = np.argsort(-np.linalg.norm(move, axis=1), kind='stable')
    gaps = nearest(vehicles)
    bins = gap_bins(gaps)
    collision = BASE.collision_pairs(vehicles)
    edges = np.linalg.norm(vehicles[:, None, :2] - vehicles[None, :, :2], axis=-1)
    neighbors = edges <= 8.
    stats = Counter()
    for index in order:
        if not np.any(move[index]):
            continue
        stats['candidates'] += 1
        trial = result.copy()
        trial[index, :2] += move[index]
        updated = nearest(trial)
        if not np.array_equal(gap_bins(updated), bins):
            stats['bin_rejected'] += 1
            continue
        edge_mask = neighbors[index]
        current_edges = np.linalg.norm(trial[index, :2] - trial[edge_mask, :2], axis=1)
        if ((np.abs(updated - gaps) > MAX_GAP_DELTA).any() or
                (np.abs(current_edges - edges[index, edge_mask]) > MAX_LOCAL_EDGE_DELTA).any()):
            stats['gap_rejected'] += 1
            continue
        if BASE.collision_pairs(trial) - collision:
            stats['collision_rejected'] += 1
            continue
        result = trial
        stats['moved'] += 1
    np.testing.assert_array_equal(gap_bins(nearest(result)), bins)
    np.testing.assert_array_equal(result[:, 2:], vehicles[:, 2:])
    return {**scene, 'vehicles': result}, dict(stats)


def road_interval(before, after):
    data = []
    for original, result in zip(before, after, strict=True):
        left, right = BASE.distances(original), BASE.distances(result)
        if len(left) != len(right):
            raise ValueError('Road support changed')
        data.append((len(left), (right - left).sum()))
    data = np.asarray(data)
    indices = np.random.default_rng(20261211).integers(len(data), size=(2000, len(data)))
    totals = data[indices].sum(1)
    return np.quantile(totals[:, 1] / totals[:, 0], [.025, .975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    protocol = cal.read_json(CALIBRATION / 'protocol.json')
    val_files = protocol['validation_generated'][:2] if args.smoke else protocol['validation_generated']
    parameters = {'code_sha256': BASE.reference.sha(Path(__file__)),
                  'cohort_sha256': BASE.reference.sha(CALIBRATION / 'protocol.json'),
                  'candidate': 'conditional', 'files': val_files, 'max_nearest_gap_delta_m': MAX_GAP_DELTA,
                  'max_local_edge_delta_m': MAX_LOCAL_EDGE_DELTA, 'min_spacing_bin_width_m': 1.,
                  'closed_loop': False, 'confirmation': False}
    path = out / 'protocol.json'
    if path.exists() and cal.read_json(path) != parameters:
        raise ValueError('Resume protocol mismatch')
    if not path.exists():
        BASE.write_result(path, parameters)
    before, after, rows = [], [], []
    for name in val_files:
        filename = Path(name).with_suffix('.pkl')
        original, _, identities = BASE.reference.read(cal.BASELINE / filename)
        alternatives, _ = BASE.reference.read(CALIBRATION / filename)
        if (out / filename).exists():
            corrected, details = BASE.reference.read(out / filename)
        else:
            corrected, details = [], []
            for scene, proposal, identity in zip(original, alternatives['conditional'], identities, strict=True):
                improved, evidence = accept(scene, proposal)
                corrected.append(improved)
                details.append({'scene': identity['scene'], **evidence})
            BASE.reference.dump(out / filename, (corrected, details))
        before.extend(original)
        after.extend(corrected)
        rows.extend(details)
    real = [BASE.METRICS.convert_data_to_unified_format(BASE.reference.read(
        ROOT_PATH / name), 'waymo_gt') for name in protocol['validation_real'][:len(rows)]]
    if args.smoke:
        metrics = {'official': BASE.evaluate(before, real)}
        maps = {}
    else:
        completed = cal.read_json(READOUT / 'completion.json')
        metrics = completed['arms'].copy()
        maps = {key: value for key, value in metrics['official'].items()
                if key.startswith(('route_', 'endpoint_', 'frechet_'))}
    metrics[ARM] = {**maps, **BASE.evaluate(after, real)}
    np.testing.assert_allclose(metrics[ARM]['nearest_dist_jsd'], metrics['official']['nearest_dist_jsd'], atol=1e-12, rtol=0)
    total = sum((Counter({k: v for k, v in row.items() if k != 'scene'}) for row in rows), Counter())
    ref_gaps = np.concatenate([nearest(scene['vehicles']) for scene in real])
    gap_values = [np.concatenate([nearest(scene['vehicles']) for scene in samples]) for samples in (before, after)]
    if not (out / 'three_line_table.html').exists():
        cal.output_table(out / 'three_line_table.html', metrics)
    BASE.write_result(out / 'completion.json', {
        'arms': metrics, 'screen': {name: cal.screen(metrics['official'], values)
                                   for name, values in metrics.items() if name != 'official'},
        'counts': dict(total), 'scenes': rows, 'road_delta_ci95_m': road_interval(before, after),
        'nearest_gap_wasserstein_to_real_m': {
            name: wasserstein_distance(values, ref_gaps)
            for name, values in zip(('official', ARM), gap_values, strict=True)},
        'nearest_gap_max_paired_drift_m': float(np.abs(gap_values[0] - gap_values[1]).max(initial=0.)),
        'elapsed_seconds': time.perf_counter() - start,
    })
    print(json.dumps(dict(total), indent=2))


ROOT_PATH = cal.ROOT / 'scenario_dreamer_ae_preprocess_waymo/test'

if __name__ == '__main__':
    main()
