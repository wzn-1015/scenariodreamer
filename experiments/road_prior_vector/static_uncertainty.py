"""Scene-cluster bootstrap of the existing paired static evaluation."""

import contextlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.spatial.distance import jensenshannon

from experiments.road_prior_vector.evaluate import ARMS, HERE, prepare, read_json, reference


SPECS = {
    'nearest_dist_jsd': (0, 50, 1, 10),
    'lat_dev_jsd': (0, 1.5, .1, 10),
    'ang_dev_jsd': (-200, 200, 5, 100),
    'length_jsd': (0, 25, .1, 100),
    'width_jsd': (0, 5, .1, 100),
    'speed_jsd': (0, 50, 1, 100),
}


def features(raw):
    mh = reference.mh
    vehicles = raw['vehicles']
    lanes = mh.resample_lanes(raw['lanes'], num_points=100)
    onroad = mh.get_onroad_vehicles(vehicles, lanes)
    values = {
        'nearest_dist_jsd': mh.get_nearest_dists(vehicles) if len(vehicles) > 1 else [],
        'lat_dev_jsd': mh.get_lateral_devs(onroad, lanes) if len(onroad) else [],
        'ang_dev_jsd': mh.get_angular_devs(onroad, lanes) if len(onroad) else [],
        'length_jsd': mh.get_lengths(vehicles),
        'width_jsd': mh.get_widths(vehicles),
        'speed_jsd': mh.get_speeds(vehicles),
    }
    histograms = {}
    for key, (low, high, step, _) in SPECS.items():
        histograms[key] = np.histogram(np.clip(values[key], low, high),
                                      bins=np.arange(low, high + step, step))[0]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rate = mh.compute_collision_rate([raw])
    histograms['collision_rate'] = np.array([rate * len(vehicles), len(vehicles)])
    return histograms


def estimate(histograms, key, counts):
    totals = counts @ histograms[key]
    if key == 'collision_rate':
        return totals[:, 0] / totals[:, 1] * 100
    return totals


def main():
    output = HERE / 'paired_eval'
    prepare(output, HERE / 'training')
    existing = read_json(output / 'static_metrics.json')
    sources = read_json(output / 'scene_manifest.json')['sources']
    assert len(sources) == len({x['scene'] for x in sources}) == 500
    cache = output / 'static_histograms.npz'
    groups = {}
    if cache.exists():
        saved = np.load(cache)
        groups = {arm: {key: saved[f'{arm}/{key}'] for key in (*SPECS, 'collision_rate')}
                  for arm in (*ARMS, 'real')}
    else:
        rows = {arm: [] for arm in (*ARMS, 'real')}
        for index, (_, generated, _) in enumerate(reference.source_scenes()):
            for arm in ARMS:
                raw = reference.mh.convert_data_to_unified_format(generated[arm], 'waymo')
                rows[arm].append(features(raw))
            if index % 50 == 0:
                print(f'Extracted paired scene features {index + 1}/500', flush=True)
        for name in read_json(output / 'reference_manifest.json'):
            raw = reference.read(reference.ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name)
            rows['real'].append(features(reference.mh.convert_data_to_unified_format(raw, 'waymo_gt')))
        groups = {arm: {key: np.stack([row[key] for row in values])
                        for key in (*SPECS, 'collision_rate')} for arm, values in rows.items()}
        np.savez_compressed(cache, **{f'{arm}/{key}': value for arm, group in groups.items()
                                     for key, value in group.items()})
    rng = np.random.default_rng(20261208)
    # Identical source multiplicities for every generated arm preserve pairing.
    counts = rng.multinomial(500, np.full(500, 1 / 500), size=2000)
    real_counts = rng.multinomial(500, np.full(500, 1 / 500), size=2000)
    point_counts = np.ones((1, 500))
    draws, points = {}, {}
    for arm in ARMS:
        draws[arm], points[arm] = {}, {}
        for key in (*SPECS, 'collision_rate'):
            sample = estimate(groups[arm], key, counts)
            point = estimate(groups[arm], key, point_counts)
            if key in SPECS:
                real = estimate(groups['real'], key, real_counts)
                real_point = estimate(groups['real'], key, point_counts)
                sample = jensenshannon(sample, real, axis=1) ** 2 * SPECS[key][3]
                point = jensenshannon(point, real_point, axis=1) ** 2 * SPECS[key][3]
            np.testing.assert_allclose(point[0], existing['arms'][arm][key], rtol=1e-9, atol=1e-9)
            assert np.isfinite(sample).all()
            draws[arm][key] = sample
            points[arm][key] = float(point[0])
    contrasts = {}
    for arm, comparator in (('replace', 'control'), ('retain', 'control'),
                            ('replace', 'official'), ('retain', 'official')):
        contrasts[f'{arm}-{comparator}'] = {
            key: {'difference': points[arm][key] - points[comparator][key],
                  'ci95': np.quantile(draws[arm][key] - draws[comparator][key], [.025, .975]).tolist()}
            for key in (*SPECS, 'collision_rate')}
    training = read_json(HERE / 'training/results.json')
    result = {'sources': 500, 'bootstrap_replicates': 2000,
              'generation_checkpoint_seed': 0,
              'intervals': 'Pointwise 95% scene-cluster bootstrap intervals, exploratory multiple metrics.',
              'contrasts': contrasts,
              'reconstruction_training_seeds': [
                  {'arm': row['arm'], 'seed': row['seed'], 'test': row['test']}
                  for row in training['trained_arms']],
              'scope': 'Static generation quality and three-seed held-out reconstruction. Closed loop deferred.'}
    reference.save('static_uncertainty.json', result)
    reference.save('static_completion.json', {'complete': True, 'sources': 500,
                                             'arms': list(ARMS), 'metrics_per_arm': 15,
                                             'closed_loop': 'deferred by user'})
    print(json.dumps(contrasts, indent=2), flush=True)


if __name__ == '__main__':
    main()
