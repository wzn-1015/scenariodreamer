"""Paired scene-cluster intervals for all seven official agent metrics."""

import argparse
import json
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.spatial.distance import jensenshannon

from experiments.road_prior_vector.static_uncertainty import features, SPECS, reference


def read(path):
    return json.loads(path.read_text())


def histograms(directory, seed, arms):
    cache = directory / f'static_seed{seed}/agent_histograms.npz'
    if cache.exists():
        data = np.load(cache)
        return {arm: {key: data[f'{arm}/{key}'] for key in (*SPECS, 'collision_rate')} for arm in arms}
    previous = ROOT / f'experiments/road_prior_geometry/static_seed{seed}'
    current = directory / f'static_seed{seed}'
    sources = read(current / 'scene_manifest.json')['sources']
    assert sources == read(previous / 'scene_manifest.json')['sources']
    rows = {arm: [] for arm in arms}
    filename = None
    for index, item in enumerate(sources):
        if filename != item['batch']:
            filename = item['batch']
            with (current / 'paired_batches' / filename).open('rb') as handle:
                batch = pickle.load(handle)
            with (previous / 'paired_batches' / filename).open('rb') as handle:
                fallback = pickle.load(handle)
        for arm in arms:
            group = batch['arms'] if arm in batch['arms'] else fallback['arms']
            raw = reference.mh.convert_data_to_unified_format(group[arm][item['scene']], 'waymo')
            rows[arm].append(features(raw))
        if index % 100 == 0:
            print(f'Agent metric features seed={seed} scenes={index + 1}/500', flush=True)
    result = {arm: {key: np.stack([row[key] for row in rows[arm]])
                    for key in (*SPECS, 'collision_rate')} for arm in arms}
    np.savez_compressed(cache, **{f'{arm}/{key}': value for arm, group in result.items() for key, value in group.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    directory = args.experiment.resolve()
    assert read(directory / 'completion.json')['complete']
    points = [read(directory / f'static_seed{seed}/static_metrics.json')['arms'] for seed in (0, 1, 2)]
    arms = list(points[0])
    reference_names = read(directory / 'static_seed0/reference_manifest.json')
    assert all(reference_names == read(directory / f'static_seed{seed}/reference_manifest.json') for seed in (1, 2))
    real_path = directory / 'real_agent_histograms.npz'
    if real_path.exists():
        stored = np.load(real_path)
        real = {key: stored[key] for key in SPECS}
    else:
        rows = [features(reference.mh.convert_data_to_unified_format(reference.read(
            ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt')) for name in reference_names]
        real = {key: np.stack([row[key] for row in rows]) for key in SPECS}
        np.savez_compressed(real_path, **real)
    rng = np.random.default_rng(20261224)
    counts = rng.multinomial(500, np.full(500, 1 / 500), size=2000).astype(np.float64)
    real_counts = rng.multinomial(500, np.full(500, 1 / 500), size=2000).astype(np.float64)
    draws = {arm: {key: [] for key in (*SPECS, 'collision_rate')} for arm in arms}
    for seed in (0, 1, 2):
        data = histograms(directory, seed, arms)
        for arm in arms:
            for key in (*SPECS, 'collision_rate'):
                sample = counts @ data[arm][key]
                point = data[arm][key].sum(0, keepdims=True)
                if key == 'collision_rate':
                    sample = sample[:, 0] / sample[:, 1] * 100
                    point = point[0, 0] / point[0, 1] * 100
                else:
                    sample = jensenshannon(sample, real_counts @ real[key], axis=1) ** 2 * SPECS[key][3]
                    point = jensenshannon(point, real[key].sum(0, keepdims=True), axis=1)[0] ** 2 * SPECS[key][3]
                np.testing.assert_allclose(point, points[seed][arm][key], rtol=1e-9, atol=1e-9)
                assert np.isfinite(sample).all()
                draws[arm][key].append(sample)
    draws = {arm: {key: np.mean(values, axis=0) for key, values in group.items()} for arm, group in draws.items()}
    contrasts = {}
    for arm in arms:
        for comparator in ('official', 'control'):
            if arm == comparator:
                continue
            contrasts[f'{arm}-{comparator}'] = {
                key: {'difference': float(np.mean([row[arm][key] - row[comparator][key] for row in points])),
                      'ci95': np.quantile(draws[arm][key] - draws[comparator][key], [.025, .975]).tolist()}
                for key in (*SPECS, 'collision_rate')}
    result = {'replicates': 2000, 'sources': 500, 'training_seeds': [0, 1, 2],
              'scope': 'exploratory pointwise intervals, conditional on these three checkpoints; no multiple-testing correction',
              'contrasts': contrasts}
    (directory / 'agent_paired_intervals.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('All seven metric point estimates verified and paired intervals complete.', flush=True)


if __name__ == '__main__':
    main()
