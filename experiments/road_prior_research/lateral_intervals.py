"""Paired scene bootstrap with the official marginal JSD histograms."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

import lateral_spacing as spacing


cal = spacing.cal
base = spacing.BASE
here = spacing.HERE
output = here / 'lateral_spacing_validation'


def histogram(scene):
    vehicles = scene['vehicles']
    lanes = base.METRICS.resample_lanes(scene['lanes'], num_points=100)
    road = base.METRICS.get_onroad_vehicles(vehicles, lanes)
    lat = base.METRICS.get_lateral_devs(road, lanes) if len(road) else np.empty(0)
    return (np.histogram(lat.clip(0, 1.5), np.arange(0., 1.5 + .1, .1))[0],
            np.histogram(spacing.nearest(vehicles).clip(0, 50), np.arange(51))[0])


def measures(scenes, indices, reference):
    geometry = [base.distances(scene) for scene in scenes]
    geometry = np.array([[len(row), row.sum(), (row > 1.5).sum()] for row in geometry])
    draws = geometry[indices].sum(1)
    jsds = []
    for histograms, ref in zip(zip(*(histogram(scene) for scene in scenes)), reference, strict=True):
        counts = np.stack(histograms)[indices].sum(1)
        jsds.append(jensenshannon(counts, np.broadcast_to(ref, counts.shape), axis=1)**2 * 10.)
    return (draws[:, 1] / draws[:, 0], draws[:, 2] / draws[:, 0] * 100, *jsds)


def main():
    result_path = output / 'paired_intervals.json'
    if result_path.exists():
        print(f'Already complete: {result_path}')
        return
    protocol = cal.read_json(here / 'lateral_validation/protocol.json')
    baseline = cal.read_json(output / 'completion.json')['arms']
    reference = [base.METRICS.convert_data_to_unified_format(base.reference.read(
        spacing.ROOT_PATH / name), 'waymo_gt') for name in protocol['validation_real']]
    groups = {}
    for name in protocol['validation_generated']:
        filename = Path(name).with_suffix('.pkl')
        official, projected, _ = base.reference.read(cal.BASELINE / filename)
        first, _ = base.reference.read(here / 'lateral_validation' / filename)
        second, _ = base.reference.read(here / 'lateral_readout_validation' / filename)
        third, _ = base.reference.read(output / filename)
        for arm, scenes in dict(official=official, projection=projected, **first, **second,
                                conditional_exact_spacing=third).items():
            groups.setdefault(arm, []).extend(scenes)
    ref_histograms = [np.stack(hist).sum(0) for hist in zip(*(histogram(scene) for scene in reference))]
    indices = np.random.default_rng(20261211).integers(len(reference), size=(2000, len(reference)))
    point = np.arange(len(reference))[None, :]
    baseline_draws = measures(groups['official'], indices, ref_histograms)
    ref_gaps = np.concatenate([spacing.nearest(scene['vehicles']) for scene in reference])
    keys = ('vehicle_centerline_distance_m', 'vehicle_centerline_over_1_5m_percent',
            'lat_dev_jsd', 'nearest_dist_jsd')
    results = {}
    for arm, scenes in groups.items():
        np.testing.assert_allclose(np.asarray(measures(scenes, point, ref_histograms))[:, 0],
                                   [baseline[arm][key] for key in keys], atol=5e-6, rtol=0)
        draw = measures(scenes, indices, ref_histograms)
        intervals = [np.quantile(value - official, [.025, .975]).tolist()
                     for value, official in zip(draw, baseline_draws, strict=True)]
        results[arm] = {
            'paired_delta_ci95_vs_official': dict(zip(keys, intervals, strict=True)),
            'continuous_gap_wasserstein_to_real_m': wasserstein_distance(
                np.concatenate([spacing.nearest(scene['vehicles']) for scene in scenes]), ref_gaps),
        }
    base.write_result(result_path, {'scope': '2000 scene-cluster paired draws with fixed real histograms',
                                    'script_sha256': base.reference.sha(Path(__file__)), 'arms': results})
    print(f'Point estimates verified and paired intervals complete: {result_path}')


if __name__ == '__main__':
    main()
