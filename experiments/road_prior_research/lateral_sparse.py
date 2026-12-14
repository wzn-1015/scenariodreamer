"""Compare equal-budget static vehicle rankings under a shared spacing guard."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import lateral_spacing as spacing


cal = spacing.cal
base = spacing.BASE
here = spacing.HERE
ARMS = ('nearest_origin', 'largest_displacement', 'measured_gain')
SLOTS = 2


def candidate_sets(scene, proposal):
    vehicles = scene['vehicles']
    changed = proposal['vehicles']
    displacement = np.linalg.norm(changed[:, :2] - vehicles[:, :2], axis=1)
    eligible = np.flatnonzero(displacement > 1e-5)
    if not len(eligible):
        return dict.fromkeys(ARMS, eligible)
    distance = np.linalg.norm(vehicles[eligible, :2], axis=1)
    road_gain = base.distances(scene) - base.distances(proposal)
    ranks = (distance, -displacement[eligible], -road_gain[eligible])
    return {arm: eligible[np.argsort(rank, kind='stable')[:SLOTS]]
            for arm, rank in zip(ARMS, ranks, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    started = time.perf_counter()
    source = here / 'lateral_validation'
    cohort = cal.read_json(source / 'protocol.json')
    results = {'protocol': {'source_sha256': base.reference.sha(source / 'protocol.json'),
                            'script_sha256': base.reference.sha(Path(__file__)),
                            'max_attempts_per_scene': SLOTS, 'closed_loop': False, 'confirmation': False}}
    groups = {arm: [] for arm in ARMS}
    original = []
    rows = []
    for name in cohort['validation_generated']:
        filename = Path(name).with_suffix('.pkl')
        before, _, identities = base.reference.read(cal.BASELINE / filename)
        variants, _ = base.reference.read(source / filename)
        for scene, candidate, identity in zip(before, variants['conditional'], identities, strict=True):
            detail = {'scene': identity['scene']}
            for arm, indices in candidate_sets(scene, candidate).items():
                proposal = scene['vehicles'].copy()
                proposal[indices, :2] = candidate['vehicles'][indices, :2]
                updated, record = spacing.accept(scene, {**scene, 'vehicles': proposal})
                groups[arm].append(updated)
                detail[arm] = {'indices': indices.tolist(), **record}
            original.append(scene)
            rows.append(detail)
    real = [base.METRICS.convert_data_to_unified_format(base.reference.read(
        spacing.ROOT_PATH / name), 'waymo_gt') for name in cohort['validation_real']]
    baseline = cal.read_json(source / 'completion.json')['arms']['official']
    maps = {key: value for key, value in baseline.items() if key.startswith(('route_', 'endpoint_', 'frechet_'))}
    metrics = {'official': baseline, **{arm: {**maps, **base.evaluate(v, real)} for arm, v in groups.items()}}
    results.update({
        'arms': metrics, 'rows': rows,
        'recovered_road_delta_ci95_m': {arm: spacing.road_interval(original, items) for arm, items in groups.items()},
        'seconds': time.perf_counter() - started,
    })
    if not (out / 'three_line_table.html').exists():
        cal.output_table(out / 'three_line_table.html', metrics)
    base.write_result(out / 'completion.json', results)
    print(json.dumps({arm: metrics[arm]['vehicle_centerline_distance_m'] for arm in metrics}))


if __name__ == '__main__':
    main()
