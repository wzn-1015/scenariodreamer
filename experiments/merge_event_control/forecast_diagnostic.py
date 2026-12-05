"""Compare the two constant-speed forecasts against recorded closed-loop motion."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, HERE, overlap_series, write_json
from geometry import CORRIDOR, make_merge


def prediction_errors(merge, ego, target, visible, steps):
    ego_s, ego_offset, ego_heading = merge.ego_path.project(ego)
    target_s, target_offset, target_heading = merge.actor_path.project(target)
    contact = np.flatnonzero(overlap_series(ego, target[:, None], visible[:, None]))
    stop = int(contact[0]) if len(contact) else len(ego)
    pose_matches = (visible & (ego_offset <= CORRIDOR) & (ego_heading >= 0.68)
                    & (target_offset <= CORRIDOR) & (target_heading >= 0.68))
    t = np.arange(0, stop - steps, 5)
    t = t[pose_matches[t] & visible[t + steps] & (ego_s[t] >= -45) & (ego_s[t] < 3)
          & (target_s[t] >= -45) & (target_s[t] < 3)]
    tf = t + steps
    horizon = steps * DT
    station_e = ego_s[t] + np.linalg.norm(ego[t, 2:4], axis=-1) * horizon
    station_t = target_s[t] + np.linalg.norm(target[t, 2:4], axis=-1) * horizon
    supported = (station_e <= merge.ego_path.s_end) & (station_t <= merge.actor_path.s_end)
    t, tf = t[supported], tf[supported]
    expected_e = merge.ego_path.position(station_e[supported])
    expected_t = merge.actor_path.position(station_t[supported])
    error_ref = np.linalg.norm(ego[tf, :2] - target[tf, :2], axis=-1)
    constant_velocity = (ego[t, :2] - target[t, :2]) + horizon * (ego[t, 2:4] - target[t, 2:4])
    flat_error = np.abs(np.linalg.norm(constant_velocity, axis=-1) - error_ref)
    road_error = np.abs(np.linalg.norm(expected_e - expected_t, axis=-1) - error_ref)
    return np.column_stack((flat_error, road_error))


def main(round_dir, cohort, arm):
    rows = json.loads((round_dir / 'collision_rows.json').read_text(encoding='utf-8'))
    manifest = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))
    cases = {case['scene']: case for case in manifest['scenes']}
    errors = defaultdict(list)
    for row in rows:
        if row['arm'] != arm:
            continue
        scene, seed = row['scene'], row['seed']
        with (cohort / 'maps' / scene).open('rb') as handle:
            merge = make_merge(pickle.load(handle), cases[scene])
        with np.load(cohort / 'trajectories' / f'{Path(scene).stem}_{seed}_{arm}.npz') as record:
            for steps in (6, 12, 24):
                error = prediction_errors(merge, record['ego'], record['actors'][:, merge.actor],
                                          record['visible'][:, merge.actor], steps)
                if len(error):
                    errors[steps].append(error)

    summary = []
    for steps, error in sorted(errors.items()):
        pooled = np.concatenate(error)
        difference = pooled[:, 1] - pooled[:, 0]
        summary.append({'horizon_s': steps * DT, 'paired_observations': len(pooled), 'rollouts': len(error),
                        'mean_error_xy_m': float(pooled[:, 0].mean()), 'mean_error_map_m': float(pooled[:, 1].mean()),
                        'median_paired_delta_map_minus_xy_m': float(np.median(difference))})
    write_json(round_dir / f'forecast_diagnostic_{arm}.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('--cohort', type=Path, default=HERE / 'waymo_prospective')
    parser.add_argument('--arm', default='original')
    args = parser.parse_args()
    main(args.round_dir, args.cohort, args.arm)
