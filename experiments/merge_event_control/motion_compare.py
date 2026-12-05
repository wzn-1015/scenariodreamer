"""Compare motion over identical observed pre-contact windows in paired rollouts."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, HERE, overlap_series, write_json
from geometry import CORRIDOR, make_merge


def trajectory_directory(cohort, plan):
    return cohort / ('trajectories_rl' if plan.get('ego_policy') == 'rl' else 'trajectories')


def observed_prefix(record, actor):
    ego, traffic, visible = record['ego'], record['actors'], record['visible']
    recent = visible | np.concatenate([visible[:1], visible[:-1]])
    others = np.arange(traffic.shape[1]) != actor
    target = traffic[:, actor]
    any_ego_contact = overlap_series(ego, traffic, recent)
    target_other = overlap_series(target, traffic[:, others], recent[:, actor, None] & recent[:, others])
    cutoff = np.flatnonzero(any_ego_contact | target_other | ~visible[:, actor])
    return target[:int(cutoff[0])] if len(cutoff) else target


def motion_features(states, target_route):
    speed = np.linalg.norm(states[:, 2:4], axis=-1)
    delta = np.diff(states[:, 4])
    yaw = np.abs((delta + np.pi) % (2 * np.pi) - np.pi) / DT
    stride = 5
    period = stride * DT
    accel = (speed[stride:] - speed[:-stride]) / period
    jerk = (accel[stride:] - accel[:-stride]) / period
    _, lateral, heading = target_route.project(states)
    return [np.quantile(np.abs(accel), 0.95), np.quantile(np.abs(jerk), 0.95), np.quantile(yaw, 0.95),
            np.mean((lateral > CORRIDOR) | (heading < 0.68))]


def compare(round_dir, cohort, reference, treatment):
    plan = json.loads((round_dir / 'plan.json').read_text(encoding='utf-8-sig'))
    cases = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))['scenes']
    cases = [case for case in cases if case['candidate_vehicles']]
    trajectories = trajectory_directory(cohort, plan)
    metrics = []
    for case in cases:
        scene = case['scene']
        with (cohort / 'maps' / scene).open('rb') as handle:
            merge = make_merge(pickle.load(handle), case)
        for seed in plan['seeds']:
            prefixes = []
            for arm in (reference, treatment):
                with np.load(trajectories / f"{Path(scene).stem}_{seed}_{arm}.npz") as record:
                    prefixes.append(observed_prefix(record, merge.actor))
            common = min(31, *map(len, prefixes))
            if common >= 11:
                metrics.append([motion_features(prefix[:common], merge.actor_path) for prefix in prefixes])
    if not metrics:
        raise RuntimeError('No paired one-second pre-contact windows')
    values = np.asarray(metrics)
    keys = ('abs_accel_p95_m_s2', 'abs_jerk_p95_m_s3', 'abs_yaw_rate_p95_rad_s', 'off_corridor_fraction')
    medians = np.median(values, axis=0)
    result = {'all_pairs': len(cases) * len(plan['seeds']), 'observed_pairs': len(values),
              'medians': {name: dict(zip(keys, row.tolist())) for name, row in zip((reference, treatment), medians)}}
    write_json(round_dir / f'motion_{reference}_vs_{treatment}.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('reference')
    parser.add_argument('treatment')
    parser.add_argument('--cohort', type=Path, default=HERE / 'waymo_prospective')
    args = parser.parse_args()
    compare(args.round_dir, args.cohort, args.reference, args.treatment)
