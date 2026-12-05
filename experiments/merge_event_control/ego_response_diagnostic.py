"""Test whether the observed ego acceleration improves map-based relative position forecasting."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, HERE, overlap_series, write_json
from geometry import CORRIDOR, make_merge


HISTORY_STEPS = 5


def response_errors(merge, ego, target, visible, steps):
    ego_s, ego_d, ego_dir = merge.ego_path.project(ego)
    actor_s, actor_d, actor_dir = merge.actor_path.project(target)
    contact = np.flatnonzero(overlap_series(ego, target[:, None], visible[:, None]))
    stop = int(contact[0]) if len(contact) else len(ego)
    start = np.arange(HISTORY_STEPS, stop - steps, 5)
    joint_observation = (visible & (ego_d <= CORRIDOR) & (actor_d <= CORRIDOR)
                         & (ego_dir >= 0.68) & (actor_dir >= 0.68)
                         & (ego_s >= -45) & (ego_s < 3) & (actor_s >= -45) & (actor_s < 3))
    start = start[joint_observation[start] & visible[start + steps]]
    end = start + steps
    ego_speed = np.linalg.norm(ego[start, 2:4], axis=-1)
    previous_speed = np.linalg.norm(ego[start - HISTORY_STEPS, 2:4], axis=-1)
    ego_accel = np.clip((ego_speed - previous_speed) / (DT * HISTORY_STEPS), -4.0, 3.0)
    actor_speed = np.linalg.norm(target[start, 2:4], axis=-1)
    times = DT * np.arange(steps + 1)
    response = ego_speed[:, None] + ego_accel[:, None] * 0.6 * (1 - np.exp(-times / 0.6))
    speed = np.maximum(0.0, response)
    ego_motion = (0.5 * (speed[:, :-1] + speed[:, 1:])).sum(axis=1) * DT
    actor_future_s = actor_s[start] + actor_speed * times[-1]
    cv_ego_s = ego_s[start] + ego_speed * times[-1]
    response_ego_s = ego_s[start] + ego_motion
    valid = ((actor_future_s <= merge.actor_path.s_end) & (cv_ego_s <= merge.ego_path.s_end)
             & (response_ego_s <= merge.ego_path.s_end))
    actor_xy = merge.actor_path.position(actor_future_s[valid])
    ego_cv = merge.ego_path.position(cv_ego_s[valid])
    ego_response = merge.ego_path.position(response_ego_s[valid])
    target_end = target[end[valid], :2]
    ego_end = ego[end[valid], :2]
    truth = np.linalg.norm(target_end - ego_end, axis=-1)
    return np.column_stack((np.abs(np.linalg.norm(actor_xy - ego_cv, axis=-1) - truth),
                            np.abs(np.linalg.norm(actor_xy - ego_response, axis=-1) - truth)))


def run(cohort, output):
    cases = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))['scenes']
    groups = defaultdict(list)
    for case in cases:
        scene = case['scene']
        with (cohort / 'maps' / scene).open('rb') as handle:
            merge = make_merge(pickle.load(handle), case)
        for label, folder in [('idm', 'trajectories'), ('rl', 'trajectories_rl')]:
            file = cohort / folder / f'{Path(scene).stem}_0_original.npz'
            with np.load(file) as record:
                for steps in (6, 12, 24):
                    errors = response_errors(merge, record['ego'], record['actors'][:, merge.actor],
                                             record['visible'][:, merge.actor], steps)
                    if len(errors):
                        groups[label, steps].append(errors)
    rows = []
    for (label, steps), scene_errors in sorted(groups.items()):
        by_rollout = np.asarray([e.mean(axis=0) for e in scene_errors])
        avg = by_rollout.mean(axis=0)
        rows.append({'policy': label, 'horizon_s': round(steps * DT, 1), 'scenes': len(by_rollout),
                     'observed_windows': sum(len(e) for e in scene_errors), 'cv_mae_m': float(avg[0]),
                     'response_mae_m': float(avg[1]),
                     'scenes_helped': int((by_rollout[:, 1] < by_rollout[:, 0]).sum())})
    write_json(output, rows)
    print(json.dumps(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cohort', type=Path, default=HERE / 'waymo_prospective')
    args = parser.parse_args()
    run(args.cohort, args.output)
