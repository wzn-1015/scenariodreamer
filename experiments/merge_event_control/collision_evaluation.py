"""Measure first target contact and pre-contact plausibility from saved rollouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from geometry import CORRIDOR, GATE_OFFSET, make_merge


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from utils.collision_helpers import batched_collision_checker


BOX = [0, 1, 4, 5, 6]
DT = 0.1
BINARY_METRICS = ('target_collision', 'qualified_collision', 'qualified_merge_collision',
                  'unrelated_collision', 'target_left_corridor')


def overlap_series(vehicle, others, eligible):
    """Call the same separating-axis checker on visible pairs within bounding circles."""
    radius = np.linalg.norm(vehicle[:, 5:7], axis=-1)[:, None] / 2
    radius = radius + np.linalg.norm(others[:, :, 5:7], axis=-1) / 2
    distance = np.linalg.norm(vehicle[:, None, :2] - others[:, :, :2], axis=-1)
    near = eligible & (distance <= radius + 1e-6)
    overlap = np.zeros(len(vehicle), dtype=bool)
    for frame in np.flatnonzero(near.any(axis=1)):
        boxes = others[frame, near[frame]][:, BOX]
        overlap[frame] = batched_collision_checker(vehicle[frame, BOX][None, None], boxes[:, None]).any()
    return overlap


def kinematics(states, visible, stop):
    states = states[:stop]
    visible = visible[:stop]
    speed = np.linalg.norm(states[:, 2:4], axis=-1)
    valid = visible[1:] & visible[:-1]
    delta = np.diff(states[:, 4])
    yaw = np.abs((delta + np.pi) % (2 * np.pi) - np.pi) / DT
    accel = np.abs(np.diff(speed)) / DT
    return {
        'observed_intervals': int(valid.sum()),
        'abs_accel_p95_m_s2': float(np.quantile(accel[valid], 0.95)) if valid.any() else None,
        'abs_yaw_rate_p95_rad_s': float(np.quantile(yaw[valid], 0.95)) if valid.any() else None,
    }


def measure(merge, record, *, corridor=CORRIDOR):
    ego, traffic, visible = record['ego'], record['actors'], record['visible']
    target = traffic[:, merge.actor]
    target_visible = visible[:, merge.actor]
    recent = visible | np.concatenate([visible[:1], visible[:-1]])
    target_recent = recent[:, merge.actor]
    background = np.arange(traffic.shape[1]) != merge.actor
    pair = overlap_series(ego, target[:, None], target_recent[:, None])
    ego_other = overlap_series(ego, traffic[:, background], recent[:, background])
    target_other = overlap_series(target, traffic[:, background], target_recent[:, None] & recent[:, background])
    unrelated = ego_other | target_other
    ego_s, ego_offset, ego_heading = merge.ego_path.project(ego)
    target_s, target_offset, target_heading = merge.actor_path.project(target)
    ego_in = (ego_offset <= corridor) & (ego_heading >= 0.68)
    target_in = (target_offset <= corridor) & (target_heading >= 0.68)
    contacts = np.flatnonzero(pair)
    first = int(contacts[0]) if len(contacts) else None
    incident = np.flatnonzero(pair | unrelated)
    prefix = min(31, int(incident[0]) if len(incident) else len(ego))
    qualified = first is not None and first > 0 and (
        target_visible[:first].all() and ego_in[:first].all() and target_in[:first].all()
        and not unrelated[:first + 1].any()
    )
    ego_contact = float(ego_s[first] + GATE_OFFSET) if first is not None else None
    target_contact = float(target_s[first] + GATE_OFFSET) if first is not None else None
    return {
        'target_collision': first is not None,
        'qualified_collision': bool(qualified),
        'qualified_merge_collision': bool(qualified and -10 <= ego_contact <= 15 and -10 <= target_contact <= 15),
        'unrelated_collision': bool(unrelated.any()),
        'target_left_corridor': bool((target_visible & ~target_in).any()),
        'target_left_corridor_before_collision': bool((target_visible[:first] & ~target_in[:first]).any())
        if first is not None else None,
        'first_collision_s': first * DT if first is not None else None,
        'ego_contact_from_merge_start_m': ego_contact,
        'target_contact_from_merge_start_m': target_contact,
        'target_kinematics': kinematics(target, target_visible, prefix),
    }


def paired_summary(rows, arms, seeds):
    groups = defaultdict(list)
    for row in rows:
        if row['seed'] in seeds:
            groups[row['arm']].append(row)
    counts = {arm: {metric: sum(r[metric] for r in groups[arm]) for metric in BINARY_METRICS}
              for arm in arms}
    kinematic = {}
    for arm in arms:
        data = [row['target_kinematics'] for row in groups[arm]]
        kinematic[arm] = {'complete_three_second_windows': sum(r['observed_intervals'] == 30 for r in data)}
        for key in ('abs_accel_p95_m_s2', 'abs_yaw_rate_p95_rad_s'):
            values = [row[key] for row in data if row[key] is not None]
            kinematic[arm][f'median_{key}'] = float(np.median(values)) if values else None

    indexed = {(r['scene'], r['seed'], r['arm']): r for r in rows}
    scenes = sorted({r['scene'] for r in rows})
    resamples = np.random.default_rng(47).integers(0, len(scenes), (10000, len(scenes)))
    comparisons = []
    for base in arms[:-1]:
        for metric in BINARY_METRICS:
            delta = np.array([[int(indexed[scene, seed, arms[-1]][metric]) - int(indexed[scene, seed, base][metric])
                               for seed in seeds] for scene in scenes]).mean(axis=1)
            bounds = np.quantile(delta[resamples].mean(axis=1) * 100, [0.025, 0.975])
            comparisons.append({'arm': arms[-1], 'reference': base, 'metric': metric,
                                'delta_pp': float(100 * delta.mean()), 'scene_bootstrap_ci95_pp': bounds.tolist()})
    return {'seeds': seeds, 'pairs_per_arm': len(scenes) * len(seeds), 'counts': counts,
            'kinematics': kinematic, 'comparisons': comparisons}


def write_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def evaluate(destination, round_dir):
    plan = json.loads((round_dir / 'plan.json').read_text(encoding='utf-8-sig'))
    arms = plan['arms']
    seeds = [plan['prior_seed'], *plan['seeds']] if 'prior_seed' in plan else plan['seeds']
    cases = json.loads((destination / 'cohort_testing.json').read_text(encoding='utf-8'))['scenes']
    cases = [case for case in cases if case['candidate_vehicles']]
    trajectory_dir = 'trajectories_rl' if plan.get('ego_policy') == 'rl' else 'trajectories'
    paths = {(case['scene'], seed, arm): destination / trajectory_dir / f"{Path(case['scene']).stem}_{seed}_{arm}.npz"
             for case in cases for seed in seeds for arm in arms}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit(f'{len(missing)}/{len(paths)} rollouts missing; first missing: {missing[0]}')
    rows = []
    for case in cases:
        scene = case['scene']
        with (destination / 'maps' / scene).open('rb') as handle:
            merge = make_merge(pickle.load(handle), case)
        for seed in seeds:
            for arm in arms:
                with np.load(paths[scene, seed, arm]) as record:
                    rows.append({'scene': scene, 'seed': seed, 'arm': arm, **measure(merge, record)})
    summaries = [paired_summary(rows, arms, [seed]) for seed in seeds]
    if len(plan['seeds']) > 1:
        summaries.append(paired_summary(rows, arms, plan['seeds']))
    write_json(round_dir / 'collision_rows.json', rows)
    write_json(round_dir / 'collision_summary.json', summaries)
    for summary in summaries:
        print(summary['seeds'], summary['pairs_per_arm'], summary['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('--cohort', type=Path, default=HERE / 'waymo_prospective')
    args = parser.parse_args()
    evaluate(args.cohort, args.round_dir)
