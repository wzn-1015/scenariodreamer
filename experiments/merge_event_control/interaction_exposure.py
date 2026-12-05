"""Measure realized close encounters in the assigned merge zone, independently of scoring."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import HERE, overlap_series, write_json
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from utils.collision_helpers import compute_corners


def points_to_edges(points, polygon):
    segment = np.roll(polygon, -1, axis=1) - polygon
    relative = points[:, :, None] - polygon[:, None]
    length_sq = np.square(segment).sum(axis=-1)
    fraction = np.clip((relative * segment[:, None]).sum(axis=-1) / np.maximum(length_sq[:, None], 1e-12), 0, 1)
    return np.linalg.norm(relative - fraction[..., None] * segment[:, None], axis=-1).min(axis=(1, 2))


def corners(states):
    return compute_corners(states[None, :, :2], states[None, :, 4], states[None, :, 5], states[None, :, 6])[0]


def clearance(merge, record):
    ego, actors, visible = record['ego'], record['actors'], record['visible']
    target = actors[:, merge.actor]
    recent = visible | np.concatenate([visible[:1], visible[:-1]])
    background = np.arange(actors.shape[1]) != merge.actor
    unrelated = overlap_series(ego, actors[:, background], recent[:, background])
    unrelated |= overlap_series(target, actors[:, background], recent[:, merge.actor, None] & recent[:, background])
    pair = overlap_series(ego, target[:, None], recent[:, merge.actor, None])
    valid = visible[:, merge.actor] & ~np.logical_or.accumulate(unrelated)
    # Include first pair contact, then discard post-contact states.
    valid[1:] &= ~np.logical_or.accumulate(pair[:-1])
    for path, states in [(merge.ego_path, ego), (merge.actor_path, target)]:
        s, offset, direction = path.project(states)
        start_relative = s + GATE_OFFSET
        valid &= ((start_relative >= -10) & (start_relative <= 15) & (offset <= CORRIDOR) & (direction >= 0.68))
    if not valid.any():
        return None
    ego_boxes, target_boxes = corners(ego[valid]), corners(target[valid])
    distance = np.minimum(points_to_edges(ego_boxes, target_boxes), points_to_edges(target_boxes, ego_boxes))
    distance[pair[valid]] = 0.0
    return float(distance.min())


def run(round_dir, cohort):
    manifest = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))
    plan = json.loads((round_dir / 'plan.json').read_text(encoding='utf-8-sig'))
    trajectories = cohort / ('trajectories_rl' if plan.get('ego_policy') == 'rl' else 'trajectories')
    rows = []
    for case in manifest['scenes']:
        scene = case['scene']
        with (cohort / 'maps' / scene).open('rb') as handle:
            merge = make_merge(pickle.load(handle), case)
        for seed in plan['seeds']:
            for arm in plan['arms']:
                filename = trajectories / f'{Path(scene).stem}_{seed}_{arm}.npz'
                with np.load(filename) as record:
                    rows.append({'scene': scene, 'seed': seed, 'arm': arm, 'clearance_m': clearance(merge, record)})
    thresholds = (0.5, 1.0, 2.0)
    summary = []
    for arm in plan['arms']:
        selected = [row['clearance_m'] for row in rows if row['arm'] == arm]
        observed = [value for value in selected if value is not None]
        summary.append({'arm': arm, 'n': len(selected), 'joint_zone_occupancy': len(observed),
                        'within_threshold': {str(t): sum(value <= t for value in observed) for t in thresholds}})
    write_json(round_dir / 'exposure_rows.json', rows)
    write_json(round_dir / 'exposure_summary.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('--cohort', type=Path, default=HERE / 'waymo_prospective')
    args = parser.parse_args()
    run(args.round_dir, args.cohort)
