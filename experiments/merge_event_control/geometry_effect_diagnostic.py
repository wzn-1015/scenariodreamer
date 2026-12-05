"""Explore whether initial road-vs-XY forecast disagreement explains paired effects."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import write_json
from geometry import make_merge


def initial_disagreement(merge, scenario):
    ego, target = scenario['agents'][-1, 0], scenario['agents'][merge.actor, 0]
    horizon = 2.4
    roadmap = []
    projected = []
    for path, state in [(merge.ego_path, ego), (merge.actor_path, target)]:
        station = path.project(state)[0][0] + horizon * np.linalg.norm(state[2:4])
        roadmap.append(path.position(station))
        projected.append(state[:2] + horizon * state[2:4])
    return float(np.linalg.norm((roadmap[0] - roadmap[1]) - (projected[0] - projected[1])))


def run(round_dir, cohort):
    rows = json.loads((round_dir / 'collision_rows.json').read_text(encoding='utf-8'))
    cases = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))['scenes']
    by_key = {(r['scene'], r['seed'], r['arm']): r for r in rows}
    seeds = sorted({row['seed'] for row in rows})
    comparison = []
    for case in cases:
        scene = case['scene']
        with (cohort / 'maps' / scene).open('rb') as handle:
            scenario = pickle.load(handle)
        disagreement = initial_disagreement(make_merge(scenario, case), scenario)
        successes = [sum(by_key[scene, seed, arm]['qualified_merge_collision'] for seed in seeds)
                     for arm in ('risk_distance', 'risk_route')]
        comparison.append({'scene': scene, 'initial_disagreement_m': disagreement, 'xy_hits': successes[0],
                           'map_hits': successes[1]})
    median = float(np.median([row['initial_disagreement_m'] for row in comparison]))
    groups = {'lower': [], 'higher': []}
    for row in comparison:
        group = 'higher' if row['initial_disagreement_m'] > median else 'lower'
        groups[group].append(row)
    result = {name: {'scenes': len(group), 'pairs': len(group) * len(seeds),
                     'xy_hits': sum(row['xy_hits'] for row in group), 'map_hits': sum(row['map_hits'] for row in group)}
              for name, group in groups.items()}
    summary = {'exploratory': True, 'seed_values': seeds, 'median_disagreement_m': median, 'counts': result}
    write_json(round_dir / 'geometry_effect.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('cohort', type=Path)
    args = parser.parse_args()
    run(args.round_dir, args.cohort)
