"""Report invalid vehicle boxes without removing any generated source scene."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    results = {}
    for seed in (0, 1, 2):
        directory = args.experiment / f'static_seed{seed}'
        manifest = json.loads((directory / 'scene_manifest.json').read_text())['sources']
        assert len(manifest) == len({item['scene'] for item in manifest}) == 500
        totals = {}
        previous, batch = None, None
        for item in manifest:
            if previous != item['batch']:
                previous = item['batch']
                with (directory / 'paired_batches' / previous).open('rb') as handle:
                    batch = pickle.load(handle)
            for arm, scenes in batch['arms'].items():
                raw = scenes[item['scene']]
                vehicles = np.asarray(raw['agent_states'])[np.asarray(raw['agent_types']).argmax(-1) == 0]
                finite = np.isfinite(vehicles).all(-1)
                valid = finite & (vehicles[:, 5] > 0) & (vehicles[:, 6] > 0)
                row = totals.setdefault(arm, {'vehicles': 0, 'invalid_vehicles': 0, 'invalid_scenes': 0})
                row['vehicles'] += len(vehicles)
                row['invalid_vehicles'] += int((~valid).sum())
                row['invalid_scenes'] += int(not valid.all())
        for row in totals.values():
            row['invalid_vehicle_percent'] = row['invalid_vehicles'] / max(row['vehicles'], 1) * 100
            row['invalid_scene_percent'] = row['invalid_scenes'] / 500 * 100
        results[str(seed)] = totals
    (args.experiment / 'geometry_validity.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
