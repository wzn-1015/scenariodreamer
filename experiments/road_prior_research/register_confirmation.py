"""Register the untouched confirmation cohort before selecting further methods."""

import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    with (ROOT / 'metadata/waymo_eval_set.pkl').open('rb') as handle:
        files = list(dict.fromkeys(pickle.load(handle)['files']))
    diagnostic = set(np.random.default_rng(20261206).choice(files, 500, replace=False).tolist())
    previous = ROOT / 'experiments/road_prior_geometry'
    development = set(json.loads((previous / 'static_seed0/reference_manifest.json').read_text()))
    reconstruction = set(json.loads((ROOT / 'experiments/road_prior_l2o_v3/manifest.json').read_text())['test'])
    eligible = [name for name in files if name not in diagnostic | development | reconstruction]
    references = np.random.default_rng(20261219).choice(eligible, 1000, replace=False).tolist()
    protocol = {
        'status': 'registered, not yet generated or evaluated',
        'purpose': 'confirmation only after method and hyperparameters are frozen',
        'source_prefixes': ['confirmation_20261219_0', 'confirmation_20261219_1', 'confirmation_20261219_2'],
        'generated_sources_per_prefix': 500,
        'shared_initial_noise_across_methods': True,
        'selection': 'official baseline validity only; retain all method failures',
        'real_reference_names': references,
        'real_reference_count': len(references),
        'reference_sha256': hashlib.sha256(json.dumps(references).encode()).hexdigest(),
        'excluded_sets': {'old_diagnostic': len(diagnostic), 'current_development': len(development),
                          'reconstruction_test': len(reconstruction)},
        'success_criterion': 'paired improvement in primary road/collision metrics with distribution-quality and count controls',
        'reporting': 'include all configured metrics, latency, failed cases, seed dispersion and cluster intervals',
    }
    path = HERE / 'confirmation_protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print('Registered 1500 future generated source scenes and 1000 disjoint real reference names.')


if __name__ == '__main__':
    main()
