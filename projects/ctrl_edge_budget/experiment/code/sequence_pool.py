"""Pool completed sequence readouts without rerunning inference or fitting."""

import argparse
from pathlib import Path

import numpy as np

import audit
import sequence_chain as chain
import sequence_coupling as coupling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--replication', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--coupling', action='store_true')
    args = parser.parse_args()
    cohorts = (args.initial, args.replication)
    protocols = [audit.load(path / 'protocol.json') for path in cohorts]
    first, second = protocols
    match = (first.get('frozen_coupling_sha256') == second.get('frozen_coupling_sha256')
             and first.get('reused_completed_pilot_arms')) if args.coupling else (
                 second['frozen_sequence_sha256'] == audit.digest(args.initial / 'protocol.json'))
    if not match:
        raise ValueError('Replication does not use the frozen initial protocol')
    if set(first['test_scenes']) & set(second['test_scenes']):
        raise ValueError('Duplicate evaluation scene')
    rows = []
    for path, protocol in zip(cohorts, protocols, strict=True):
        if audit.load(path / 'completion.json')['scenes'] != len(protocol['test_scenes']):
            raise ValueError(f'Incomplete cohort: {path}')
        rows.extend(audit.load(path / f'{name}.json') for name in protocol['test_scenes'])
    args.output.mkdir(exist_ok=False)
    arms = coupling.REPLICATION_ARMS if args.coupling else chain.ARMS
    title = '保持单步边际的动作耦合' if args.coupling else '跨步动作后验'
    report = chain.table_summary(rows, arms, args.output, f'{title} · 两个独立开发集合并')
    if args.coupling:
        draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
        for base in ('shuffled_causal', 'token_persistence_causal'):
            differences = {}
            for key in ('ade_m', 'token_nll', *chain.MOTION):
                values = np.array([r['arms']['coupling_causal'][key]-r['arms'][base][key] for r in rows])
                differences[key] = np.quantile(values[draws].mean(1), [.025, .975]).tolist()
            report['paired_ci95'][f'coupling_causal-{base}'] = differences
    report['cohort_sizes'] = [len(p['test_scenes']) for p in protocols]
    report['source_protocol_sha256'] = [audit.digest(p / 'protocol.json') for p in cohorts]
    report['confirmation'] = False
    report['closed_loop'] = False
    audit.save(args.output / 'completion.json', report)


if __name__ == '__main__':
    main()
