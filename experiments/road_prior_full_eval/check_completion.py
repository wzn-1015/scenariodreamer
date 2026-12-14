"""Read-only progress/completion audit; never launches simulations."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    assert digest(HERE / 'run.py') == protocol['runner_sha256'], 'Runner changed.'
    for name, expected in protocol['protected_sha256'].items():
        assert digest(ROOT / name) == expected, f'Protected source changed: {name}'
    paths = sorted((HERE / 'episodes').glob('*/*.json'))
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    observed = {(r['scene'], r['arm'], r['policy'], r['seed']) for r in rows}
    assert len(observed) == len(rows), 'Duplicate episode identity.'
    summary = {'episode_attempts_finished': len(rows), 'target': 27000,
               'ok': sum(r['status']=='ok' for r in rows),
               'recorded_input_failures': sum(r['status']=='failed' for r in rows),
               'static_complete': (HERE / 'static_metrics.json').exists(),
               'report_exists': (HERE / 'RESULTS.md').exists(), 'protected_unchanged': True}
    manifest_path = HERE / 'scene_manifest.json'
    if manifest_path.exists():
        sources = json.loads(manifest_path.read_text(encoding='utf-8'))['sources']
        assert len(sources) == len({r['scene'] for r in sources}) == 500
        arms = ['official', *protocol['arms']]
        expected = {(r['scene'],arm,policy,seed) for r in sources for arm in arms
                    for policy in protocol['policies'] for seed in protocol['closed_loop_seeds']}
        assert observed <= expected, 'Episode outside the fixed cohort/protocol.'
        summary['missing_attempts'] = len(expected-observed)
        summary['complete'] = observed==expected and summary['static_complete'] and summary['report_exists']
    else:
        summary['complete'] = False
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
