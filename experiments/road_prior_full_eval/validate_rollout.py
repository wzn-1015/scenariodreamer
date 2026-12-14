"""Execute the first fixed cohort source through all arms/policies/seeds.

These are actual authorized episode records, reused by the full run, not an
additional pilot or tuning experiment. No parameters are changed based on them.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('full_road_prior_evaluator', HERE / 'run.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def main():
    plan = evaluation.protocol()
    first = None
    for path in sorted((HERE / 'paired_batches').glob('*.pkl')):
        batch = evaluation.read(path)
        if batch['eligible']:
            key = batch['eligible'][0]
            first = key, {arm: batch['arms'][arm][key] for arm in evaluation.ARMS}, batch['routes'][key]
            break
    if first is None:
        raise RuntimeError('No fixed-cohort source has yet been generated.')
    # Only the data iterator is restricted; simulator, policies and metrics are
    # the exact full evaluator implementation. All 54 records persist for reuse.
    evaluation.source_scenes = lambda: iter([first])
    evaluation.closed_loop()
    assert evaluation.protected() == plan['protected_sha256']
    print('First cohort source completed for every arm/policy/seed.', flush=True)


if __name__ == '__main__':
    main()
