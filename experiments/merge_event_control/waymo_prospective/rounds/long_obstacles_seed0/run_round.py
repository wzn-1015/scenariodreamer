import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

ROOT = Path(r'D:\scenario-dreamer')
HERE = ROOT / 'experiments/merge_event_control'
COHORT = HERE / 'waymo_prospective'
ROUND = COHORT / 'rounds/long_obstacles_seed0'
OUTPUT = Path(r'C:\Users\lenovo\Documents\Codex\2026-12-02\d-scenario-dreamer-experiments-merge-event\outputs')
plan = json.loads((ROUND / 'plan.json').read_text(encoding='utf-8'))
assert json.loads((ROUND / 'verification.json').read_text())['late_collision_penalty_detected']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_inputs():
    assert sha(COHORT / 'cohort_testing.json') == plan['cohort_sha256']
    for name, digest in plan['control_sha256'].items():
        assert sha(COHORT / 'trajectories' / name) == digest, name
    for name, digest in plan['map_sha256'].items():
        assert sha(COHORT / 'maps' / name) == digest, name

def execute(name, arguments):
    command = [sys.executable, str(HERE / arguments[0]), *arguments[1:]]
    with (ROUND / (name + '.log')).open('a', encoding='utf-8') as log:
        log.write('\nCOMMAND ' + json.dumps(command) + '\n')
        log.flush()
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        print(json.dumps({'stage': name, 'pid': process.pid}), flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f'{name} failed with exit code {code}; see {ROUND / (name + ".log")}')

environment = os.environ.copy()
environment.update(PROJECT_ROOT=ROOT.as_posix(), SCRATCH_ROOT=ROOT.as_posix(), DATASET_ROOT=ROOT.as_posix(),
                   PYTHONPATH=str(ROOT), PYTHONUTF8='1', MPLBACKEND='Agg', WANDB_MODE='disabled')
lock_path = HERE / '.long_obstacles_round.lock'
lock = lock_path.open('a+b')
import msvcrt
lock.seek(0)
lock.write(b'0')
lock.flush()
lock.seek(0)
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
try:
    check_inputs()
    before = {p.name for p in (COHORT / 'trajectories').glob('*.npz')}
    arms = [*plan['controls'], *plan['new_arms']]
    execute('rollout', ['rollout.py', '--prospective', '--fast-idm', '--seeds', '0', '--arms', *arms])
    for scene in plan['scenes']:
        for arm in arms:
            path = COHORT / 'trajectories' / f'{Path(scene).stem}_0_{arm}.npz'
            with np.load(path) as record:
                assert {'ego', 'actors', 'visible', 'outcomes'} <= set(record.files)
                outcome = json.loads(record['outcomes'].item())
                assert len(record['ego']) == outcome['steps'] + 1
                assert np.isfinite(record['ego']).all()
                assert outcome.get('guidance', {}).get('max_k', 32) <= 32
    check_inputs()
    execute('evaluate', ['evaluate.py', '--prospective'])
    execute('report', ['report.py', '--prospective', '--simple-routes', '--tag', 'long_obstacles', '--arms', *arms])
    rows = json.loads((COHORT / 'outcomes.json').read_text())
    grouped = {(r['scene'], r['seed'], r['arm']): r for r in rows}
    comparisons = {}
    rng = np.random.default_rng(47)
    resamples = rng.integers(0, len(plan['scenes']), (10000, len(plan['scenes'])))
    for new, control, objective in [('envelope_long_obstacles', 'envelope', 'target_behind'),
                                     ('envelope_long_obstacles_ahead', 'envelope_ahead', 'target_ahead')]:
        pairs = [(grouped[s, 0, new], grouped[s, 0, control]) for s in plan['scenes']]
        changes = [int(a[objective]) - int(b[objective]) for a, b in pairs]
        comparisons[new] = {
            'control': control, 'objective': objective, 'pairs': len(pairs),
            'new_successes': sum(a[objective] and not b[objective] for a, b in pairs),
            'lost_successes': sum(b[objective] and not a[objective] for a, b in pairs),
            'delta_pp': float(100 * np.mean(changes)),
            'scene_bootstrap_ci95_pp': (100 * np.quantile(np.asarray(changes)[resamples].mean(axis=1), [0.025, 0.975])).tolist(),
            'changed_scenes': [s for s, (a, b) in zip(plan['scenes'], pairs)
                               if any(a[k] != b[k] for k in ('target_behind', 'target_ahead', 'collision', 'target_background_collision', 'target_corridor_loss'))],
        }
    after = {p.name for p in (COHORT / 'trajectories').glob('*.npz')}
    result = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'new_rollouts': len(after - before),
              'reused_controls': 42, 'comparisons_to_joint_lookahead': comparisons,
              'inputs_and_controls_unchanged': True}
    (ROUND / 'completion.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'long_obstacles_results.md').write_bytes((COHORT / 'RESULTS_long_obstacles_simple_routes.md').read_bytes())
    (OUTPUT / 'long_obstacles_comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)
finally:
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    lock.close()
