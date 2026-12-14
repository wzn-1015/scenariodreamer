"""Read-only barrier: fail unless plan, approvals and protected sources are ready.

Call this before importing/loading models, scanning data, sampling or rolling out.
This module never starts an experiment and does not make a Git commit.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN = HERE / 'plan.json'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, stderr=subprocess.PIPE)


def check():
    relative = PLAN.relative_to(ROOT).as_posix()
    payload = PLAN.read_bytes()
    plan = json.loads(payload)
    try:
        committed = git('show', 'HEAD:' + relative)
    except subprocess.CalledProcessError as error:
        raise RuntimeError('STOP: plan.json is not committed in HEAD; no experiment may run.') from error
    if committed != payload:
        raise RuntimeError('STOP: working plan.json differs from committed HEAD.')
    approvals_path = HERE / 'clarification_resolution.json'
    if not approvals_path.is_file():
        raise RuntimeError('STOP: user decisions have no recorded resolution.')
    approvals = json.loads(approvals_path.read_text(encoding='utf-8'))
    expected_sha = hashlib.sha256(payload).hexdigest()
    if approvals.get('plan_sha256') != expected_sha:
        raise RuntimeError('STOP: clarification resolution is not bound to this exact plan.')
    if plan['preregistration'].get('pending_user_clarifications'):
        raise RuntimeError('STOP: plan still contains pending scientific definitions.')
    required = plan['preregistration'].get('resolved_clarifications', [])
    if not required:
        raise RuntimeError('STOP: resolved-decision requirements are missing.')
    for key in required:
        if approvals.get('resolved', {}).get(key) is not True:
            raise RuntimeError('STOP: unresolved clarification: ' + key)
    if approvals.get('frozen') is not True:
        raise RuntimeError('STOP: plan freeze has not been recorded.')
    timing = plan.get('runtime_notes', {})
    pilot_ids = timing.get('timing_scene_ids', [])
    if len(pilot_ids) != 5 or len(set(pilot_ids)) != 5 or pilot_ids != plan['sample'].get('excluded_timing_ids'):
        raise RuntimeError('STOP: timing scene exclusion is not fixed correctly.')
    if timing.get('measurement_status') != 'completed':
        raise RuntimeError('STOP: required five-scene timing has not completed.')
    estimate = timing.get('estimated_total_seconds')
    if estimate is None or estimate > timing['stop_threshold_seconds']:
        raise RuntimeError('STOP: total runtime is unknown or exceeds the user seven-day limit.')
    try:
        committed_approvals = git('show', 'HEAD:' + approvals_path.relative_to(ROOT).as_posix())
    except subprocess.CalledProcessError as error:
        raise RuntimeError('STOP: clarification resolution must also be committed before running.') from error
    if committed_approvals != approvals_path.read_bytes():
        raise RuntimeError('STOP: clarification resolution differs from committed HEAD.')
    if git('diff', 'HEAD', '--', 'models/', 'nn_modules/'):
        raise RuntimeError('STOP: protected model source differs from HEAD.')
    if git('ls-files', '--others', '--exclude-standard', '--', 'models/', 'nn_modules/'):
        raise RuntimeError('STOP: untracked files exist in a protected model directory.')
    baseline = json.loads((ROOT / 'experiments/baseline_repro/reevaluated_metrics.json').read_text(encoding='utf-8'))
    if (baseline.get('n_generated') != 50000 or baseline.get('n_ground_truth') != 50000
            or len(baseline.get('lane_metrics', {})) != 8 or len(baseline.get('agent_metrics', {})) != 7):
        raise RuntimeError('STOP: required full baseline evaluation is incomplete.')
    protected = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for folder in ('models', 'nn_modules')
                 for p in sorted((ROOT / folder).rglob('*.py'))}
    metadata = {'plan_sha256': expected_sha, 'plan_commit': git('rev-parse', 'HEAD').decode().strip(),
                'protected_source_sha256': protected}
    lock_path = HERE / 'run_lock.json'
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding='utf-8'))
        if lock['plan_sha256'] != expected_sha or lock['protected_source_sha256'] != protected:
            raise RuntimeError('STOP: plan or protected source changed after the recorded first run.')
    return metadata


if __name__ == '__main__':
    try:
        print(json.dumps(check(), indent=2))
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
