import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r'D:\scenario-dreamer')
HERE = ROOT / 'experiments/merge_event_control'
COHORT = HERE / 'waymo_prospective'
ROUND = COHORT / 'rounds/long_obstacles_seed0'
ROUND.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

controller = HERE / 'controller.py'
report = HERE / 'report.py'
old = controller.read_text(encoding='utf-8')
new = old
replacements = [
    ('               phase_aware=False):', '               phase_aware=False, obstacle_horizon=1.2):'),
    ('    near_times = min(6, len(times))', '    near_times = min(len(times), max(1, int(round(obstacle_horizon / 0.2))))'),
    ('"schedule", "schedule_ahead", "track", "track_ahead", "reactive", "reactive_ahead"}',
     '"schedule", "schedule_ahead", "track", "track_ahead", "reactive", "reactive_ahead",\n                 "envelope_long_obstacles", "envelope_long_obstacles_ahead"}'),
    ('                                  future, phase_aware=phase_aware)',
     '                                  future, phase_aware=phase_aware,\n                                  obstacle_horizon=3.2 if arm.startswith("envelope_long_obstacles") else 1.2)'),
]
for before, after in replacements:
    if after in new:
        continue
    assert new.count(before) == 1, before
    new = new.replace(before, after)
ast.parse(new)
report_old = report.read_text(encoding='utf-8')
report_new = report_old
if '"envelope_long_obstacles":' not in report_new:
    before = 'NAMES = {"original":'
    after = 'NAMES = {"envelope_long_obstacles": "多车联合前瞻（周边外推3.2秒）",\n         "envelope_long_obstacles_ahead": "多车联合前瞻（周边外推3.2秒，目标车先行）",\n         "original":'
    assert report_new.count(before) == 1
    report_new = report_new.replace(before, after)
if '"reaction", "long_obstacles"' not in report_new:
    before = '["replication", "selection", "baseline", "reaction"]'
    assert report_new.count(before) == 1
    report_new = report_new.replace(before, '["replication", "selection", "baseline", "reaction", "long_obstacles"]')
ast.parse(report_new)

plan_path = ROUND / 'plan.json'
if not plan_path.exists():
    scenes = json.loads((COHORT / 'cohort_testing.json').read_text(encoding='utf-8'))['scenes']
    controls = [COHORT / 'trajectories' / f'{Path(s["scene"]).stem}_0_{a}.npz'
                for s in scenes for a in ('original', 'envelope', 'envelope_ahead')]
    assert len(scenes) == 14 and all(p.is_file() for p in controls)
    for path, content in [(controller, old), (report, report_old)]:
        (ROUND / (path.name + '.before')).write_text(content, encoding='utf-8')
    plan = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'single_change': 'Other-vehicle constant-velocity extrapolation horizon: 1.2s -> 3.2s in envelope; all other scoring, candidates, seeds, ego planner and simulator unchanged.',
        'hypothesis': 'Longer background collision lookahead reduces target/background collisions without losing requested-order success.',
        'seeds': [0], 'scenes': [s['scene'] for s in scenes],
        'controls': ['original', 'envelope', 'envelope_ahead'],
        'new_arms': ['envelope_long_obstacles', 'envelope_long_obstacles_ahead'],
        'candidate_budget': 32,
        'primary_metrics': ['target_behind', 'target_ahead', 'target_background_collision'],
        'secondary_metrics': ['collision', 'ego_target_collision', 'target_corridor_loss', 'short_route_censoring'],
        'control_sha256': {p.name: sha(p) for p in controls},
        'cohort_sha256': sha(COHORT / 'cohort_testing.json'),
        'map_sha256': {s['scene']: sha(COHORT / 'maps' / s['scene']) for s in scenes},
        'source_before_sha256': {'controller.py': sha(controller), 'report.py': sha(report)},
    }
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')

controller.write_text(new, encoding='utf-8')
report.write_text(report_new, encoding='utf-8')
(ROUND / 'source_after_sha256.json').write_text(json.dumps({p.name: sha(p) for p in (controller, report)}, indent=2), encoding='utf-8')
print(json.dumps({'round': str(ROUND), 'planned_new_rollouts': 28, 'reused_controls': 42}))
