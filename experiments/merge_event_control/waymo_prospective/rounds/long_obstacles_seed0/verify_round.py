import ast
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path(r'D:\scenario-dreamer')
here = root / 'experiments/merge_event_control'
round_dir = here / 'waymo_prospective/rounds/long_obstacles_seed0'
for key in ('PROJECT_ROOT', 'SCRATCH_ROOT', 'DATASET_ROOT'):
    os.environ[key] = root.as_posix()
sys.path[:0] = [str(root), str(here)]
import controller

tree = ast.parse((round_dir / 'controller.py.before').read_text(encoding='utf-8'))
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'anticipate')
legacy_scope = {'np': np}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<legacy anticipate>', 'exec'), legacy_scope)

class Straight:
    def __init__(self, y):
        self.y = y
        self.s_end = 200
    def position(self, s):
        s = np.asarray(s)
        return np.stack((s, np.full_like(s, self.y)), axis=-1)

merge = SimpleNamespace(actor_path=Straight(0), ego_path=Straight(100))
ego = np.array([-20, 100, 10, 0, 0, 4.5, 2, 1.0])
s = np.full(32, -20.0)
speed = np.full(32, 10.0)
obstacles = np.array([[-1, 0, 0, 0, 0, 4.5, 2, 1.0]])
arguments = (merge, ego, -20.0, 0.0, s, np.zeros(32), speed, 10.0, 3.0, obstacles)
old = legacy_scope['anticipate'](*arguments)
default = controller.anticipate(*arguments)
long = controller.anticipate(*arguments, obstacle_horizon=3.2)
np.testing.assert_array_equal(old, default)
assert np.all(long > default), (long, default)
rng = np.random.default_rng(47)
for phase in (False, True):
    for _ in range(20):
        random_obstacles = obstacles.copy()
        random_obstacles[:, :4] += rng.normal(size=(1, 4))
        args = (*arguments[:-1], random_obstacles)
        np.testing.assert_array_equal(legacy_scope['anticipate'](*args, phase_aware=phase),
                                      controller.anticipate(*args, phase_aware=phase))
result = {'legacy_default_exact_cases': 41, 'late_collision_penalty_detected': True,
          'short_cost': float(default[0]), 'long_cost': float(long[0])}
(round_dir / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result))
