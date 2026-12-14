"""Evaluate existing unified 50k caches with unchanged official metric functions.

No model loading, generation, simulation, or training. The disk-backed sequence
avoids holding all NetworkX objects in memory. No per-stage metric reuse.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import time
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class DiskSamples:
    def __init__(self, path, offsets):
        self.handle = path.open('rb')
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets)

    @lru_cache(maxsize=8)
    def __getitem__(self, index):
        self.handle.seek(self.offsets[index])
        return pickle.load(self.handle)


def main():
    import torch
    import pytorch_lightning as pl
    from utils.metrics_helpers import compute_lane_metrics, compute_agent_metrics

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('medium')
    pl.seed_everything(0, workers=True)
    cache = ROOT / 'runs/baseline_20261201/scene_metrics'
    index = json.loads((cache / 'unified_index.json').read_text())
    generated = DiskSamples(cache / 'generated.bin', index['generated'])
    ground_truth = DiskSamples(cache / 'ground_truth.bin', index['ground_truth'])
    references = pickle.loads((ROOT / 'metadata/waymo_eval_set.pkl').read_bytes())['files']
    samples_path = ROOT / 'checkpoints/scenario_dreamer_ldm_large_waymo/initial_scene_samples'
    names = os.listdir(samples_path)
    assert set(names) == {f'0_{i}.pkl' for i in range(50000)}
    assert len(generated) == len(ground_truth) == len(references) == 50000
    assert len(set(references)) == 50000
    assert all((ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / n).is_file() for n in references)
    print('Validated: 50,000 generated, 50,000 GT; recomputing all 15 metrics.', flush=True)
    started = time.time()
    lane = compute_lane_metrics(generated, ground_truth)
    print('Lane metrics:', lane, flush=True)
    agent = compute_agent_metrics(generated, ground_truth)
    print('Agent metrics:', agent, flush=True)
    result = {'n_generated': len(generated), 'n_ground_truth': len(ground_truth),
              'valid_generated': len(generated), 'eval_seed': 0,
              'metric_implementation': 'unmodified official compute_lane_metrics / compute_agent_metrics; existing disk-backed unified cache',
              'seconds': time.time() - started, 'lane_metrics': lane, 'agent_metrics': agent}
    (OUT / 'reevaluated_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    prior = json.loads((OUT / 'scene_metrics.json').read_text())
    differences = {k: float(result[group][k] - prior[group][k])
                   for group in ('lane_metrics', 'agent_metrics') for k in result[group]}
    (OUT / 'reevaluation_comparison.json').write_text(json.dumps(differences, indent=2), encoding='utf-8')
    print('Complete; differences from archived scene_metrics.json:', differences, flush=True)


if __name__ == '__main__':
    main()
