"""Compare the 1000-step checkpoints on held-back generated pool batches."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.road_prior_research import bounded_centerline as pool
from experiments.road_prior_research.response_drift import equal_step_decoders, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    result_path = args.output / f'seed{args.seed}.json'
    if result_path.exists():
        print(f'Already completed: {result_path}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    baseline_path = HERE / 'bounded_centerline_validation'
    protocol_path = baseline_path / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    previous = json.loads((baseline_path / 'completion.json').read_text())
    manifest = json.loads((pool.POOL / 'completion.json').read_text())
    if protocol['split'] != 'validation' or len(previous['scenes']) != manifest['validation_samples']:
        raise ValueError('Expected a complete validation baseline')
    model, cfg = matched.study.load_model()
    decoders, checks, _ = equal_step_decoders(model.decoder, args.seed)
    decoder_cfg = SimpleNamespace(cfg_dataset=cfg.ae.dataset)
    groups = {name: [] for name in decoders}
    changes = {name: [] for name in decoders}
    for filename in protocol['files']:
        path = pool.POOL / filename
        if pool.reference.sha(path) != manifest['sha256'][filename]:
            raise ValueError(f'Pool hash mismatch in {filename}')
        record = torch.load(path, map_location='cpu', weights_only=False)
        baseline, _, rows = pool.reference.read(baseline_path / f'{path.stem}.pkl')
        batch = record['batch'].cuda()
        for arm, decoder in decoders.items():
            with torch.no_grad():
                raw = pool.reference.decode(decoder_cfg, decoder, batch, batch['agent'].z,
                                            batch['lane'].z, int(path.stem))
            if list(raw) != [row['scene'] for row in rows]:
                raise ValueError(f'Unexpected source order in {filename}')
            for index, (key, scene) in enumerate(raw.items()):
                unified = pool.METRICS.convert_data_to_unified_format(scene, 'waymo')
                np.testing.assert_allclose(unified['lanes'], baseline[index]['lanes'], atol=2e-5, rtol=0)
                if set(unified['G'].edges) != set(baseline[index]['G'].edges):
                    raise ValueError(f'Unexpected map connectivity difference in {key}')
                groups[arm].append(unified)
                changes[arm].append({'scene': key, 'official': rows[index]['vehicles'],
                                     'vehicles': len(unified['vehicles'])})
        print(f'Fixed-step generated readout seed {args.seed}: {len(groups[next(iter(groups))])}', flush=True)
    real = [pool.METRICS.convert_data_to_unified_format(pool.reference.read(
        ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt')
        for name in protocol['real_reference_names']]
    if not all(len(group) == len(real) for group in groups.values()):
        raise ValueError('Incomplete generated readout')
    baseline = previous['arms']['official']
    map_keys = ('route_length_mean', 'route_length_std', 'endpoint_dist_mean', 'endpoint_dist_std',
                'frechet_connectivity', 'frechet_density', 'frechet_reach', 'frechet_convenience')
    maps = {key: baseline[key] for key in map_keys}
    results = {'official': baseline}
    for name, group in groups.items():
        results[name] = {**maps, **pool.evaluate(group, real)}
    pool.write_result(result_path, {
        'seed': args.seed, 'checkpoints': checks, 'arms': results, 'scene_vehicle_counts': changes,
        'cohort_protocol_sha256': pool.reference.sha(protocol_path), 'closed_loop': False,
        'script_sha256': pool.reference.sha(Path(__file__)),
        'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'elapsed_seconds': time.perf_counter() - start,
    })
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
