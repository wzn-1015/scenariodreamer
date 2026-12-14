"""Evaluate a bounded centerline projection on the independent generated pool."""

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.road_prior_full_eval import run as reference
from experiments.road_prior_l2o_v2.study import load_model
from utils.data_helpers import convert_batch_to_scenarios, unnormalize_scene


MIN_DISTANCE = 0.35
MAX_DISTANCE = 2.0
MAX_SHIFT = 0.25
MIN_ALIGNMENT = 2**-0.5
POOL = HERE / 'generated_calibration_pool'
METRICS = reference.mh


def projections(points, lanes):
    start = lanes[:, :-1].reshape(-1, 2)
    delta = np.diff(lanes, axis=1).reshape(-1, 2)
    length = np.linalg.norm(delta, axis=-1)
    relative = points[:, None] - start
    fraction = np.clip((relative * delta).sum(-1) / np.maximum(length**2, 1e-10), 0, 1)
    offset = fraction[..., None] * delta - relative
    return offset, np.linalg.norm(offset, axis=-1), delta / np.maximum(length[:, None], 1e-5)


def collision_pairs(vehicles):
    circles = [
        METRICS.compute_vehicle_circles(row[:2], np.arctan2(row[4], row[3]), row[5], row[6])[0]
        for row in vehicles
    ]
    return {
        (i, j) for i, a in enumerate(circles) for j, b in enumerate(circles[:i])
        if np.linalg.norm(a[:, None] - b, axis=-1).min() < (vehicles[i, 6] + vehicles[j, 6]) / np.sqrt(3.8)
    }


def correct(scene):
    vehicles = scene['vehicles']
    lanes = np.asarray(scene['lanes'])
    if not len(vehicles) or not len(lanes):
        return vehicles, 'missing_geometry', 0
    if not np.isfinite(vehicles).all() or (vehicles[:, 5:] <= 0).any():
        return vehicles, 'invalid_vehicle_box', 0
    offset, distances, direction = projections(vehicles[:, :2], lanes)
    heading = vehicles[:, 3:5]
    heading = heading / np.maximum(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-5)
    aligned = np.where(heading @ direction.T >= MIN_ALIGNMENT, distances, np.inf)
    indices = aligned.argmin(-1)
    rows = np.arange(len(vehicles))
    distance = aligned[rows, indices]
    nearest = distances.min(-1)
    active = (nearest > MIN_DISTANCE) & (distance <= MAX_DISTANCE) & (distance <= nearest + 0.10)
    if not active.any():
        return vehicles, 'no_candidate', 0
    corrected = vehicles.copy()
    delta = offset[rows[active], indices[active]] * (MAX_SHIFT / distance[active, None]).clip(max=0.5)
    corrected[active, :2] = np.clip(vehicles[active, :2] + delta, -32.0, 32.0)
    count = int(active.sum())
    if collision_pairs(corrected) - collision_pairs(vehicles):
        return vehicles, 'new_collision_pair', count
    return corrected, 'applied', count


def pool_scenes(batch_path, record, model, cfg):
    batch = record['batch'].cuda()
    with torch.no_grad():
        prediction = model.decoder(batch['agent'].z, batch['lane'].z, *reference.get_edge_indices(batch))
    for actual, key in zip((prediction[0], prediction[1], prediction[3]),
                           ('teacher_agent_states', 'teacher_agent_logits', 'teacher_lane_states')):
        torch.testing.assert_close(actual.cpu(), record[key], atol=2e-5, rtol=2e-5)
    ds = cfg.ae.dataset
    batch['agent'].x, batch['lane'].x = unnormalize_scene(
        prediction[0].clone(), prediction[3].clone(), **{
            key: ds[key] for key in ('fov', 'min_speed', 'max_speed', 'min_length', 'max_length',
                                    'min_width', 'max_width', 'min_lane_x', 'max_lane_x',
                                    'min_lane_y', 'max_lane_y')
        })
    batch['agent'].type = torch.nn.functional.one_hot(prediction[2], num_classes=ds.num_agent_types)
    batch['lane', 'to', 'lane'].type = prediction[7]
    raw = convert_batch_to_scenarios(batch.cpu(), batch.batch_size, int(batch_path.stem), cache_dir=None)
    return {key: METRICS.convert_data_to_unified_format(scene, 'waymo') for key, scene in raw.items()}


def distances(scene):
    if not len(scene['vehicles']) or not len(scene['lanes']):
        return np.empty(0)
    return projections(scene['vehicles'][:, :2], np.asarray(scene['lanes']))[1].min(-1)


def evaluate(group, real):
    vehicles = np.concatenate([item['vehicles'] for item in group])
    road = np.concatenate([distances(item) for item in group])
    return {
        **METRICS.compute_agent_metrics(group, real),
        'vehicle_centerline_distance_m': float(road.mean()),
        'vehicle_centerline_over_1_5m_percent': float((road > 1.5).mean() * 100),
        'vehicles': len(vehicles), 'vehicles_with_road_distance': len(road),
        'speed_std_mps': float(vehicles[:, 2].std()),
        'length_std_m': float(vehicles[:, 5].std()), 'width_std_m': float(vehicles[:, 6].std()),
    }


def write_result(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Use the first training batch for an end-to-end check')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    if (args.output / 'completion.json').exists():
        print(f'Already completed: {args.output}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    pool = json.loads((POOL / 'completion.json').read_text())
    pool_protocol = json.loads((POOL / 'protocol.json').read_text())
    checkpoint = ROOT / 'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt'
    checkpoint_sha = reference.sha(checkpoint)
    if checkpoint_sha != pool_protocol['checkpoint_sha256']['ae']:
        raise ValueError('Decoder checkpoint differs from the pool teacher')
    files = pool['files'][:1] if args.smoke else pool['files'][7::8]
    real_names = json.loads((ROOT / 'experiments/road_prior_geometry/static_seed0/reference_manifest.json').read_text())
    reference_names = real_names[:len(files) * pool_protocol['batch_size']]
    protocol = {
        'pool_completion_sha256': reference.sha(POOL / 'completion.json'), 'files': files,
        'script_sha256': reference.sha(Path(__file__)), 'ae_sha256': checkpoint_sha,
        'closed_loop': False, 'split': 'training' if args.smoke else 'validation',
        'projection': {'min_distance_m': MIN_DISTANCE, 'max_distance_m': MAX_DISTANCE,
                       'max_shift_m': MAX_SHIFT, 'max_fraction': 0.5, 'min_heading_cosine': MIN_ALIGNMENT,
                       'aligned_segment_slack_m': 0.10, 'guard': 'reject any new vehicle pair collision'},
        'real_reference_names': reference_names,
    }
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError(f'Resume protocol mismatch: {args.output}')
    else:
        write_result(protocol_path, protocol)
    model, cfg = load_model()
    original, projected, rows = [], [], []
    for name in files:
        path = POOL / name
        if reference.sha(path) != pool['sha256'][name]:
            raise ValueError(f'Corrupt cached pool batch: {name}')
        chunk = args.output / f'{path.stem}.pkl'
        if chunk.exists():
            before, after, details = reference.read(chunk)
        else:
            record = torch.load(path, map_location='cpu', weights_only=False)
            scenes = pool_scenes(path, record, model, cfg)
            if record['split'] != protocol['split'] or len(scenes) != record['source_count']:
                raise ValueError(f'Pool cohort mismatch for {name}')
            before, after, details = [], [], []
            for key, scene in scenes.items():
                changed, status, candidates = correct(scene)
                np.testing.assert_array_equal(changed[:, 2:], scene['vehicles'][:, 2:])
                shift = np.linalg.norm(changed[:, :2] - scene['vehicles'][:, :2], axis=-1)
                if (shift > MAX_SHIFT + 5e-6).any():
                    raise ValueError(f'Exceeded shift bound in scene {key}')
                after.append({**scene, 'vehicles': changed})
                before.append(scene)
                details.append({'scene': key, 'status': status, 'vehicles': len(changed),
                                'candidate_vehicles': candidates, 'moved': int((shift > 0).sum()),
                                'max_shift_m': float(shift.max(initial=0))})
            reference.dump(chunk, (before, after, details))
        original.extend(before)
        projected.extend(after)
        rows.extend(details)
        print(f'Pool projection {len(rows)}/{len(reference_names)}', flush=True)
    if len(rows) != len(reference_names) or len({row['scene'] for row in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate scene results')
    real = [METRICS.convert_data_to_unified_format(reference.read(
        ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt') for name in reference_names]
    map_metrics = {key: float(value) for key, value in METRICS.compute_lane_metrics(original, real).items()}
    arms = {'official': {**map_metrics, **evaluate(original, real)},
            'projection': {**map_metrics, **evaluate(projected, real)}}
    result = {'arms': arms, 'scenes': rows, 'closed_loop': False,
              'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
              'elapsed_seconds': time.perf_counter() - start}
    write_result(args.output / 'completion.json', result)
    print(json.dumps(arms, indent=2), flush=True)


if __name__ == '__main__':
    main()
