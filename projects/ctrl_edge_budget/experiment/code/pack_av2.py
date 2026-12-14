"""Prepare recorded development windows without importing the simulator."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / 'datasets/argoverse2/forecast_validation'
FIRST, RANK, EVAL, LAST = 34, 45, 50, 60
FIELDS = ['position_x', 'position_y', 'velocity_x', 'velocity_y', 'heading']


def resample(points):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] <= .1:
        return None
    grid = np.linspace(0, distance[-1], 50)
    return np.stack([np.interp(grid, distance, points[:, i]) for i in range(2)], axis=1)


def scene_record(folder):
    source = folder / f'scenario_{folder.name}.parquet'
    map_file = folder / f'log_map_archive_{folder.name}.json'
    if not source.exists() or not map_file.exists():
        return 'missing_record'
    samples = pd.read_parquet(source)
    focal = str(samples.focal_track_id.iloc[0])
    if focal == 'AV':
        return 'focal_is_av'
    tracks = {}
    timesteps = np.arange(FIRST, LAST + 1)
    for name, group in samples.loc[samples.object_type.eq('vehicle')].groupby('track_id'):
        raw = group.set_index('timestep').reindex(timesteps)[FIELDS].to_numpy(dtype=float)
        exists = np.isfinite(raw).all(axis=1)
        required = exists[:RANK - FIRST + 1].all()
        if not required or (name in ('AV', focal) and not exists.all()):
            continue
        state = np.column_stack((np.nan_to_num(raw), np.tile([4.5, 1.8], (len(raw), 1)), exists))
        state[~exists] = 0.
        tracks[str(name)] = state.astype(np.float32)
    if 'AV' not in tracks or focal not in tracks:
        return 'missing_vehicle_focal_or_av'
    idx = RANK - FIRST
    av = tracks['AV'][idx]
    angle = np.pi / 2 - av[4]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    candidates = [name for name in tracks if name not in ('AV', focal) and
                  np.abs((tracks[name][idx, :2] - av[:2]) @ rotation.T).max() < 40.]
    if len(candidates) < 4 or np.abs((tracks[focal][idx, :2] - av[:2]) @ rotation.T).max() >= 35.:
        return 'insufficient_context'
    candidates.sort(key=lambda name: np.linalg.norm(tracks[name][idx, :2] - av[:2]))
    candidates = candidates[:22]
    names = ['AV', focal, *sorted(candidates)]
    states = np.stack([tracks[name] for name in names])
    lane_records = json.loads(map_file.read_text(encoding='utf-8'))['lane_segments']
    grouped = []
    for lane in lane_records.values():
        if lane['lane_type'] != 'VEHICLE' or len(lane['centerline']) < 2:
            continue
        points = np.array([(p['x'], p['y']) for p in lane['centerline']])
        line = resample(points)
        if line is not None:
            grouped.append((int(lane['id']), line, list(map(int, lane['successors'])),
                            [int(lane[key]) for key in ('left_neighbor_id', 'right_neighbor_id') if lane[key] is not None]))
    if not grouped:
        return 'missing_map'
    return states, names, grouped, source, map_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scenes', type=int, default=24)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        print(f'Already prepared: {out}', flush=True)
        return
    folders = sorted((path for path in SOURCE.iterdir() if path.is_dir()),
                     key=lambda path: hashlib.sha256(f'ctrl-edges-v1/{path.name}'.encode()).digest())
    rows, rejected = [], Counter()
    for folder in folders:
        result = scene_record(folder)
        if isinstance(result, str):
            rejected[result] += 1
            continue
        states, names, grouped, parquet, map_file = result
        ids, lines, successors, adjacency = zip(*grouped, strict=True)
        lookup = {key: index for index, key in enumerate(ids)}
        links = np.zeros((len(ids), len(ids)), dtype=np.int8)
        for i, (suc, adj) in enumerate(zip(successors, adjacency, strict=True)):
            for key in suc:
                if key in lookup:
                    links[i, lookup[key]] |= 1
            for key in adj:
                if key in lookup:
                    links[i, lookup[key]] |= 2
        file = out / f'{folder.name}.npz'
        np.savez_compressed(file, actors=states, names=np.asarray(names), lanes=np.stack(lines), links=links)
        rows.append({'scene': folder.name, 'file': file.name, 'neighbor_count': len(names) - 2,
                     'track_sha256': hashlib.sha256(parquet.read_bytes()).hexdigest(),
                     'map_sha256': hashlib.sha256(map_file.read_bytes()).hexdigest(),
                     'packed_sha256': hashlib.sha256(file.read_bytes()).hexdigest()})
        print(f'Packed {len(rows)}/{args.scenes}: {folder.name}', flush=True)
        if len(rows) == args.scenes:
            break
    if len(rows) != args.scenes:
        raise ValueError('Insufficient eligible scenes')
    (out / 'manifest.json').write_text(json.dumps({
        'split': 'AV2 forecast_validation development cache', 'ranking_frame': RANK, 'first_frame': FIRST,
        'evaluation_first_frame': EVAL, 'ground_truth_last_frame': LAST, 'dimensions': [4.5, 1.8],
        'rejected': dict(rejected), 'scenes': rows, 'closed_loop': False, 'confirmation': False,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
