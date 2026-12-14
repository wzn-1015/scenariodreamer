"""Freeze a disjoint development cohort enriched for observable interaction edges."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

import pack_av2 as av2


KINDS = ('crossing', 'lane_change', 'following')


def label(states, lines, links):
    t = av2.RANK - av2.FIRST
    focal = states[1, t]
    other = states[2:, t]
    center = np.vstack((focal, other))[:, :2]
    distance = np.linalg.norm(center[:, None, None] - lines[None], axis=-1).min(-1)
    best = distance.argmin(-1)
    on_lane = distance[np.arange(len(center)), best] < 3.
    rel = other[:, :2] - focal[:2]
    vel = other[:, 2:4] - focal[2:4]
    gap = np.linalg.norm(rel, axis=1)
    close_time = (-np.sum(rel * vel, axis=1) / np.maximum(np.sum(vel**2, axis=1), .1)).clip(0, 4)
    cpa = np.linalg.norm(rel + vel * close_time[:, None], axis=1)
    cosine = np.cos(other[:, 4] - focal[4])
    axis = np.array([np.cos(focal[4]), np.sin(focal[4])])
    lateral = np.array([-axis[1], axis[0]])
    d_lat = rel @ lateral
    history_gap = (states[2:, t - 8, :2] - states[1, t - 8, :2]) @ lateral
    lane_edge = links[best[0], best[1:]]
    crossing = (close_time > .2) & (cpa < 8.) & (abs(cosine) < .8) & (gap < 38)
    merging = (cosine > .8) & (abs(d_lat) > 1.) & (abs(d_lat) < 6.) & (gap < 22.) & (
        abs(history_gap) - abs(d_lat) > .45) & (((lane_edge & 2) > 0) | ((abs(d_lat) < 3.) & on_lane[0]))
    following = (cosine > .8) & on_lane[0] & on_lane[1:] & ((best[0] == best[1:]) | ((lane_edge & 1) > 0)) & (
        rel @ axis > 0) & (gap < 24.)
    return {
        kind: [[int(i + 2), float(gap[i])] for i in np.flatnonzero(mask)]
        for kind, mask in zip(KINDS, (crossing, merging, following), strict=True)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--previous', required=True, type=Path)
    parser.add_argument('--per-type', type=int, default=8)
    parser.add_argument('--scan-limit', type=int, default=700)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    previous_bytes = args.previous.read_bytes()
    previous = {row['scene'] for row in json.loads(previous_bytes)['scenes']}
    if (out / 'manifest.json').exists():
        print(f'Already packed: {out}', flush=True)
        return
    folders = sorted((p for p in av2.SOURCE.iterdir() if p.is_dir() and p.name not in previous),
                     key=lambda p: hashlib.sha256(f'ctrl-typed-v1/{p.name}'.encode()).digest())
    rows, rejected, counts = [], Counter(), Counter()
    for position, folder in enumerate(folders[:args.scan_limit], 1):
        if position % 40 == 0:
            print(f'Scanned {position}: {dict(counts)}', flush=True)
        result = av2.scene_record(folder)
        if isinstance(result, str):
            rejected[result] += 1
            continue
        states, names, grouped, parquet, map_file = result
        if np.linalg.norm(states[0, av2.RANK - av2.FIRST, :2] - states[1, av2.RANK - av2.FIRST, :2]) > 29:
            rejected['focal_far_at_rank'] += 1
            continue
        ids, lines, successors, adjacency = zip(*grouped, strict=True)
        lines = np.stack(lines)
        lookup = {key: index for index, key in enumerate(ids)}
        links = np.zeros((len(ids), len(ids)), dtype=np.int8)
        for i, (s, a) in enumerate(zip(successors, adjacency, strict=True)):
            for flag, neighbors in ((1, s), (2, a)):
                for lane in neighbors:
                    if lane in lookup:
                        links[i, lookup[lane]] |= flag
        labels = label(states, lines, links)
        kind = next((k for k in KINDS if labels[k] and counts[k] < args.per_type), None)
        if kind is None:
            rejected['no_requested_relationship'] += 1
            continue
        file = out / f'{folder.name}.npz'
        np.savez_compressed(file, actors=states, names=np.asarray(names), lanes=lines, links=links)
        counts[kind] += 1
        rows.append({'scene': folder.name, 'file': file.name, 'relation_cohort': kind, 'history_edges': labels,
                     'packed_sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                     'source_sha256': hashlib.sha256(parquet.read_bytes()).hexdigest(),
                     'map_sha256': hashlib.sha256(map_file.read_bytes()).hexdigest()})
        if len(rows) == len(KINDS) * args.per_type:
            break
    manifest = {'first_frame': av2.FIRST, 'ranking_frame': av2.RANK, 'evaluation_first_frame': av2.EVAL,
                'ground_truth_last_frame': av2.LAST, 'requested_per_type': args.per_type, 'found': dict(counts),
                'scanned': position, 'rejected': dict(rejected), 'prior_manifest_sha256': hashlib.sha256(previous_bytes).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'crossing_proxy': {'cpa_max_m': 8., 'seconds': [0.2, 4.], 'heading_cos_max': .8, 'gap_m': 38.},
                'split': 'AV2 development; stratified historical proxies', 'scenes': rows,
                'closed_loop': False, 'confirmation': False}
    if any(counts[kind] < min(3, args.per_type) for kind in KINDS):
        raise ValueError(f'Insufficient stratum support after scanning {position}: {dict(counts)}')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'found': dict(counts), 'scanned': position}), flush=True)


if __name__ == '__main__':
    main()
