"""Freeze a deterministic, unstratified AV2 development replication cohort."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

import pack_av2 as av2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exclude', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenes', type=int, default=24)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    path = out / 'manifest.json'
    if path.exists():
        print(f'Already complete: {out}', flush=True)
        return
    exclusion = args.exclude.read_bytes()
    ids = {row['scene'] for row in json.loads(exclusion)['scenes']}
    names = sorted((x for x in av2.SOURCE.iterdir() if x.is_dir() and x.name not in ids),
                   key=lambda x: hashlib.sha256(f'ctrl-action-risk-v1/{x.name}'.encode()).digest())
    rows, rejected = [], Counter()
    for folder in names:
        raw = av2.scene_record(folder)
        if isinstance(raw, str):
            rejected[raw] += 1
            continue
        states, actors, lane_graph, track, map_file = raw
        filename = out / f'{folder.name}.npz'
        np.savez_compressed(filename, actors=states, names=np.asarray(actors),
                            lanes=np.stack([line for _, line, _, _ in lane_graph]))
        rows.append({'scene': folder.name, 'file': filename.name, 'relation_cohort': 'unstratified',
                     'packed_sha256': hashlib.sha256(filename.read_bytes()).hexdigest(),
                     'source_sha256': hashlib.sha256(track.read_bytes()).hexdigest(),
                     'map_sha256': hashlib.sha256(map_file.read_bytes()).hexdigest()})
        print(f'{len(rows)}/{args.scenes} {folder.name}', flush=True)
        if len(rows) == args.scenes:
            break
    if len(rows) != args.scenes:
        raise ValueError('Incomplete fresh sample')
    payload = {'first_frame': av2.FIRST, 'ranking_frame': av2.RANK, 'evaluation_first_frame': av2.EVAL,
               'ground_truth_last_frame': av2.LAST, 'exclusion_sha256': hashlib.sha256(exclusion).hexdigest(),
               'split': 'AV2 unstratified development replication', 'rejected': dict(rejected),
               'scenes': rows, 'closed_loop': False, 'confirmation': False}
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
