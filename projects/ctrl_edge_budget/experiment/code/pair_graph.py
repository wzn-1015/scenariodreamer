"""Compare joint two-vehicle selection with and without a source-source edge cost."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit


ARMS = ('joint_jsd', 'joint_graph', 'joint_shuffled')
WIDTH = 5
WEIGHT = .25


def costs(raw, rank, pair, forecast_distance):
    a = raw['actors'][list(pair), rank]
    heading = max(0., float(np.cos(a[0, 4] - a[1, 4])))
    position = float(np.linalg.norm(a[0, :2] - a[1, :2]))
    velocity = float(np.linalg.norm(a[0, 2:4] - a[1, 2:4]))
    relation = heading * np.exp(-position / 12. - velocity / 4.)
    return relation * forecast_distance, float(relation)


@torch.inference_mode()
def evaluate(raw, cached, manifest, model, vocab):
    rank, start, end = (manifest[key] - manifest['first_frame'] for key in
                        ('ranking_frame', 'evaluation_first_frame', 'ground_truth_last_frame'))
    packed = audit.prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['names']))
    cached_order = [row['track'] for row in cached['candidates']]
    if cached_order != [str(raw['names'][i]) for i in ids]:
        raise ValueError('Candidate IDs no longer match the first experiment')
    influence = np.array([row['early_jsd'] for row in cached['candidates']])
    candidates = ids[np.argsort(-influence, kind='stable')[:WIDTH]]
    pairs = list(combinations(candidates, 2))
    full = audit.predict(model, packed, ids, rank + 1)[-1]
    errors = np.array([audit.jsd(full, audit.predict(model, packed, pair, rank + 1)[-1]) for pair in pairs])
    scale = np.ptp(errors)
    edge = np.array([costs(raw, rank, pair, scale)[0] for pair in pairs])
    scores = (errors, errors + WEIGHT * edge, errors + WEIGHT * np.roll(edge, 1))
    results = {}
    for arm, objective in zip(ARMS, scores, strict=True):
        index = int(objective.argmin())
        pair = pairs[index]
        logits = audit.predict(model, packed, pair, end)[start:end]
        results[arm] = {'neighbors': [str(raw['names'][i]) for i in pair],
                        **audit.metrics(logits, packed, raw, vocab, start, end)}
    return {'arms': results, 'candidate_pairs': [
        {'tracks': [str(raw['names'][i]) for i in pair], 'early_jsd': float(error),
         'redundancy': costs(raw, rank, pair, scale)[1]} for pair, error in zip(pairs, errors, strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest_path = args.input / 'manifest.json'
    manifest = audit.load(manifest_path)
    baseline_path = args.baseline / 'protocol.json'
    baseline = audit.load(baseline_path)
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if audit.digest(checkpoint) != baseline['checkpoint_sha256'] or audit.digest(manifest_path) != baseline['manifest_sha256']:
        raise ValueError('Fixed checkpoint or cohort changed')
    protocol = {'source_sha256': audit.digest(Path(__file__)), 'prior_protocol_sha256': audit.digest(baseline_path),
                'budget': 2, 'pool_width': WIDTH, 'edge_scale': WEIGHT, 'closed_loop': False, 'confirmation': False}
    path = out / 'protocol.json'
    if path.exists() and audit.load(path) != protocol:
        raise ValueError('Changed protocol on resume')
    if not path.exists():
        audit.save(path, protocol)
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    lookup = {row['scene']: row for row in manifest['scenes']}
    rows = []
    for name in baseline['scene_names']:
        source = args.input / lookup[name]['file']
        destination = out / f'{name}.json'
        old = audit.load(args.baseline / destination.name)
        if destination.exists():
            result = audit.load(destination)
        else:
            if audit.digest(source) != lookup[name]['packed_sha256']:
                raise ValueError(f'Changed source: {source}')
            with np.load(source) as handle:
                result = evaluate(dict(handle), old, manifest, model, vocab)
            audit.save(destination, result)
        rows.append({'scene': name, 'arms': {**old['arms'], **result['arms']}})
        print(f'Joint context {len(rows)}/{len(baseline["scene_names"])} {name}', flush=True)
    keys = [key for key, value in rows[0]['arms']['all'].items() if isinstance(value, float)]
    arms = ('all', 'nearest', 'displacement', 'counterfactual', *ARMS)
    values = {arm: np.array([[row['arms'][arm][key] for key in keys] for row in rows]) for arm in arms}
    means = {arm: dict(zip(keys, matrix.mean(0).tolist(), strict=True)) for arm, matrix in values.items()}
    indices = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    pairs = [('joint_jsd', 'counterfactual'), ('joint_graph', 'joint_jsd'), ('joint_graph', 'joint_shuffled')]
    limits = {f'{a}-{b}': dict(zip(keys, np.quantile(
        (values[a] - values[b])[indices].mean(1), [.025, .975], axis=0).T.tolist(), strict=True)) for a, b in pairs}
    table = out / 'three_line_table.html'
    if not table.exists():
        table.write_text('<!doctype html><meta charset=utf-8><title>冻结 CtRL-Sim 两车联合选择</title>'
                         '<style>table{border-collapse:collapse;border-block:2px solid}'
                         'thead{border-bottom:1px solid}th,td{padding:9px;text-align:right}</style>'
                         '<h1>两车联合选择</h1><table><thead><tr><th>指标</th>' +
                         ''.join(f'<th>{arm}</th>' for arm in arms) + '</tr></thead><tbody>' +
                         ''.join('<tr><th>' + k + '</th>' + ''.join(f'<td>{means[a][k]:.5f}</td>' for a in arms)
                                 + '</tr>' for k in keys) + '</tbody></table>', encoding='utf-8')
    summary = {
        'means': means, 'paired_ci95': limits, 'scene_count': len(rows),
        'changed_by_graph': sum(set(row['arms']['joint_jsd']['neighbors']) != set(row['arms']['joint_graph']['neighbors'])
                                for row in rows),
        'elapsed_seconds': time.perf_counter() - start, 'peak_gpu_mib': torch.cuda.max_memory_allocated() / 2**20,
    }
    audit.save(out / 'completion.json', summary)
    print(json.dumps({a: means[a]['ade_m'] for a in arms}))


if __name__ == '__main__':
    main()
