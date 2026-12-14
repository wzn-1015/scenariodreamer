"""Fixed-policy history action edge selection on a disjoint development set."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit
from path_audit import js_rows, placebo


ARMS = ('full', 'nearest', 'influence', 'distance_shuffle', 'recent_only', 'no_social_action')
LAYERS = (2, 3)
RECENT = 5


def mask_factory(model, packed, length):
    slots = len(packed[2])
    size = length * slots * 3
    original = model.decoder.causal_mask[:size, :size]
    token = torch.arange(size, device=original.device)
    slot, frame = token // 3 % slots, token // (3 * slots)
    lag = frame[:, None] - frame[None, :]
    allowed = (slot[:, None] == 1) & (token[None, :] % 3 == 2) & (lag > 0)

    def make(dropped, age=0):
        source = torch.as_tensor(dropped, dtype=slot.dtype, device=slot.device)
        removed = allowed & torch.isin(slot, source)[None, :] & (lag > age)
        return original.masked_fill(removed, float('-inf'))

    return original, make


def forward(model, packed, ids, length, mask):
    if mask is None:
        return audit.predict(model, packed, ids, length)
    def hook(module, args, kwargs):
        return args, {**kwargs, 'tgt_mask': mask, 'tgt_is_causal': False}
    layers = model.decoder.transformer_decoder.layers
    handles = [layers[index].register_forward_pre_hook(hook, with_kwargs=True) for index in LAYERS]
    try:
        return audit.predict(model, packed, ids, length)
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def evaluate(raw, manifest, model, vocab, verify):
    first = manifest['first_frame']
    rank, start, end = (manifest[k] - first for k in
                        ('ranking_frame', 'evaluation_first_frame', 'ground_truth_last_frame'))
    packed = audit.prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['names']))
    old, early_mask = mask_factory(model, packed, rank + 1)
    _, late_mask = mask_factory(model, packed, end)
    full = forward(model, packed, ids, end, None)
    early = forward(model, packed, ids, rank + 1, None)[-1]
    torch.testing.assert_close(full[rank], early, atol=3e-4, rtol=2e-4)
    if verify:
        masked = early_mask([ids[0]])
        changed = torch.isfinite(old) & ~torch.isfinite(masked)
        assert changed.any() and torch.isfinite(masked).any(dim=1).all()
        query, key = changed.nonzero(as_tuple=True)
        slots = len(packed[2])
        assert (query // 3 % slots == 1).all() and (key // 3 % slots == int(ids[0])).all()
        assert (key % 3 == 2).all() and (key // (3*slots) < query // (3*slots)).all()
        torch.testing.assert_close(forward(model, packed, ids, rank + 1, early_mask([]))[-1],
                                   early, atol=1e-6, rtol=1e-6)
    scores = [audit.jsd(early, forward(model, packed, ids, rank + 1, early_mask([i]))[-1]) for i in ids]
    history = raw['actors'][:, rank, :2]
    distances = np.linalg.norm(history[ids] - history[1], axis=1)
    highest = ids[np.argsort(-np.asarray(scores), kind='stable')[:audit.K]]
    nearest = ids[np.argsort(distances, kind='stable')[:audit.K]]
    shuffled = np.asarray(placebo(ids, highest, distances))
    if set(highest) & set(shuffled):
        raise AssertionError('Shuffled controls must use a distinct equal-budget pair')
    retained = {'nearest': nearest, 'influence': highest, 'distance_shuffle': shuffled}
    predictions = {'full': full}
    for method, selected in retained.items():
        if len(selected) != audit.K:
            raise ValueError('Incorrect sparse budget')
        predictions[method] = forward(model, packed, ids, end, late_mask(np.setdiff1d(ids, selected)))
    predictions['recent_only'] = forward(model, packed, ids, end, late_mask(ids, RECENT))
    predictions['no_social_action'] = forward(model, packed, ids, end, late_mask(ids))
    reference = full[start:end]
    result = {}
    for name, prediction in predictions.items():
        window = prediction[start:end]
        result[name] = {**audit.metrics(window, packed, raw, vocab, start, end),
                        'late_jsd': float(np.mean(js_rows(reference, window)))}
    return ({'arms': result, 'rank_scores': dict(zip(raw['names'][ids].tolist(), scores, strict=True)),
             'retained': {name: raw['names'][selected].tolist() for name, selected in retained.items()},
             'visible': int(packed[0][1, start:end, -1].sum())},
            {**{name: pred.numpy() for name, pred in predictions.items()},
             'labels': packed[1][1, :end], 'visible': packed[0][1, :end, -1],
             'rank': rank, 'start': start, 'end': end})


def summarize(rows):
    keys = [key for key, value in rows[0]['arms']['full'].items() if isinstance(value, float)]
    values = {name: np.array([[row['arms'][name][key] for key in keys] for row in rows]) for name in ARMS}
    means = {a: dict(zip(keys, arr.mean(0).tolist(), strict=True)) for a, arr in values.items()}
    indices = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    ci = {}
    for a, b in [('influence', arm) for arm in ('full', 'nearest', 'distance_shuffle')] + [
            ('recent_only', 'full'), ('no_social_action', 'full')]:
        interval = np.quantile((values[a] - values[b])[indices].mean(1), [.025, .975], axis=0)
        ci[f'{a}-{b}'] = dict(zip(keys, interval.T.tolist(), strict=True))
    return {'scenes': len(rows), 'visible_all_steps': sum(row['visible'] == 10 for row in rows),
            'means': means, 'paired_ci95': ci,
            'scenes_where_nearest_differs': sum(set(row['retained']['influence']) != set(row['retained']['nearest'])
                                                for row in rows)}


def table(path, metrics, title):
    columns = tuple(metrics)
    keys = next(iter(metrics.values())).keys()
    text = ''.join('<tr><th>' + key + '</th>' + ''.join(f'<td>{metrics[a][key]:.6g}</td>' for a in columns)
                   + '</tr>' for key in keys)
    path.write_text('<!doctype html><meta charset=utf-8><title>' + title + '</title>'
                    '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
                    'th,td{padding:8px;text-align:right}</style><h1>' + title + '</h1>'
                    '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in columns)
                    + '</tr></thead><tbody>' + text + '</tbody></table>', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--quota', type=int, default=0)
    p.add_argument('--skip', type=int, default=0)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest_path = args.input / 'manifest.json'
    manifest = audit.load(manifest_path)
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if audit.digest(checkpoint) != audit.MODEL_HASH:
        raise ValueError('Wrong published checkpoint')
    groups = defaultdict(list)
    for row in manifest['scenes']:
        groups[row['relation_cohort']].append(row)
    selection = [row for values in groups.values() for row in values[args.skip:][:args.quota or None]]
    protocol = {'manifest_sha256': audit.digest(manifest_path), 'checkpoint_sha256': audit.MODEL_HASH,
                'code_sha256': audit.digest(Path(__file__)), 'scene_names': [row['scene'] for row in selection],
                'layers': list(LAYERS), 'budget': audit.K, 'recent': RECENT, 'closed_loop': False, 'confirmation': False}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists():
        if audit.load(protocol_path) != protocol:
            raise ValueError('Resume protocol mismatch')
    else:
        audit.save(protocol_path, protocol)
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    rows = []
    for row in selection:
        prefix = out / row['scene']
        result, logits = prefix.with_suffix('.json'), prefix.with_suffix('.npz')
        if result.exists():
            if not logits.exists():
                raise ValueError(f'Incomplete output for {row["scene"]}')
            scored = audit.load(result)
        else:
            path = args.input / row['file']
            if audit.digest(path) != row['packed_sha256']:
                raise ValueError(f'Wrong packed file: {path}')
            with np.load(path) as raw:
                scored, cache = evaluate(dict(raw), manifest, model, vocab, verify=not rows)
            pending = logits.with_suffix('.tmp.npz')
            np.savez_compressed(pending, **cache)
            pending.replace(logits)
            scored.update(scene=row['scene'], relation=row['relation_cohort'])
            audit.save(result, scored)
        rows.append(scored)
        print(f'{len(rows)}/{len(selection)} {scored["relation"]} {scored["scene"]}', flush=True)
    summary = summarize(rows)
    summary['strata'] = {name: summarize([row for row in rows if row['relation'] == name]) for name in groups}
    summary.update(elapsed_seconds=time.perf_counter() - started,
                   peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20)
    table(out / 'three_line_table.html', summary['means'], '只干预历史动作消息的 CtRL-Sim')
    audit.save(out / 'completion.json', summary)
    print(json.dumps({name: summary['means'][name]['token_nll'] for name in ARMS}), flush=True)


if __name__ == '__main__':
    main()
