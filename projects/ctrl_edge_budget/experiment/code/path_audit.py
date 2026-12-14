"""Cross-check node removal and direct histories in a frozen traffic policy."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import time

import numpy as np
from scipy.stats import spearmanr
import torch

import audit


KEPT = ('all', 'nearest_keep', 'node_keep', 'edge_keep', 'consensus_keep')
CUT = ('node_cut', 'edge_cut', 'matched_edge_cut', 'reverse_edge_cut', 'relation_edge_cut')


def cut_mask(original, slots, sources, reverse=False):
    token = torch.arange(original.shape[0], device=original.device)
    agent = token.div(3, rounding_mode='floor') % slots
    frame = token.div(3 * slots, rounding_mode='floor')
    source = torch.isin(agent, torch.as_tensor(sources, device=agent.device))
    query, key = ((source, agent == 1) if reverse else (agent == 1, source))
    selected = query[:, None] & key[None, :] & (frame[None, :] < frame[:, None])
    return original.masked_fill(selected, float('-inf'))


def cut_predict(model, packed, ids, t, sources, reverse=False):
    saved = model.decoder.causal_mask
    model.decoder.causal_mask = cut_mask(saved, len(packed[2]), sources, reverse)
    try:
        return audit.predict(model, packed, ids, t)
    finally:
        model.decoder.causal_mask = saved


def js_rows(original, changed):
    return [audit.jsd(a, b) for a, b in zip(original, changed, strict=True)]


def top(ids, scores):
    return ids[np.argsort(-scores, kind='stable')[:audit.K]]


def ranks(scores):
    return np.argsort(np.argsort(-scores, kind='stable'), kind='stable')


def placebo(ids, selected, distances):
    available = set(ids) - set(selected)
    result = []
    for source in selected:
        nearest = min(available, key=lambda other: (abs(distances[other - 2] - distances[source - 2]), other))
        available.remove(nearest)
        result.append(nearest)
    return result


@torch.inference_mode()
def evaluate(model, raw, row, manifest, vocab, check):
    rank, start, end = (manifest[k] - manifest['first_frame'] for k in
                        ('ranking_frame', 'evaluation_first_frame', 'ground_truth_last_frame'))
    inputs = audit.prepare(raw, model, vocab, rank)
    ids = np.arange(2, len(raw['names']))
    full = audit.predict(model, inputs, ids, end)
    early = audit.predict(model, inputs, ids, rank + 1)[-1]
    torch.testing.assert_close(early, full[rank], atol=3e-4, rtol=2e-4)
    if check:
        saved = model.decoder.causal_mask
        masked = cut_mask(saved, len(inputs[2]), ids[:1])
        changes = torch.isfinite(saved) & ~torch.isfinite(masked)
        assert changes.any() and not torch.any(torch.all(~torch.isfinite(masked), dim=1))
        query, key = changes.nonzero(as_tuple=True)
        assert torch.all(query // 3 % len(inputs[2]) == 1)
        assert torch.all(key // 3 % len(inputs[2]) == int(ids[0]))
        assert torch.all(key // (3 * len(inputs[2])) < query // (3 * len(inputs[2])))
        identity = cut_predict(model, inputs, ids, rank + 1, [])
        torch.testing.assert_close(identity[-1], early, rtol=1e-6, atol=1e-6)
    reference = full[start:end]
    node_scores, edge_scores, transfer, direct_logits = [], [], [], []
    for i in ids:
        without = ids[ids != i]
        node_logits = audit.predict(model, inputs, without, rank + 1)[-1]
        direct = cut_predict(model, inputs, ids, end, [int(i)])
        direct_logits.append(direct.numpy())
        node_scores.append(audit.jsd(early, node_logits))
        edge_scores.append(audit.jsd(early, direct[rank]))
        transfer.append(float(np.mean(js_rows(reference, direct[start:end]))))
    node_scores, edge_scores, transfer = map(np.asarray, (node_scores, edge_scores, transfer))
    distances = np.linalg.norm(raw['actors'][ids, rank, :2] - raw['actors'][1, rank, :2], axis=1)
    node, edge = top(ids, node_scores), top(ids, edge_scores)
    consensus = top(ids, -(ranks(node_scores) + ranks(edge_scores)))
    sham = placebo(ids, edge, distances)
    marked = [int(pair[0]) for pair in sorted(row['history_edges'][row['relation_cohort']], key=lambda pair: pair[1])[:audit.K]]
    relation = marked + [int(i) for i in top(ids, -distances) if i not in marked][:audit.K-len(marked)]
    kept = dict(all=ids, nearest_keep=top(ids, -distances), node_keep=node,
                edge_keep=edge, consensus_keep=consensus)
    alternatives = {key: (full if key == 'all' else audit.predict(model, inputs, selected, end))
                    for key, selected in kept.items()}
    alternatives.update(node_cut=audit.predict(model, inputs, ids[~np.isin(ids, edge)], end),
                        edge_cut=cut_predict(model, inputs, ids, end, edge),
                        matched_edge_cut=cut_predict(model, inputs, ids, end, sham),
                        reverse_edge_cut=cut_predict(model, inputs, ids, end, edge, reverse=True),
                        relation_edge_cut=cut_predict(model, inputs, ids, end, relation))
    results = {}
    for name, logits in alternatives.items():
        observed = logits[start:end]
        results[name] = {**audit.metrics(observed, inputs, raw, vocab, start, end),
                         'late_jsd': float(np.mean(js_rows(reference, observed)))}
    def corr(a, b):
        score = spearmanr(a, b).statistic
        return float(score) if np.isfinite(score) else None
    details = {
        'scene': row['scene'], 'relation': row['relation_cohort'], 'arms': results,
        'rank_correlation_node_edge': corr(node_scores, edge_scores),
        'rank_correlation_node_late_edge': corr(node_scores, transfer),
        'rank_correlation_edge_late_edge': corr(edge_scores, transfer),
        'top_overlap_node_edge': len(set(node) & set(edge)) / audit.K,
        'edge_tracks': [str(raw['names'][i]) for i in edge],
        'control_tracks': [str(raw['names'][i]) for i in sham],
        'graph_tracks': [str(raw['names'][i]) for i in relation],
        'visible': int(inputs[0][1, start:end, -1].sum()),
        'candidates': [{'track': str(raw['names'][i]), 'node_jsd_early': float(n),
                        'edge_jsd_early': float(e), 'edge_jsd_late': float(s)}
                       for i, n, e, s in zip(ids, node_scores, edge_scores, transfer, strict=True)],
    }
    tensors = {'full': full.numpy(), 'cuts': np.stack(direct_logits), 'labels': inputs[1][1, :end],
               'visible': inputs[0][1, :end, -1], 'rank': rank, 'start': start, 'end': end}
    return details, tensors


def summarize(rows):
    keys = [key for key, value in rows[0]['arms']['all'].items() if isinstance(value, float)]
    values = {arm: np.array([[row['arms'][arm][key] for key in keys] for row in rows]) for arm in (*KEPT, *CUT)}
    means = {arm: dict(zip(keys, value.mean(0).tolist(), strict=True)) for arm, value in values.items()}
    draws = np.random.default_rng(20261211).integers(len(rows), size=(2000, len(rows)))
    contrasts = {}
    for first, second in (('edge_keep', 'node_keep'), ('consensus_keep', 'node_keep'),
                          ('edge_cut', 'matched_edge_cut'), ('edge_cut', 'reverse_edge_cut'),
                          ('edge_cut', 'node_cut'), ('relation_edge_cut', 'matched_edge_cut')):
        diff = (values[first] - values[second])[draws].mean(1)
        contrasts[f'{first}-{second}'] = dict(zip(keys, np.quantile(diff, [.025, .975], axis=0).T.tolist(), strict=True))
    ranks = {}
    for key in ('rank_correlation_node_edge', 'rank_correlation_node_late_edge', 'rank_correlation_edge_late_edge',
                'top_overlap_node_edge'):
        finite = [row[key] for row in rows if row[key] is not None]
        ranks[key] = float(np.mean(finite)) if finite else None
    return {'scenes': len(rows), 'means': means, 'ci95': contrasts, 'ranks': ranks,
            'all_visible': sum(row['visible'] == 10 for row in rows)}


def table(path, summary):
    labels = ('ade_m', 'fde_m', 'token_nll', 'centerline_over_2_5_pct',
              'over_6m_s2_pct', 'accel_w1_m_s2', 'late_jsd')
    groups = []
    for title, arms in (('等额保留两车', KEPT), ('全车条件下切断信息路径', CUT)):
        groups.append(f'<h2>{title}</h2><table><thead><tr><th>指标</th>' +
                      ''.join(f'<th>{arm}</th>' for arm in arms) + '</tr></thead><tbody>' +
                      ''.join(f'<tr><th>{key}</th>' + ''.join(
                          f'<td>{summary["means"][arm][key]:.6g}</td>' for arm in arms) + '</tr>' for key in labels)
                      + '</tbody></table>')
    path.write_text('<!doctype html><meta charset=utf-8><title>历史边切断离线诊断</title>'
                    '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
                    'td,th{padding:8px;text-align:right}</style><h1>历史边切断离线诊断</h1>'
                    + ''.join(groups), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--quota', type=int, default=0, help='Limit scenes per stratum for smoke')
    parser.add_argument('--skip', type=int, default=0, help='Skip first scenes per stratum')
    args = parser.parse_args()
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
    selection = []
    by_type = defaultdict(list)
    for row in manifest['scenes']:
        by_type[row['relation_cohort']].append(row)
    for group in by_type.values():
        selection.extend(group[args.skip:][:args.quota or None])
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if audit.digest(checkpoint) != audit.MODEL_HASH:
        raise ValueError('Published checkpoint changed')
    protocol = {'manifest_sha256': audit.digest(manifest_path), 'checkpoint_sha256': audit.MODEL_HASH,
                'scene_names': [row['scene'] for row in selection], 'code_sha256': audit.digest(Path(__file__)),
                'budget': audit.K, 'closed_loop': False, 'confirmation': False}
    p = out / 'protocol.json'
    if p.exists() and audit.load(p) != protocol:
        raise ValueError('Existing protocol mismatch')
    if not p.exists():
        audit.save(p, protocol)
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    rows = []
    for row in selection:
        target = out / f'{row["scene"]}.json'
        logits = target.with_suffix('.npz')
        if target.exists():
            if not logits.exists():
                raise ValueError(f'Missing cached logits for {row["scene"]}')
            data = audit.load(target)
        else:
            packed = args.input / row['file']
            if audit.digest(packed) != row['packed_sha256']:
                raise ValueError(f'Bad scene hash: {packed}')
            with np.load(packed) as raw:
                data, tensors = evaluate(model, dict(raw), row, manifest, vocab, check=not rows)
            temporary = logits.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **tensors)
            temporary.replace(logits)
            audit.save(target, data)
        rows.append(data)
        print(f'{len(rows)}/{len(selection)} {row["relation_cohort"]} {row["scene"]}', flush=True)
    summary = summarize(rows)
    summary['by_relation'] = {kind: summarize([row for row in rows if row['relation'] == kind])
                              for kind in by_type}
    summary['elapsed_seconds'] = time.perf_counter() - started
    summary['peak_gpu_mib'] = torch.cuda.max_memory_allocated() / 2**20
    table(out / 'three_line_table.html', summary)
    audit.save(out / 'completion.json', summary)
    print(json.dumps(summary['ranks'], indent=2), flush=True)


if __name__ == '__main__':
    main()
