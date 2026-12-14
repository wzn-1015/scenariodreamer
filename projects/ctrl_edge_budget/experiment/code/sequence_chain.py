"""Exact k-disks sequence posteriors and label-aligned causal likelihoods."""

import argparse
from itertools import product
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import action_edges as edges
import action_posteriors as post
import audit


STRENGTHS = (.015, .03, .06, .12, .24, .48)
MOTION = ('speed_w1_m_s', 'accel_w1_m_s2', 'yaw_w1_rad_s')
ARMS = ('native', 'step_geometry', 'decode_only', 'chain', 'causal')


def energy(vocab):
    velocity = vocab[:, :2] / audit.DT
    speed = velocity.norm(dim=-1)
    angle = vocab[:, 2]
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    world = torch.stack((c*velocity[:, 0]-s*velocity[:, 1], s*velocity[:, 0]+c*velocity[:, 1]), dim=-1)
    dv = world - velocity[:, None]
    da = (angle[None, :] - angle[:, None] + torch.pi) % (2*torch.pi) - torch.pi
    cost = .5 * ((speed[:, None] - speed[None, :]) / .35).square().log1p()
    cost += (dv.norm(dim=-1) / .45).square().log1p()
    cost += .6 * (da / .025).square().log1p()
    return cost.clamp_max(8.)


def log_marginals(unary, trans, first):
    alpha = [unary[0] + first]
    for emit in unary[1:]:
        alpha.append(emit + torch.logsumexp(alpha[-1][:, None] + trans, dim=0))
    log_z = torch.logsumexp(alpha[-1], dim=0)
    beta = [torch.zeros_like(first)]
    for emit in reversed(unary[1:]):
        beta.append(torch.logsumexp(trans + (emit + beta[-1])[None, :], dim=1))
    return torch.stack(alpha) + torch.stack(beta[::-1]) - log_z, log_z


def viterbi(unary, trans, first):
    scores = unary[0] + first
    history = []
    for emit in unary[1:]:
        term = scores[:, None] + trans
        scores, parents = term.max(dim=0)
        scores = scores + emit
        history.append(parents)
    path = [scores.argmax()]
    for parents in reversed(history):
        path.append(parents[path[-1]])
    return torch.stack(path[::-1])


def exact_sanity(device):
    unary = torch.tensor([[.2, .4, .4], [.7, .2, .1], [.2, .3, .5]], device=device).log()
    trans = torch.tensor([[0., -.1, -.3], [-.2, 0., -.4], [-.3, -.2, 0.]], device=device)
    first = trans[0]
    options = torch.tensor(list(product(range(3), repeat=3)), device=device)
    scores = unary[torch.arange(3, device=device), options].sum(1) + first[options[:, 0]]
    scores += trans[options[:, :-1], options[:, 1:]].sum(1)
    logm, logz = log_marginals(unary, trans, first)
    torch.testing.assert_close(logz, torch.logsumexp(scores, 0))
    norm = scores.softmax(0)
    truth = torch.stack([torch.stack([norm[options[:, t] == i].sum() for i in range(3)]) for t in range(3)])
    torch.testing.assert_close(logm.exp(), truth)
    torch.testing.assert_close(viterbi(unary, trans, first), options[scores.argmax()])
    logm, logz = log_marginals(unary, torch.zeros_like(trans), torch.zeros_like(first))
    torch.testing.assert_close(logm, unary)
    torch.testing.assert_close(logz, torch.zeros_like(logz))


def window(record, kernel, alpha):
    scene, raw, cache = record
    start, end = int(cache['start']), int(cache['end'])
    full = torch.as_tensor(cache['full'][start:end], device='cuda').log_softmax(-1)
    p = full.exp()
    geometry = p.lerp(p @ kernel, alpha).clamp_min(1e-30).log()
    labels = torch.as_tensor(cache['labels'][start-1:end], device='cuda').long()
    return scene, raw, cache, full, geometry, labels


def compatible(record):
    cache = record[2]
    return bool(np.asarray(cache['visible'])[int(cache['start'])-1:int(cache['end'])].all())


def score(raw, cache, vocab, unaries, tokens, labels):
    start, end = int(cache['start']), int(cache['end'])
    decision = unaries.scatter(1, tokens[:, None], 1.).cpu()
    state = audit.metrics(decision, (None, cache['labels'][None].repeat(2, axis=0)), raw, vocab, start, end)
    state['token_nll'] = float(-unaries.gather(1, labels[1:,None]).mean())
    return state


def evaluate(record, vocab, cost, strength, check=False):
    _, raw, cache, full, geom, labels = record
    trans = -strength * cost
    first = trans[labels[0]]
    lm, logz = log_marginals(geom, trans, first)
    decision = viterbi(geom, trans, first)
    causal = (geom + trans[labels[:-1]]).log_softmax(-1)
    if check:
        changed = geom.clone()
        changed[1:] = changed[1:].flip(-1)
        causal_changed = (changed + trans[labels[:-1]]).log_softmax(-1)
        torch.testing.assert_close(causal[0], causal_changed[0])
    joint = -(geom.gather(1, labels[1:,None]).sum() +
              trans[labels[:-1], labels[1:]].sum() - logz) / len(geom)
    arms = {
        'native': (full, full.argmax(-1)), 'step_geometry': (geom, geom.argmax(-1)),
        'decode_only': (geom, decision), 'chain': (causal, decision),
        'causal': (causal, causal.argmax(-1)),
    }
    outputs = {}
    for arm, (p, tokens) in arms.items():
        metrics = score(raw, cache, vocab, p, tokens, labels)
        if arm == 'chain':
            metrics['sequence_nll_per_token'] = float(joint)
            metrics['offline_marginal_nll'] = float(-lm.gather(1, labels[1:,None]).mean())
        else:
            metrics['sequence_nll_per_token'] = metrics['token_nll']
            metrics['offline_marginal_nll'] = metrics['token_nll']
        outputs[arm] = metrics
    return outputs


def table_summary(rows, names, out, label):
    keys = [name for name, val in rows[0]['arms'][names[0]].items() if isinstance(val,float)]
    values = {arm: np.array([[row['arms'][arm][k] for k in keys] for row in rows]) for arm in names}
    means = {a: dict(zip(keys, v.mean(0).tolist(), strict=True)) for a,v in values.items()}
    idx = np.random.default_rng(20261211).integers(len(rows), size=(2000,len(rows)))
    ci = {}
    for arm in names[1:]:
        for base in (names[0], names[1]) if arm != names[1] else (names[0],):
            draws = (values[arm]-values[base])[idx].mean(1)
            ci[f'{arm}-{base}'] = dict(zip(keys,np.quantile(draws,[.025,.975],axis=0).T.tolist(),strict=True))
    edges.table(out/'three_line_table.html', means, label)
    native = means[names[0]]
    criteria = {arm: {'ade_and_causal_nll_lower': v['ade_m'] < native['ade_m'] and v['token_nll'] < native['token_nll'],
                      'naturalness_no_mean_regression': all(v[key] <= native[key] for key in MOTION)}
                for arm,v in means.items() if arm != names[0]}
    return {'means':means, 'paired_ci95':ci, 'criteria':criteria, 'scenes':len(rows)}


def setup(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    calibration = audit.load(args.frozen_calibration)
    fit = post.set_rows(args.fit_input, args.fit_cache)
    test = post.set_rows(args.eval_input, args.eval_cache)
    if {r[0] for r in test} & {r[0] for r in fit}:
        raise ValueError('Train and development windows overlap')
    vocab_file = audit.ROOT/'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    if audit.digest(vocab_file) != calibration['vocabulary_sha256']:
        raise ValueError('Vocabulary differs from frozen calibration')
    with vocab_file.open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    v = torch.as_tensor(vocab, dtype=torch.float32, device='cuda')
    _, kernels, _, _ = post.kernels(post.corners(v))
    k, a = divmod(calibration['selected_indices']['geometry'], len(post.STRENGTH))
    cost = energy(v)
    excluded = [r[0] for r in test if not compatible(r)]
    inputs = [window(r, kernels[k], post.STRENGTH[a]) for r in fit if compatible(r)]
    outputs = [window(r, kernels[k], post.STRENGTH[a]) for r in test if compatible(r)]
    return vocab, cost, inputs, outputs, excluded


def parser_paths():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fit-input','fit-cache','eval-input','eval-cache','frozen-calibration','output'):
        p.add_argument(f'--{name}',type=Path,required=True)
    return p


@torch.inference_mode()
def main():
    parser = parser_paths()
    parser.add_argument('--frozen-sequence', type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out/'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    started = time.perf_counter()
    exact_sanity('cuda')
    vocab, cost, fit, test, excluded = setup(args)
    keys = ('ade_m','token_nll',*MOTION)
    grid = []
    for strength in (() if args.frozen_sequence else STRENGTHS):
        metrics = [evaluate(r, vocab, cost, strength) for r in fit]
        means = {arm: {k: float(np.mean([m[arm][k] for m in metrics])) for k in keys} for arm in ('native','chain')}
        native, chain = means['native'], means['chain']
        qualifies = all(chain[k] <= native[k] for k in keys)
        grid.append({'strength': strength, 'means': means, 'qualifies': qualifies})
    eligible = [row for row in grid if row['qualifies']]
    if args.frozen_sequence:
        frozen = audit.load(args.frozen_sequence)
        if (frozen['frozen_geometry_sha256'] != audit.digest(args.frozen_calibration)
                or frozen['fit_scenes'] != [r[0] for r in fit]
                or set(frozen['test_scenes'] + frozen['excluded']) & ({r[0] for r in test} | set(excluded))):
            raise ValueError('Frozen protocol mismatch or repeated development window')
        strength = frozen['selected_strength']
        selected = frozen['selection_met_all_criteria']
    else:
        strength = min(eligible or grid, key=lambda row: row['means']['chain']['token_nll'])['strength']
        selected = bool(eligible)
    protocol = {'fit_scenes':[r[0] for r in fit], 'test_scenes':[r[0] for r in test], 'excluded':excluded,
                'code_sha256':audit.digest(Path(__file__)), 'frozen_geometry_sha256':audit.digest(args.frozen_calibration),
                'selected_strength':strength, 'selection_met_all_criteria':selected,
                'calibration_grid':grid, 'closed_loop':False, 'confirmation':False}
    if args.frozen_sequence:
        protocol['frozen_sequence_sha256'] = audit.digest(args.frozen_sequence)
    path = out/'protocol.json'
    if path.exists() and audit.load(path) != json.loads(json.dumps(protocol)):
        raise ValueError('Changed protocol')
    if not path.exists():
        audit.save(path,protocol)
    rows = []
    for record in test:
        name = record[0]
        file = out/f'{name}.json'
        if file.exists():
            row = audit.load(file)
        else:
            row = {'scene':name,'arms':evaluate(record,vocab,cost,strength,check=not rows)}
            audit.save(file,row)
        rows.append(row)
        print(f'{len(rows)}/{len(test)} {name}',flush=True)
    summary = table_summary(rows, ARMS, out, '跨步 k-disks 序列后验')
    summary.update(seconds=time.perf_counter()-started,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    audit.save(out/'completion.json',summary)
    print(json.dumps(summary['criteria']),flush=True)


if __name__=='__main__':
    main()
