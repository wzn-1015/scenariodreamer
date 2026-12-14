"""Couple neighboring actions while preserving their calibrated one-step marginals."""

import json
from pathlib import Path
import time

import numpy as np
import torch

import audit
import sequence_chain as chain


GRID = (.08, .2, .5, 1.0, 2.0)
MIX = (.4, 1.0)
ARMS = ('native', 'step_geometry', 'coupling', 'coupling_causal', 'shuffled_motion')
REPLICATION_ARMS = (*ARMS, 'shuffled_causal', 'token_persistence_causal')
ROUNDED_PILOT_SHA256 = 'c4813b3d6a18e77b9a5253b2d090818457f464b0af59273afceb7976cf73ff53'


def transports(prob, kernel):
    left, right = prob[:-1], prob[1:]
    u = torch.ones_like(left)
    v = torch.ones_like(right)
    for step in range(240):
        u = left / (v @ kernel.T).clamp_min(1e-30)
        v = right / (u @ kernel).clamp_min(1e-30)
        if (step + 1) % 24 == 0 and torch.allclose(u * (v @ kernel.T), left, atol=2e-5, rtol=2e-4):
            break
    pi = u.unsqueeze(2) * kernel * v.unsqueeze(1)
    # Trim excess row and column mass, then fill the two deficits with a rank-one update.
    pi *= (left / pi.sum(2).clamp_min(1e-30)).clamp_max(1).unsqueeze(2)
    pi *= (right / pi.sum(1).clamp_min(1e-30)).clamp_max(1).unsqueeze(1)
    missing_left = (left - pi.sum(2)).clamp_min(0)
    missing_right = (right - pi.sum(1)).clamp_min(0)
    correction = missing_left.sum(1, keepdim=True)
    if float(correction.max()) > .02:
        raise ValueError('Sinkhorn rounding would redistribute more than 2% of the pair mass')
    pi += missing_left.unsqueeze(2) * (
        missing_right / missing_right.sum(1, keepdim=True).clamp_min(1e-30)
    ).unsqueeze(1)
    torch.testing.assert_close(pi.sum(2), left, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(pi.sum(1), right, atol=3e-5, rtol=3e-4)
    return pi


def viterbi(initial, trans):
    m = initial
    parents = []
    for transition in trans:
        m, arg = (m[:, None]+transition).max(0)
        parents.append(arg)
    path = [m.argmax()]
    for parent in reversed(parents):
        path.append(parent[path[-1]])
    return torch.stack(path[::-1])


def coupled(record, vocab, kernel, mix):
    _, raw, cache, full, geom, labels = record
    prob = geom.exp()
    pi = transports(prob, kernel)
    q = pi / pi.sum(2, keepdim=True).clamp_min(1e-30)
    q = q.lerp(prob[1:, None], 1-mix)
    torch.testing.assert_close(q.sum(2), torch.ones_like(prob[:-1]), atol=3e-5, rtol=3e-4)
    torch.testing.assert_close((prob[:-1, :, None] * q).sum(1), prob[1:], atol=3e-5, rtol=3e-4)
    logq = q.clamp_min(1e-30).log()
    conditional = torch.cat((geom[:1], logq[torch.arange(len(logq),device=geom.device), labels[1:-1]]))
    decision = viterbi(geom[0], logq)
    base = (raw, cache, vocab)
    path = chain.score(*base, conditional, decision, labels)
    causal = chain.score(*base, conditional, conditional.argmax(-1), labels)
    for result in (path, causal):
        result['sequence_nll_per_token'] = result['token_nll']
        result['offline_marginal_nll'] = float(-geom.gather(1, labels[1:,None]).mean())
    return path, causal


def base_arms(record, vocab):
    _, raw, cache, full, geom, labels = record
    output = {}
    for arm, p in (('native', full), ('step_geometry', geom)):
        item = chain.score(raw,cache,vocab,p,p.argmax(-1),labels)
        item.update(sequence_nll_per_token=item['token_nll'],offline_marginal_nll=item['token_nll'])
        output[arm] = item
    return output


@torch.inference_mode()
def main():
    parser = chain.parser_paths()
    parser.add_argument('--frozen-coupling', type=Path)
    parser.add_argument('--reuse-pilot', action='store_true',
                        help='Add the two causal controls to a completed frozen pilot')
    args = parser.parse_args()
    if args.reuse_pilot and not args.frozen_coupling:
        parser.error('--reuse-pilot requires --frozen-coupling')
    out = args.output
    out.mkdir(exist_ok=True)
    if (out/'completion.json').exists():
        print(f'Already complete: {out}',flush=True)
        return
    started = time.perf_counter()
    vocab, cost, fit, test, excluded = chain.setup(args)
    order = torch.as_tensor(np.random.default_rng(20261211).permutation(len(vocab)),device=cost.device)
    base = [base_arms(r,vocab)['native'] for r in fit]
    keys = ('ade_m','token_nll',*chain.MOTION)
    comparison = {k: float(np.mean([m[k] for m in base])) for k in keys}
    grid = []
    for strength in (() if args.frozen_coupling else GRID):
        kernel = (-strength*cost).exp()
        for mix in MIX:
            results = [coupled(r,vocab,kernel,mix)[0] for r in fit]
            ms = {k: float(np.mean([m[k] for m in results])) for k in keys}
            grid.append({'strength':strength,'mix':mix,'means':ms,
                         'qualifies':all(ms[k] <= comparison[k] for k in keys)})
    eligible = [row for row in grid if row['qualifies']]
    if args.frozen_coupling:
        frozen = audit.load(args.frozen_coupling)
        test_ids = {r[0] for r in test}
        frozen_ids = set(frozen['test_scenes'])
        if (frozen['frozen_geometry_sha256'] != audit.digest(args.frozen_calibration)
                or (frozen.get('rounding') != 'rank_one_v1'
                    and frozen['source_sha256'] != ROUNDED_PILOT_SHA256)
                or frozen['fit_scenes'] != [r[0] for r in fit]):
            raise ValueError('Frozen coupling mismatch')
        if args.reuse_pilot:
            prior = audit.load(args.frozen_coupling.parent / 'completion.json')
            if test_ids != frozen_ids or set(excluded) != set(frozen['excluded']) or prior['scenes'] != len(test):
                raise ValueError('Completed pilot does not match the requested inputs')
        elif (frozen_ids | set(frozen['excluded'])) & (test_ids | set(excluded)):
            raise ValueError('Repeated development window')
        chosen = frozen['chosen']
    else:
        chosen = min(eligible or grid,key=lambda row:row['means']['token_nll'])
    kernel = (-chosen['strength']*cost).exp()
    sham = kernel[order][:,order]
    identity = torch.full_like(kernel, float(kernel.min()))
    identity.fill_diagonal_(1.)
    protocol = {'fit_scenes':[r[0] for r in fit], 'test_scenes':[r[0] for r in test],
                'excluded':excluded,'chosen':chosen,'calibration_grid':grid,
                'source_sha256':audit.digest(Path(__file__)), 'rounding':'rank_one_v1',
                'frozen_geometry_sha256':audit.digest(args.frozen_calibration),
                'closed_loop':False,'confirmation':False}
    if args.frozen_coupling:
        protocol['frozen_coupling_sha256'] = audit.digest(args.frozen_coupling)
        protocol['controls'] = ['matched shuffled causal', 'token identity with matched kernel dynamic range']
        protocol['reused_completed_pilot_arms'] = args.reuse_pilot
    path = out/'protocol.json'
    if path.exists() and audit.load(path)!=json.loads(json.dumps(protocol)):
        raise ValueError('Changed protocol')
    if not path.exists():
        audit.save(path,protocol)
    rows = []
    for record in test:
        scene = record[0]
        path = out/f'{scene}.json'
        if path.exists():
            r = audit.load(path)
        else:
            placebo, placebo_causal = coupled(record, vocab, sham, chosen['mix'])
            if args.reuse_pilot:
                arms = audit.load(args.frozen_coupling.parent / f'{scene}.json')['arms']
            else:
                baseline = base_arms(record, vocab)
                combined, causal = coupled(record, vocab, kernel, chosen['mix'])
                arms = {**baseline,'coupling':combined,'coupling_causal':causal,'shuffled_motion':placebo}
            if args.frozen_coupling:
                _, persistence = coupled(record,vocab,identity,chosen['mix'])
                arms.update(shuffled_causal=placebo_causal,token_persistence_causal=persistence)
            r = {'scene':scene,'arms':arms}
            audit.save(path,r)
        rows.append(r)
        print(f'{len(rows)}/{len(test)} {scene}',flush=True)
    names = REPLICATION_ARMS if args.frozen_coupling else ARMS
    summary = chain.table_summary(rows, names, out, '保持单步边际的跨步动作后验')
    summary.update(seconds=time.perf_counter()-started,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    audit.save(out/'completion.json',summary)
    print(json.dumps(summary['criteria']),flush=True)


if __name__=='__main__':
    main()
