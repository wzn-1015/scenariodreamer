"""Audit frozen CtRL-Sim caches and add a distance-matched causal control."""

import argparse
import hashlib
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import torch

import action_posteriors as geometry
import audit
import sequence_chain as chain
import sequence_coupling as coupling


ROOT = Path(__file__).resolve().parents[1] / 'experiment_results'
COHORTS = (
    ('sequence_av2_fresh', 'sequence_emissions', 'sequence_coupling_controls', 'sequence_chain'),
    ('sequence_av2_replication', 'sequence_replication_emissions', 'sequence_coupling_replication',
     'sequence_chain_replication'),
)
METHODS = {'native': 'native', 'E0': 'step_geometry', 'E1': 'coupling_causal',
           'E2': 'shuffled_causal', 'E3': 'token_persistence_causal'}
EVENTS = ('acceleration', 'braking', 'turning', 'straight')
SEED = 3912026
BOOT_SEED = 3922026
FLOORS = np.array([.75, .75, .12])
QUANTILE = .65
SHELLS = 8
BOOT_DRAWS = 10000
MIN_GROUP = 10
FILES = ('sequence_events.py', 'sequence_event_report.py', 'sequence_chain.py',
         'sequence_coupling.py', 'action_posteriors.py', 'sequence_collect.py', 'audit.py')


def verify_pool(data, cache):
    paths = [data / 'manifest.json', cache / 'protocol.json', cache / 'completion.json']
    manifest, protocol, status = map(audit.load, paths)
    index = {r['scene']: r for r in manifest['scenes']}
    names = protocol['scene_names']
    assert len(set(names)) == len(names) == status['scenes']
    assert {p.stem for p in cache.glob('*.npz')} == set(names)
    assert set(names) <= index.keys()
    assert protocol['manifest_sha256'] == audit.digest(paths[0])
    assert protocol['checkpoint_sha256'] == audit.MODEL_HASH
    artifacts = {}
    for name in names:
        packed = data / index[name]['file']
        digest = audit.digest(packed)
        assert digest == index[name]['packed_sha256']
        emissions = cache / f'{name}.npz'
        with np.load(emissions) as cached:
            start, end = int(cached['start']), int(cached['end'])
            assert 0 < start < end
            assert cached['full'].shape == (end, 384)
            assert cached['labels'].shape == cached['visible'].shape == (end,)
            assert np.isfinite(cached['full']).all()
        artifacts[name] = {'packed_sha256': digest, 'emission_sha256': audit.digest(emissions)}
    return manifest, protocol, artifacts, hashes(paths)


def hashes(paths):
    return {p.relative_to(audit.ROOT).as_posix(): audit.digest(p) for p in paths}


def motion_features(raw, cache):
    """Only called for offline annotation after scoring, or on the old calibration pool."""
    start, end = int(cache['start']), int(cache['end'])
    states = np.asarray(raw['actors'][1, start:end+1], dtype=np.float64)
    assert len(states) == end-start+1
    speed = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1) / audit.DT
    accel = (speed[3:] - speed[:-3]) / (3*audit.DT)
    yaw = np.abs(audit.orientation_delta(states[3:, 4] - states[:-3, 4])) / (3*audit.DT)
    moving = np.convolve(speed, np.ones(3)/3, mode='valid') >= 1.
    peaks = np.array([max(0., accel.max()), max(0., -accel.min()),
                      yaw[moving].max() if moving.any() else 0.])
    assert np.isfinite(peaks).all()
    return peaks, float(np.median(speed))


def annotate(raw, cache, thresholds):
    peaks, speed = motion_features(raw, cache)
    events = [name for name, present in zip(EVENTS[:3], peaks >= thresholds, strict=True) if present]
    if not events:
        events = ['straight' if speed >= 1. else 'quiet_low_speed']
    return events, {**dict(zip(EVENTS[:3], peaks.tolist(), strict=True)), 'median_speed_m_s': speed}


def matched_cost(cost, distance):
    """Keep each row's diagonal and cost multiset in each radial rank shell."""
    cost_cpu = cost.cpu().numpy()
    ranks = np.argsort(distance.cpu().numpy(), axis=1, kind='stable')
    candidate = cost_cpu.copy()
    rng = np.random.default_rng(SEED)
    for i, order in enumerate(ranks):
        for shell in np.array_split(order[order != i], SHELLS):
            candidate[i, shell] = cost_cpu[i, rng.permutation(shell)]
            np.testing.assert_array_equal(np.sort(candidate[i, shell]), np.sort(cost_cpu[i, shell]))
    np.testing.assert_array_equal(candidate.diagonal(), cost_cpu.diagonal())
    return torch.as_tensor(candidate, device=cost.device)


def entropy(prob):
    return -(prob * prob.clamp_min(1e-30).log()).sum(-1)


def condition(geom, prior_tokens, kernel, mix):
    """Read only paired emissions at t-1,t and the already observed action t-1."""
    prob = geom.exp()
    # Isolate the convergence check for each pair. A later pair must not decide
    # how many iterations the present pair executes.
    pi = torch.cat([coupling.transports(prob[t:t+2], kernel) for t in range(len(prob)-1)])
    q = (pi / pi.sum(2, keepdim=True).clamp_min(1e-30)).lerp(prob[1:, None], 1-mix)
    row_error = (q.sum(2)-1).abs().max()
    marginal = (prob[:-1, :, None] * q).sum(1)
    column_error = (marginal - prob[1:]).abs().max()
    torch.testing.assert_close(q.sum(2), torch.ones_like(prob[:-1]), atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(marginal, prob[1:], atol=3e-5, rtol=3e-4)
    selected = q[torch.arange(len(q), device=geom.device), prior_tokens]
    selected = torch.cat((prob[:1], selected))
    return selected.clamp_min(1e-30).log(), {
        'conditional_entropy_nats': float(entropy(selected).mean()),
        'marginal_entropy_max_error_nats': float((entropy(marginal)-entropy(prob[1:])).abs().max()),
        'row_max_abs_error': float(row_error), 'column_max_abs_error': float(column_error),
    }


def audit_inputs():
    vocabulary = audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl'
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    frozen_file = ROOT / 'sequence_coupling_rounded/protocol.json'
    geometry_file = ROOT / 'action_posteriors/protocol.json'
    frozen, geom = audit.load(frozen_file), audit.load(geometry_file)
    assert audit.digest(checkpoint) == audit.MODEL_HASH
    assert audit.digest(vocabulary) == geom['vocabulary_sha256']
    assert (frozen['chosen']['strength'], frozen['chosen']['mix']) == (2., .4)
    assert frozen['frozen_geometry_sha256'] == audit.digest(geometry_file)
    fit_data, fit_cache = ROOT / 'typed_av2_r2', ROOT / 'path_validation'
    _, fit_protocol, fit_hashes, sources = verify_pool(fit_data, fit_cache)
    prior = set()
    cohorts = []
    excluded = {}
    records = {}
    for data_name, cache_name, arms_name, chain_name in COHORTS:
        data, cache, arms, chains = (ROOT / p for p in (data_name, cache_name, arms_name, chain_name))
        manifest, emission, digests, verified = verify_pool(data, cache)
        ids = {r['scene'] for r in manifest['scenes']}
        prior_exclusions = audit.load(ROOT / 'sequence_prior_exclusion.json')
        previous_studies = {r['scene'] for r in prior_exclusions['scenes']}
        assert not ids & (prior | set(fit_protocol['scene_names']) | previous_studies)
        prior |= ids
        previous, path_protocol = (audit.load(p / 'protocol.json') for p in (arms, chains))
        assert previous['frozen_coupling_sha256'] == audit.digest(frozen_file)
        assert previous['chosen'] == frozen['chosen']
        assert path_protocol['selected_strength'] == .015
        names = previous['test_scenes']
        assert names == path_protocol['test_scenes']
        dropped = set(previous['excluded'])
        assert dropped == set(path_protocol['excluded'])
        assert set(emission['scene_names']) == set(names) | dropped
        for p in (arms, chains):
            assert audit.load(p / 'completion.json')['scenes'] == len(names)
            sources.update(hashes([p / 'protocol.json', p / 'completion.json', p / 'three_line_table.html']))
        for record in geometry.set_rows(data, cache):
            name = record[0]
            if not chain.compatible(record):
                assert name in dropped
                excluded[name] = 'incomplete focal-vehicle visibility during predecessor or scoring window'
                continue
            assert name in names
            previous_result = arms / f'{name}.json'
            entries = audit.load(previous_result)
            assert entries['scene'] == name and set(METHODS.values()) <= entries['arms'].keys()
            records[name] = (record, entries['arms'])
            digests[name]['prior_score_sha256'] = audit.digest(previous_result)
        for name in sorted(ids - set(emission['scene_names'])):
            excluded[name] = 'previously reserved for smoke test, not a formal development window'
        cohorts.append({'manifest': data_name, 'logits': cache_name, 'prior_scores': arms_name,
                        'packed_windows': len(ids), 'cached_windows': len(digests),
                        'included_scenes': names, 'files': digests})
        sources.update(verified)
    for name in ('sequence_pooled', 'sequence_coupling_pooled', 'sequence_coupling_rounded'):
        old = ROOT / name
        assert audit.load(old / 'completion.json')['scenes'] in (40, 81)
        sources.update(hashes([old / 'completion.json', old / 'three_line_table.html']))
    fit = [r for r in geometry.set_rows(fit_data, fit_cache) if chain.compatible(r)]
    assert [r[0] for r in fit] == frozen['fit_scenes']
    thresholds = np.maximum(np.quantile([motion_features(*r[1:])[0] for r in fit], QUANTILE, axis=0), FLOORS)
    sources.update(hashes([frozen_file, geometry_file, ROOT / 'sequence_prior_exclusion.json',
                           ROOT / 'sequence_replication_exclusion.json']))
    proto = {
        'cohorts': cohorts, 'exclusions': excluded, 'thresholds': dict(zip(EVENTS[:3], thresholds.tolist())),
        'threshold_calibration': {'quantile': QUANTILE, 'floors': FLOORS.tolist(), 'cache_files': fit_hashes,
                                  'scene_ids': [r[0] for r in fit]},
        'labels': 'multi-label dynamics; straight requires no dynamic event and median speed >= 1 m/s; quiet low speed retained separately',
        'features': 'position-derived 10 Hz speed; max signed 0.3 s acceleration and abs wrapped 0.3 s yaw-rate; turning requires local mean speed >= 1 m/s',
        'checkpoint': hashes([checkpoint]), 'vocabulary': hashes([vocabulary]), 'prior_sources': sources,
        'code': hashes([Path(__file__).with_name(p) for p in FILES]),
        'strength': 2., 'mix': .4, 'chain_strength_outside_experiment': .015,
        'coupling_solver': 'E1–E4 use the same 240-iteration transport solver and independent per-pair stopping',
        'seeds': {'E2_original': 20261211, 'E4': SEED, 'bootstrap': BOOT_SEED},
        'E4': {'distance': 'mean distance between corresponding corners in existing 4-corner k-disks embedding',
               'shells': SHELLS, 'diagonal': 'fixed', 'permutation': 'independent per row and shell',
               'iterations': 240, 'normalization': 'same bounded-rounding Sinkhorn and mixture as E1–E3; independent pair stopping',
               'prefix_check': 'strict prefix equality at floating-point tolerances; pilot revealed batch-shared stopping drift'},
        'bootstrap': {'draws': BOOT_DRAWS, 'unit': 'scene paired by ID across all arms and event strata',
                      'primary': 'equal-weight acceleration, braking, turning mean of scene mean token NLL',
                      'holm_family': 'two NLL contrasts E1−E3 and E1−E4 across four strata and dynamic macro',
                      'minimum_scenes_for_inference': MIN_GROUP, 'alpha': .05},
        'go_rule': 'both contrasts need negative estimates, intervals below zero and Holm p<.05 in all three dynamic groups; turning-only if both criteria hold there but not generally; otherwise no-go',
        'closed_loop': False, 'confirmation': False, 'emission_recollection': False, 'training': False,
    }
    return proto, fit, records, vocabulary, geom


def write_new_or_check(path, data):
    if path.exists():
        if audit.load(path) != data:
            raise ValueError(f'Frozen artifact mismatch: {path}')
    else:
        audit.save(path, data)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    protocol, fit, records, vocabulary, geom_info = audit_inputs()
    write_new_or_check(out / 'protocol.json', protocol)
    if not (out / 'audit.md').exists():
        (out / 'audit.md').write_text(
            '# 只读审计\n\n'
            '- 既有正式缓存 42 + 45，全部可读，哈希已记录。有效评分 40 + 41，'
            '两批完整打包队列及旧校准池互不重叠。3 个冒烟、6 个可见性排除保留。\n'
            '- E0–E3 和原生模型的旧逐场结果已完成。直接复用原生与 E0。E1–E4 用统一的独立停止重算后验。'
            '物理、乱序与持续性共用 2.0 / 0.4，'
            '0.015 属于上一轮另一种因果后验。\n'
            '- 旧未舍入耦合运行因边际误差中止，已由修复版取代。旧失败目录及日志保留。\n'
            '- 预检 RTX 4060 Laptop 可用 6527 MiB，未见其他 Python 或实验 PowerShell。'
            'WDDM 计算进程明细部分受访问限制。PyTorch 2.2.0+cu121，CUDA 可用。\n', encoding='utf-8')
    print(f'Audit complete: {len(records)} scored scenes; thresholds={protocol["thresholds"]}', flush=True)
    if args.audit_only:
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    with vocabulary.open('rb') as handle:
        vocab = np.asarray(pickle.load(handle)['V'])
    v = torch.as_tensor(vocab, dtype=torch.float32, device='cuda')
    cost = chain.energy(v)
    distance, kernels, _, _ = geometry.kernels(geometry.corners(v))
    matched = matched_cost(cost, distance)
    e1 = (-protocol['strength'] * cost).exp()
    e4 = (-protocol['strength'] * matched).exp()
    permutation = torch.as_tensor(np.random.default_rng(20261211).permutation(len(v)), device=v.device)
    e2 = e1[permutation][:, permutation]
    e3 = torch.full_like(e1, float(e1.min()))
    e3.fill_diagonal_(1.)
    comparison = dict(zip(('E1', 'E2', 'E3', 'E4'), (e1, e2, e3, e4), strict=True))
    h1, h4 = (entropy(k / k.sum(1, keepdim=True)) for k in (e1, e4))
    torch.testing.assert_close(h1, h4, atol=3e-6, rtol=2e-6)
    k, a = divmod(geom_info['selected_indices']['geometry'], len(geometry.STRENGTH))
    mix = protocol['mix']
    diagnostics_file = out / 'control_validation.json'
    if not diagnostics_file.exists():
        fitted = []
        for r in fit:
            _, _, _, _, probabilities, labels = chain.window(r, kernels[k], geometry.STRENGTH[a])
            values = [condition(probabilities, labels[1:-1], kernel, mix)[1] for kernel in (e1, e4)]
            fitted.append({'scene': r[0], 'E1': values[0], 'E4': values[1]})
        first = chain.window(fit[0], kernels[k], geometry.STRENGTH[a])
        _, _, _, _, g, labels = first
        prefix, _ = condition(g[:2], labels[1:2], e4, mix)
        torch.testing.assert_close(prefix, condition(g, labels[1:-1], e4, mix)[0][:2])
        validation = {'diagonal_exact': True, 'within_each_shell_cost_multisets_exact': True,
                      'row_kernel_entropy_max_error_nats': float((h1-h4).abs().max()),
                      'changed_off_diagonal_fraction': float((cost != matched).sum()) / (len(v)*(len(v)-1)),
                      'E4_cost_float32_sha256': hashlib.sha256(matched.cpu().numpy().tobytes()).hexdigest(),
                      'prefix_invariance_checked': True, 'fit_diagnostics': fitted}
        audit.save(diagnostics_file, validation)
    print(f'E4 control validated: {diagnostics_file}', flush=True)
    rows = out / 'scenes'
    rows.mkdir(exist_ok=True)
    limits = [protocol['thresholds'][name] for name in EVENTS[:3]]
    for i, (name, (record, previous)) in enumerate(records.items(), 1):
        path = rows / f'{name}.json'
        if path.exists():
            continue
        try:
            _, raw, cache, _, g, labels = chain.window(record, kernels[k], geometry.STRENGTH[a])
            scores = {arm: {key: value for key, value in previous[old].items()
                            if key not in ('sequence_nll_per_token', 'offline_marginal_nll')}
                      for arm, old in METHODS.items() if arm in ('native', 'E0')}
            diagnostics = {}
            for arm, kernel in comparison.items():
                conditional, diagnostics[arm] = condition(g, labels[1:-1], kernel, mix)
                scores[arm] = chain.score(raw, cache, vocab, conditional, conditional.argmax(-1), labels)
            delta = {arm: scores[arm]['token_nll'] - previous[METHODS[arm]]['token_nll']
                     for arm in ('E1', 'E2', 'E3')}
            # Offline labels are used to annotate events only after scoring the causal path.
            events, features = annotate(raw, cache, limits)
            audit.save(path, {'scene': name, 'events': events, 'event_features': features,
                              'scores': scores, 'normalization_validation': diagnostics,
                              'nll_difference_from_previous_batch_stopping': delta})
        except Exception:
            failed = rows / f'{name}.failure.txt'
            with failed.open('a', encoding='utf-8') as handle:
                handle.write(traceback.format_exc())
            raise
        print(f'{i}/{len(records)} {name}', flush=True)
    runtime = out / 'scoring_complete.json'
    if not runtime.exists():
        audit.save(runtime, {'scenes': len(records), 'elapsed_last_session_s': time.perf_counter()-start,
                             'peak_gpu_mib': torch.cuda.max_memory_allocated()/2**20})


if __name__ == '__main__':
    main()
