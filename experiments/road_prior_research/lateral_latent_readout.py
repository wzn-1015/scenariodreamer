"""Ablate sample-aligned decoder readouts and projected latent updates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

import lateral_calibration as calibration


base = calibration.base
HERE = calibration.HERE
ROOT = calibration.ROOT
COHORT = HERE / 'lateral_validation'
ARMS = ('anchored_head', 'relation_head', 'latent_update')
FIT_RIDGE = .03
LATENT_STEPS = 5
LATENT_LR = .01
LATENT_RADIUS = .08


def graph_features(features, scene):
    v = features.new_tensor(scene['vehicles'])
    orientation = v[:, 3:5]
    orientation = orientation / orientation.norm(dim=1, keepdim=True).clamp_min(1e-5)
    relative = v[None, :, :2] - v[:, None, :2]
    gap = relative.norm(dim=-1)
    aligned = orientation @ orientation.T
    # Local edge-dependent weights have a separate geometry signal and a learned readout.
    weight = torch.exp(-gap / 4.) * ((aligned + 1.) * .5) * (gap <= 8.)
    weight.fill_diagonal_(0.)
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1.)
    forward = (weight * (relative * orientation[:, None]).sum(-1)).sum(1)
    lateral = (weight * (relative[:, :, 1] * orientation[:, None, 0] -
                         relative[:, :, 0] * orientation[:, None, 1])).sum(1)
    local = torch.stack((forward, lateral, weight.sum(1)), dim=1)
    return torch.cat((features, weight @ features, local), dim=1)


def fit_ridge(features, targets):
    mu = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(.001)
    x = (features - mu) / scale
    gram = x.T @ x / len(x)
    gram.diagonal().add_(FIT_RIDGE)
    intercept = targets.mean(0)
    weights = torch.linalg.solve(gram, x.T @ (targets - intercept) / len(x))
    return {'mean': mu, 'scale': scale, 'bias': intercept, 'weights': weights}


def predict(features, fit):
    return (features - fit['mean']) / fit['scale'] @ fit['weights'] + fit['bias']


def guarded_positions(original, delta):
    vehicles = original['vehicles']
    delta = np.asarray(delta)
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite correction')
    delta = delta * np.minimum(1., base.MAX_SHIFT / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]
    proposed = vehicles.copy()
    proposed[:, :2] = np.clip(vehicles[:, :2] + delta, -32., 32.)
    if base.collision_pairs(proposed) - base.collision_pairs(vehicles):
        return original, 'new_collision_pair'
    np.testing.assert_array_equal(proposed[:, 2:], vehicles[:, 2:])
    return {**original, 'vehicles': proposed}, 'applied'


def fit_features(batch_path, record, model, cfg, curves):
    readout = []
    hook = model.decoder.pred_agent_states.register_forward_pre_hook(
        lambda module, args: readout.append(args[0].detach()))
    try:
        scenes = base.pool_scenes(batch_path, record, model, cfg)
    finally:
        hook.remove()
    features, = readout
    batch = record['batch']
    types = record['teacher_agent_logits'].argmax(dim=1) == 0
    groups = []
    for index, scene in enumerate(scenes.values()):
        mask = ((batch['agent'].batch == index) & types).to(features.device)
        x = features[mask]
        target, _ = calibration.apply_constraint(scene, curves, 'conditional_graph')
        y = x.new_tensor(target['vehicles'][:, :2] - scene['vehicles'][:, :2])
        if len(x) != len(y):
            raise ValueError('Feature and target order mismatch')
        groups.append((x, graph_features(x, scene), y))
    return [torch.cat(group) for group in zip(*groups, strict=True)]


def infer_batch(record, model, original, targets, fits):
    batch = record['batch'].cuda()
    z = batch['agent'].z
    lane = batch['lane'].z
    edges = base.reference.get_edge_indices(batch)
    readout = []
    hook = model.decoder.pred_agent_states.register_forward_pre_hook(
        lambda module, args: readout.append(args[0].detach()))
    try:
        with torch.no_grad():
            states, logits, types, *_ = model.decoder(z, lane, *edges)
    finally:
        hook.remove()
    torch.testing.assert_close(states.cpu(), record['teacher_agent_states'], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(logits.cpu(), record['teacher_agent_logits'], atol=2e-5, rtol=2e-5)
    features, = readout
    official_xy = states[:, :2].clamp(-1., 1.) * 32.
    target_xy = official_xy.clone()
    groups = []
    for index, (scene, target) in enumerate(zip(original, targets, strict=True)):
        mask = (batch['agent'].batch == index) & (types == 0)
        observed = official_xy[mask].cpu().numpy()
        np.testing.assert_allclose(observed, scene['vehicles'][:, :2], atol=2e-5, rtol=0)
        shift = target['vehicles'][:, :2] - scene['vehicles'][:, :2]
        target_xy[mask] += z.new_tensor(shift)
        groups.append(mask)
    selected = (target_xy != official_xy).any(dim=1)
    if selected.any():
        correction = torch.zeros_like(z, requires_grad=True)
        optimizer = torch.optim.Adam([correction], lr=LATENT_LR)
        for _ in range(LATENT_STEPS):
            optimizer.zero_grad(set_to_none=True)
            new = model.decoder(z + correction, lane, *edges)
            xy = new[0][:, :2].clamp(-1., 1.) * 32.
            objective = (xy - target_xy).square().mean() + .25 * (new[0][:, 2:] - states[:, 2:]).square().mean()
            objective.backward()
            optimizer.step()
            with torch.no_grad():
                correction.mul_(selected[:, None])
                correction.mul_((LATENT_RADIUS / correction.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp(max=1.))
        with torch.no_grad():
            new = model.decoder(z + correction, lane, *edges)
            displacement = (new[0][:, :2].clamp(-1., 1.) * 32. - official_xy) * selected[:, None]
            displacement = torch.where((new[2] == types)[:, None], displacement, 0.)
    else:
        displacement = torch.zeros_like(official_xy)
    rows = []
    arms = {arm: [] for arm in ARMS}
    for scene, mask in zip(original, groups, strict=True):
        x = features[mask]
        deltas = (predict(x, fits['anchored_head']), predict(graph_features(x, scene), fits['relation_head']),
                  displacement[mask])
        status = {}
        for arm, delta in zip(ARMS, deltas, strict=True):
            new_scene, status[arm] = guarded_positions(scene, delta.cpu().numpy())
            arms[arm].append(new_scene)
        rows.append(status)
    return arms, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    protocol = calibration.read_json(COHORT / 'protocol.json')
    pool = calibration.read_json(base.POOL / 'completion.json')
    curves = calibration.read_json(COHORT / 'calibration.json')
    val_files = protocol['validation_generated'][:2] if args.smoke else protocol['validation_generated']
    train_files = protocol['fit_generated'][:8] if args.smoke else protocol['fit_generated']
    run_protocol = {
        'code_sha256': base.reference.sha(Path(__file__)), 'cohort_sha256': base.reference.sha(COHORT / 'protocol.json'),
        'calibration_sha256': base.reference.sha(COHORT / 'calibration.json'), 'train_files': train_files,
        'validation_files': val_files, 'ridge': FIT_RIDGE, 'latent_steps': LATENT_STEPS, 'latent_lr': LATENT_LR,
        'latent_radius': LATENT_RADIUS, 'closed_loop': False, 'confirmation': False,
    }
    path = out / 'protocol.json'
    if path.exists() and calibration.read_json(path) != run_protocol:
        raise ValueError('Resume protocol mismatch')
    if not path.exists():
        base.write_result(path, run_protocol)
    model, cfg = base.load_model()
    weights = out / 'head_weights.pt'
    if weights.exists():
        fits = torch.load(weights, map_location='cuda', weights_only=True)
    else:
        collected = []
        for index, name in enumerate(train_files):
            batch_path = base.POOL / name
            if base.reference.sha(batch_path) != pool['sha256'][name]:
                raise ValueError(f'Bad cache hash for {name}')
            record = torch.load(batch_path, map_location='cpu', weights_only=False)
            collected.append(fit_features(batch_path, record, model, cfg, curves))
            if index % 16 == 0:
                print(f'Decoder feature batch {index + 1}/{len(train_files)}', flush=True)
        own, relational, labels = (torch.cat(group) for group in zip(*collected, strict=True))
        # Each row targets a position residual against the frozen official decoder.
        fits = {'anchored_head': fit_ridge(own, labels), 'relation_head': fit_ridge(relational, labels)}
        temporary = weights.with_suffix('.tmp')
        torch.save(fits, temporary)
        temporary.rename(weights)
    scenarios = {arm: [] for arm in ARMS}
    official = []
    statuses = []
    for name in val_files:
        batch_path = base.POOL / name
        original, _, _ = base.reference.read(calibration.BASELINE / batch_path.with_suffix('.pkl').name)
        targets, _ = base.reference.read(COHORT / batch_path.with_suffix('.pkl').name)
        chunk = out / batch_path.with_suffix('.pkl').name
        if chunk.exists():
            arms, rows = base.reference.read(chunk)
        else:
            if base.reference.sha(batch_path) != pool['sha256'][name]:
                raise ValueError(f'Bad cache hash for {name}')
            record = torch.load(batch_path, map_location='cpu', weights_only=False)
            arms, rows = infer_batch(record, model, original, targets['conditional_graph'], fits)
            base.reference.dump(chunk, (arms, rows))
        for arm, group in arms.items():
            scenarios[arm].extend(group)
        official.extend(original)
        statuses.extend(rows)
        print(f'Latent/head validation {len(statuses)}/{4*len(val_files)}', flush=True)
    real_names = protocol['validation_real'][:len(official)]
    real = [base.METRICS.convert_data_to_unified_format(base.reference.read(
        ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt') for name in real_names]
    complete = calibration.read_json(COHORT / 'completion.json')
    lane_names = ('route_length_mean', 'route_length_std', 'endpoint_dist_mean', 'endpoint_dist_std',
                  'frechet_connectivity', 'frechet_density', 'frechet_reach', 'frechet_convenience')
    maps = {key: complete['arms']['official'][key] for key in lane_names}
    if args.smoke:
        maps = {key: float(value) for key, value in base.METRICS.compute_lane_metrics(official, real).items()}
        metrics = {'official': {**maps, **base.evaluate(official, real)}}
    else:
        metrics = complete['arms'].copy()
    metrics.update({arm: {**maps, **base.evaluate(group, real)} for arm, group in scenarios.items()})
    results = {
        'arms': metrics, 'screen': {arm: calibration.screen(metrics['official'], values)
                                   for arm, values in metrics.items() if arm != 'official'},
        'statuses': {arm: dict(Counter(row[arm] for row in statuses)) for arm in ARMS},
        'seconds': time.perf_counter() - start, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'head_weights_sha256': base.reference.sha(weights),
    }
    if not (out / 'three_line_table.html').exists():
        calibration.output_table(out / 'three_line_table.html', metrics)
    base.write_result(out / 'completion.json', results)


if __name__ == '__main__':
    main()
