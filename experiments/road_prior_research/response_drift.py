"""Compare decoder responses to common posterior perturbations on validation data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch_geometric.data import Batch

from experiments.road_prior_vector import train as matched
from experiments.road_prior_vector.model import build_decoder, training_parameters
from experiments.road_prior_full_eval.run import sha


def equal_step_decoders(base, seed):
    folder = HERE / 'equal_step_training'
    protocol = json.loads((folder / 'protocol.json').read_text())
    steps = protocol['settings']['steps']
    if protocol['settings']['minimum_steps'] != steps or seed not in protocol['seeds']:
        raise ValueError('Expected a registered fixed-step run')
    results = json.loads((folder / 'results.json').read_text())['selected_checkpoints']
    decoders = {}
    evidence = {}
    for arm in protocol['arms']:
        arm_folder = folder / f'{arm}_seed{seed}'
        path = arm_folder / 'last.pt'
        history = json.loads((arm_folder / 'history.json').read_text())
        result, = [row for row in results if (row['arm'], row['seed']) == (arm, seed)]
        state = torch.load(path, map_location='cpu', weights_only=False)
        if (state['mode'], state['seed'], state['step']) != (arm, seed, steps):
            raise ValueError(f'Checkpoint metadata mismatch for {path}')
        if [row['step'] for row in history] != [1, steps] or result['steps'] != steps:
            raise ValueError(f'Training history mismatch for {path}')
        decoder = build_decoder(base, 'control').cuda()
        backbone, added = training_parameters(decoder)
        trainable = sum(p.numel() for p in backbone)
        if added or trainable != result['trainable_backbone']:
            raise ValueError(f'Trainable parameter mismatch for {path}')
        frozen_before = matched.frozen_hash(decoder)
        decoder.load_state_dict(state['decoder'], strict=True)
        if matched.frozen_hash(decoder) != frozen_before:
            raise ValueError(f'Frozen weights differ from the supplied base for {path}')
        decoders[arm] = decoder.eval().requires_grad_(False)
        evidence[arm] = {
            'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path),
            'checkpoint_step': state['step'], 'history_steps': [row['step'] for row in history],
            'best_step': result['best_step'], 'trainable_parameters': trainable,
            'last_clean_validation': history[-1]['validation'],
            'frozen_parameter_sha256': frozen_before,
        }
    return decoders, evidence, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--scenes', type=int, default=32)
    parser.add_argument('--equal-step-output', type=Path,
                        help='New JSON destination for the fixed last.pt comparison')
    args = parser.parse_args()
    output = args.equal_step_output or HERE / f'response_drift_seed{args.seed}.json'
    if output.exists():
        parser.error(f'Output already exists: {output}')
    if args.scenes <= 0:
        parser.error('--scenes must be positive')
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    statistics = json.loads((ROOT / 'experiments/road_prior_posterior/training/posterior_cache.json').read_text())
    agent = statistics['agent']
    signal = torch.tensor(agent['mean_latent_std_per_channel']).cuda().square()
    noise = torch.tensor(agent['posterior_noise_rms_per_channel']).cuda().square()
    inactive = signal / noise.clamp_min(1e-12) < .01
    model, _ = matched.study.load_model()
    paths = {
        'mean_control': ('road_prior_geometry', 'control', 'control'),
        'mean_retain': ('road_prior_scalar_matched', 'retain', 'retain'),
        'posterior_control': ('road_prior_posterior', 'posterior_control', 'control'),
        'posterior_retain': ('road_prior_posterior', 'posterior_retain', 'retain'),
    }
    decoders = {'official': model.decoder}
    if args.equal_step_output:
        additional, evidence, protocol = equal_step_decoders(model.decoder, args.seed)
        decoders.update(additional)
    else:
        for name, (experiment, arm, mode) in paths.items():
            path = ROOT / f'experiments/{experiment}/training/{arm}_seed{args.seed}/best.pt'
            if not path.exists():
                continue
            state = torch.load(path, map_location='cpu', weights_only=False)
            assert state['mode'] == arm and state['seed'] == args.seed
            decoder = build_decoder(model.decoder, mode).cuda()
            decoder.load_state_dict(state['decoder'], strict=True)
            decoders[name] = decoder.eval().requires_grad_(False)
    manifest_path = ROOT / 'experiments/road_prior_l2o_v3/manifest.json'
    cache_path = (ROOT / 'experiments/road_prior_posterior/training/posterior_cache.pt'
                  if args.equal_step_output else manifest_path.with_name('encoded_cache.pt'))
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    source = cache['splits']['val'][:args.scenes]
    if len(source) != args.scenes:
        raise ValueError(f'Requested {args.scenes} validation scenes but found {len(source)}')
    if args.equal_step_output:
        manifest = json.loads(manifest_path.read_text())
        canonical_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if canonical_hash != protocol['manifest_sha256'] or cache['manifest_sha256'] != canonical_hash:
            raise ValueError('Cache does not match the training protocol')
        if [s.filename for s in source] != manifest['val'][:args.scenes]:
            raise ValueError('Validation split does not match the training protocol')
    del cache
    moments_path = output.parent / f'validation_posterior_std_{args.scenes}.pt'
    moments = []
    cached_moments = False
    if args.equal_step_output and moments_path.exists():
        saved = torch.load(moments_path, map_location='cpu', weights_only=True)
        if saved['names'] != [sample.filename for sample in source]:
            raise ValueError('Validation posterior standard deviations are for a different split')
        moments = saved['batches']
        cached_moments = True
    generator = torch.Generator(device='cuda').manual_seed(20261224)
    draw_digest = hashlib.sha256()
    decode_calls = dict.fromkeys(decoders, 0)
    for name, decoder in decoders.items():
        def count_forward(module, inputs, output, name=name):
            decode_calls[name] += 1
        decoder.register_forward_hook(count_forward)
    skipped = set()
    rows = []
    with torch.no_grad():
        for start in range(0, len(source), 4):
            samples = source[start:start + 4]
            batch = Batch.from_data_list(samples).cuda()
            if cached_moments:
                a_std, l_std = (value.cuda() for value in moments[start // 4])
            else:
                am, lm, av, lv = model.forward_encoder(batch, return_stats=True)
                torch.testing.assert_close(batch['agent'].z, am, atol=2e-5, rtol=0)
                torch.testing.assert_close(batch['lane'].z, lm, atol=2e-5, rtol=0)
                a_std, l_std = (.5 * av).exp(), (.5 * lv).exp()
                if args.equal_step_output:
                    moments.append((a_std.cpu(), l_std.cpu()))
            if args.equal_step_output:
                am, lm = batch['agent'].z, batch['lane'].z
            else:
                batch['agent'].z, batch['lane'].z = am, lm
            clean = {name: matched.study.decode(decoder, batch, 'baseline')[0]
                     for name, decoder in decoders.items()}
            for kind in ('inactive_agent', 'full_posterior'):
                for repeat in range(4):
                    sampled = batch.clone()
                    a_noise = torch.randn(am.shape, device='cuda', generator=generator) * a_std
                    if kind == 'inactive_agent':
                        a_noise = a_noise * inactive
                        l_noise = torch.zeros_like(lm)
                    else:
                        l_noise = torch.randn(lm.shape, device='cuda', generator=generator) * l_std
                    sampled['agent'].z, sampled['lane'].z = am + a_noise, lm + l_noise
                    if args.equal_step_output:
                        for noise in (a_noise, l_noise):
                            draw_digest.update(noise.cpu().contiguous().numpy().tobytes())
                    responses = {name: matched.study.decode(decoder, sampled, 'baseline')[0] - clean[name]
                                 for name, decoder in decoders.items()}
                    for index, sample in enumerate(samples):
                        mask = (batch['agent'].batch == index) & (batch['agent'].type.argmax(-1) == 0)
                        if not mask.any():
                            skipped.add(sample.filename)
                            continue
                        for name, response in responses.items():
                            positional = response[mask, :2] * 32
                            difference = (response[mask, :2] - responses['official'][mask, :2]) * 32
                            rows.append({'scene': sample.filename, 'model': name, 'kind': kind, 'repeat': repeat,
                                         'position_response_squared_m2': float(positional.square().sum(-1).mean()),
                                         'response_difference_squared_m2': float(difference.square().sum(-1).mean())})
            print(f'Validation response audit {start + len(samples)}/{len(source)}', flush=True)
    if set(decode_calls.values()) != {9 * ((len(source) + 3) // 4)}:
        raise ValueError(f'Unexpected decoder forward counts: {decode_calls}')
    summary = {}
    for kind in ('inactive_agent', 'full_posterior'):
        summary[kind] = {}
        for name in decoders:
            selected = [row for row in rows if row['kind'] == kind and row['model'] == name]
            if len(selected) != (len(source) - len(skipped)) * 4 or not selected:
                raise ValueError('Incomplete response audit')
            if any(not math.isfinite(row['response_difference_squared_m2']) or
                   not math.isfinite(row['position_response_squared_m2']) for row in selected):
                raise ValueError('Nonfinite decoder response')
            summary[kind][name] = {
                'position_response_rms_m': (sum(row['position_response_squared_m2'] for row in selected) / len(selected)) ** .5,
                'difference_from_original_response_rms_m': (sum(row['response_difference_squared_m2'] for row in selected) / len(selected)) ** .5}
    result = {'seed': args.seed, 'validation_scenes': len(source), 'perturbation_repeats': 4,
              'scope': 'mechanistic validation diagnostic, not a generation-quality or novelty claim',
              'inactive_agent_channels': inactive.cpu().tolist(), 'summary': summary, 'rows': rows}
    if args.equal_step_output:
        if not cached_moments:
            temporary = moments_path.with_suffix('.tmp')
            torch.save({'names': [sample.filename for sample in source], 'batches': moments}, temporary)
            temporary.rename(moments_path)
        result.update({
            'checkpoints': evidence, 'training_protocol': protocol,
            'validation_names': [sample.filename for sample in source],
            'scenes_without_vehicles': sorted(skipped),
            'noise_seed': 20261224, 'noise_sha256': draw_digest.hexdigest(),
            'posterior_cache_sha256': sha(cache_path),
            'validation_posterior_std_sha256': sha(moments_path),
            'decoder_forward_calls': decode_calls, 'batch_size': 4,
            'script_sha256': sha(Path(__file__)),
            'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'elapsed_seconds': time.perf_counter() - started,
        })
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
