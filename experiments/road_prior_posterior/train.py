"""Test posterior-sampled adaptation against the existing mean-only control."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch_geometric.data import Batch

from experiments.road_prior_vector import train as matched
from experiments.road_prior_vector.model import build_decoder as vector_decoder

MODES = {'posterior_control': 'control', 'posterior_retain': 'retain'}


def build_decoder(base, arm):
    return vector_decoder(base, MODES[arm])


def posterior_objective(decoder, batch):
    sampled = batch.clone()
    for kind in ('agent', 'lane'):
        sampled[kind].z = batch[kind].z + batch[kind].z_std * torch.randn_like(batch[kind].z)
    return matched.objective(decoder, sampled)


def cache_posterior(model, splits, destination, signature):
    if destination.exists():
        cached = torch.load(destination, map_location='cpu', weights_only=False)
        assert cached['manifest_sha256'] == signature
        return cached['splits']
    statistics = {kind: {'sum_std': 0., 'sum_var': 0., 'count': 0} for kind in ('agent', 'lane')}
    channel_totals = {}
    for start in range(0, len(splits['train']), 8):
        samples = splits['train'][start:start + 8]
        batch = Batch.from_data_list(samples).cuda()
        with torch.no_grad():
            am, lm, av, lv = model.forward_encoder(batch, return_stats=True)
        for kind, mean, log_variance in (('agent', am, av), ('lane', lm, lv)):
            torch.testing.assert_close(mean, batch[kind].z, rtol=1e-4, atol=3e-5)
            deviation = (log_variance * .5).exp()
            assert torch.isfinite(deviation).all()
            statistics[kind]['sum_std'] += float(deviation.sum())
            statistics[kind]['sum_var'] += float(deviation.square().sum())
            statistics[kind]['count'] += deviation.numel()
            totals = channel_totals.setdefault(kind, {
                'mean': torch.zeros(mean.shape[1], dtype=torch.float64),
                'square': torch.zeros(mean.shape[1], dtype=torch.float64),
                'variance': torch.zeros(mean.shape[1], dtype=torch.float64), 'nodes': 0})
            totals['mean'] += mean.sum(0).cpu().double()
            totals['square'] += mean.square().sum(0).cpu().double()
            totals['variance'] += deviation.square().sum(0).cpu().double()
            totals['nodes'] += len(mean)
            for index, sample in enumerate(samples):
                sample[kind].z_std = deviation[batch[kind].batch == index].cpu()
        if start % 256 == 0:
            print(f'Posterior cache {start + len(samples)}/{len(splits["train"])}', flush=True)
    for kind, values in statistics.items():
        values['mean_std'] = values['sum_std'] / values['count']
        values['rms_std'] = (values['sum_var'] / values['count']) ** .5
        totals = channel_totals[kind]
        variance_of_means = (totals['square'] / totals['nodes'] -
                             (totals['mean'] / totals['nodes']).square()).clamp_min(0)
        mean_variance = totals['variance'] / totals['nodes']
        values['mean_latent_std_per_channel'] = variance_of_means.sqrt().tolist()
        values['posterior_noise_rms_per_channel'] = mean_variance.sqrt().tolist()
        values['aggregate_posterior_std_per_channel'] = (variance_of_means + mean_variance).sqrt().tolist()
    matched.study.save_json(destination.with_suffix('.json'), statistics)
    temporary = destination.with_suffix('.tmp')
    torch.save({'manifest_sha256': signature, 'splits': splits}, temporary)
    temporary.replace(destination)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = HERE / ('smoke' if args.smoke else 'training')
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/road_prior_l2o_v3'
    manifest = json.loads((source / 'manifest.json').read_text())
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    cached = torch.load(source / 'encoded_cache.pt', map_location='cpu', weights_only=False)
    assert cached['manifest_sha256'] == signature
    splits = cached['splits']
    for split, samples in splits.items():
        assert [sample.filename for sample in samples] == manifest[split]
    previous = json.loads((ROOT / 'experiments/road_prior_geometry/training/protocol.json').read_text())
    assert previous['manifest_sha256'] == signature
    settings = argparse.Namespace(**previous['settings'])
    seeds = [0, 1, 2]
    if args.smoke:
        splits = {name: samples[:8 if name == 'train' else 4] for name, samples in splits.items()}
        settings.steps = settings.minimum_steps = settings.patience_steps = 2
        settings.eval_every = 1
        seeds = [0]
    protocol = {'settings': vars(settings), 'seeds': seeds, 'arms': list(MODES),
                'manifest_sha256': signature, 'posterior': 'independent diagonal Gaussian samples from frozen official encoder',
                'checkpoint_selection': 'same mean-latent validation reconstruction rule as the matched control',
                'counts': {key: len(value) for key, value in splits.items()}, 'closed_loop': False}
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    matched.study.save_json(protocol_path, protocol)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    matched.study.seed_all(0)
    model, _ = matched.study.load_model()
    splits = cache_posterior(model, splits, output / 'posterior_cache.pt', signature)
    baseline, rows = matched.evaluate(model.decoder, splits['test'], settings.batch_size)
    matched.study.write_csv(output / 'official_test_scenes.csv', rows)
    results = []
    for seed in seeds:
        for arm in MODES:
            results.append(matched.train_arm(model.decoder, splits, arm, seed, settings, output,
                                             decoder_builder=build_decoder, loss_function=posterior_objective))
    assert len({row['trainable_backbone'] for row in results}) == 1
    matched.study.save_json(output / 'results.json', {'official': baseline, 'trained_arms': results})
    print('Posterior-sampled adaptation training complete.', flush=True)


if __name__ == '__main__':
    main()
