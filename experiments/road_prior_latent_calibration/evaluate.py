"""Measure variance mismatch interventions without updating model weights."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.road_prior_geometry import evaluate as static
from experiments.road_prior_geometry import report
from experiments.road_prior_vehicle_residual.evaluate import add_matched_control
from experiments.road_prior_latent_calibration.model import build_decoder


def main():
    statistics_path = ROOT / 'experiments/road_prior_posterior/training/posterior_cache.json'
    statistics = json.loads(statistics_path.read_text())['agent']
    cache_path = ROOT / 'experiments/road_prior_l2o_v3/encoded_cache.pt'
    samples = torch.load(cache_path, map_location='cpu', weights_only=False)['splits']['train']
    values = torch.cat([sample['agent'].z for sample in samples]).double()
    mean, variance = values.mean(0), values.var(0, unbiased=False)
    noise_variance = torch.tensor(statistics['posterior_noise_rms_per_channel']).double().square()
    inactive = variance / noise_variance.clamp_min(1e-12) < .01
    scales = {'inactive_mask': (~inactive).double().tolist(),
              'variance_calibration': (variance / (variance + noise_variance).clamp_min(1e-12)).sqrt().tolist()}
    protocol = {'training_cache_sha256': static.reference.sha(cache_path),
                'posterior_statistics_sha256': static.reference.sha(statistics_path),
                'agent_mean': mean.tolist(), 'scales': scales, 'inactive_threshold': .01,
                'lane_latents': 'original, preserving identical lane outputs',
                'weights': 'unchanged matched mean-trained control checkpoints',
                'purpose': 'development-only causal diagnostics, not a novelty claim'}
    path = HERE / 'preprocessing_protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    checkpoint_paths = {seed: {arm: ROOT / f'experiments/road_prior_geometry/training/control_seed{seed}/best.pt'
                               for arm in scales} for seed in (0, 1, 2)}
    static.main(directory=HERE, arms=('official', *scales), decoder_builder=build_decoder,
                latent_cache=ROOT / 'experiments/road_prior_geometry/latent_cache',
                checkpoint_paths=checkpoint_paths, state_modes={arm: 'control' for arm in scales})
    add_matched_control(HERE)
    report.main(directory=HERE, arms={'official': '官方权重基线', 'control': '均值微调原始输入',
                'inactive_mask': '抑制低信号通道', 'variance_calibration': '方差校准输入'},
                pairs=(('inactive_mask', 'control'), ('variance_calibration', 'control'),
                       ('variance_calibration', 'official')), title='潜变量输入分布干预诊断')


if __name__ == '__main__':
    main()
