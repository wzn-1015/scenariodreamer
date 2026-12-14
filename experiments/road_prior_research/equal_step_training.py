"""Equal-step, common-dropout comparison for the posterior-input hypothesis."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.road_prior_vector import train as matched
from experiments.road_prior_vector.model import build_decoder as original_decoder


def build_decoder(base, arm):
    return original_decoder(base, 'control')


def posterior_loss(seed):
    def objective(decoder, batch):
        names = '|'.join(batch.filename)
        digest = hashlib.sha256(f'equal_step|{seed}|{names}'.encode()).digest()
        generator = torch.Generator(device='cuda').manual_seed(int.from_bytes(digest[:8], 'little'))
        sampled = batch.clone()
        for kind in ('agent', 'lane'):
            noise = torch.randn(batch[kind].z.shape, device='cuda', generator=generator)
            sampled[kind].z = batch[kind].z + batch[kind].z_std * noise
        return matched.objective(decoder, sampled)
    return objective


def main():
    output = HERE / 'equal_step_training'
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    data = torch.load(ROOT / 'experiments/road_prior_posterior/training/posterior_cache.pt',
                      map_location='cpu', weights_only=False)
    settings = argparse.Namespace(steps=1000, minimum_steps=1000, patience_steps=1000,
                                 eval_every=1000, batch_size=4, backbone_lr=1e-5, gate_lr=1e-4)
    protocol = {'settings': vars(settings), 'manifest_sha256': data['manifest_sha256'],
                'seeds': [0, 1, 2], 'arms': ['mean_step', 'posterior_step'],
                'comparison_checkpoint': 'last.pt at exactly 1000 steps, independent of validation selection',
                'randomness': 'same data order and dropout RNG; posterior draws use a separate content-seeded generator'}
    path = output / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    matched.study.save_json(path, protocol)
    matched.study.seed_all(0)
    model, _ = matched.study.load_model()
    rows = []
    for seed in (0, 1, 2):
        for arm in ('mean_step', 'posterior_step'):
            final_path = output / f'{arm}_seed{seed}/last.pt'
            result = matched.train_arm(model.decoder, data['splits'], arm, seed, settings, output,
                                       decoder_builder=build_decoder,
                                       loss_function=posterior_loss(seed) if arm == 'posterior_step' else matched.objective,
                                       final_checkpoint_path=final_path)
            assert final_path.exists()
            saved = torch.load(final_path, map_location='cpu', weights_only=False)
            assert saved['step'] == 1000
            rows.append(result)
    matched.study.save_json(output / 'results.json', {'selected_checkpoints': rows,
                                                     'comparison_uses': 'fixed last.pt, not selected best.pt'})
    print('Equal-step mechanism comparison checkpoints complete.', flush=True)


if __name__ == '__main__':
    main()
