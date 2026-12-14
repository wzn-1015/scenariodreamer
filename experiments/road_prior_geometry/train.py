"""Matched static-only geometry prior study with fixed, declared settings."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from experiments.road_prior_vector import train as matched
from experiments.road_prior_geometry.model import build_decoder, training_parameters, road_loss

ARMS = ('control', 'geometry', 'geometry_loss')


def objective(decoder, batch):
    output = matched.study.decode(decoder, batch, 'baseline')
    error = (output[0] - batch['agent'].x.float()).abs().mean(-1)
    classification = F.cross_entropy(output[1], batch['agent'].type.argmax(-1), reduction='none')
    original = matched.study.scene_mean(error + classification, batch['agent'].batch).mean()
    return original + road_loss(output[0], batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'experiments/road_prior_l2o_v3')
    parser.add_argument('--out', type=Path, default=HERE / 'training')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = argparse.Namespace(steps=4000, minimum_steps=1600, patience_steps=1600,
                                 eval_every=200, batch_size=4, backbone_lr=1e-5, gate_lr=1e-4)
    seeds = [0, 1, 2]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    manifest = json.loads((args.input / 'manifest.json').read_text())
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    data = torch.load(args.input / 'encoded_cache.pt', map_location='cpu', weights_only=False)
    assert signature == data['manifest_sha256']
    splits = data['splits']
    for split, samples in splits.items():
        assert [sample.filename for sample in samples] == manifest[split]
    if args.smoke:
        splits = {name: samples[:8 if name == 'train' else 4] for name, samples in splits.items()}
        settings.steps = settings.minimum_steps = settings.patience_steps = 2
        settings.eval_every = 1
        seeds = [0]
    protocol = {'settings': vars(settings), 'seeds': seeds, 'arms': list(ARMS),
                'manifest_sha256': signature, 'counts': {k: len(v) for k, v in splits.items()},
                'geometry': 'frozen official predictions; point-to-segment distance and directed tangent',
                'residual': 'retained L2A vehicle features plus zero-initialized per-channel residual',
                'road_loss': 'GT signed lateral offset and heading; weight 1.0; confident matches only',
                'checkpoint_selection': 'validation reconstruction only; never static test metrics',
                'closed_loop': False}
    protocol_path = args.out / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Incompatible existing experiment protocol')
    matched.study.save_json(protocol_path, protocol)
    model, _ = matched.study.load_model()
    base = model.decoder
    baseline, rows = matched.evaluate(base, splits['test'], settings.batch_size)
    matched.study.write_csv(args.out / 'official_test_scenes.csv', rows)
    sample = Batch.from_data_list(splits['val'][:4]).cuda()
    decoder = build_decoder(base, 'geometry').cuda()
    with torch.no_grad():
        original = matched.study.decode(base, sample, 'baseline')
        changed = matched.study.decode(decoder, sample, 'baseline')
        for left, right in zip(original, changed):
            if left is not None:
                torch.testing.assert_close(left, right, rtol=1e-5, atol=3e-5)
        associations = decoder.decoder_transformer_blocks[0].geometry
        assert torch.isfinite(associations[2]).all() and torch.isfinite(associations[3]).all()
    del decoder, sample
    results = []
    for seed in seeds:
        for arm in ARMS:
            result = matched.train_arm(base, splits, arm, seed, settings, args.out,
                                       decoder_builder=build_decoder,
                                       parameter_selector=training_parameters,
                                       loss_function=objective if arm == 'geometry_loss' else matched.objective)
            results.append(result)
    assert len({row['trainable_backbone'] for row in results}) == 1
    matched.study.save_json(args.out / 'results.json', {'official': baseline, 'trained_arms': results})
    print('All matched geometry training runs completed.', flush=True)


if __name__ == '__main__':
    main()
