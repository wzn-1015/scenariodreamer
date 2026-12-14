"""Train the corrected A + sigmoid(MLP(R))*A replacement on the matched split."""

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
from experiments.road_prior_vector.model import build_decoder

ARM = 'vehicle_residual_replace'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    output = HERE / ('smoke' if args.smoke else 'training')
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/road_prior_l2o_v3'
    manifest = json.loads((source / 'manifest.json').read_text())
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    data = torch.load(source / 'encoded_cache.pt', map_location='cpu', weights_only=False)
    assert signature == data['manifest_sha256']
    splits = data['splits']
    for split, samples in splits.items():
        assert [sample.filename for sample in samples] == manifest[split]
    previous = json.loads((ROOT / 'experiments/road_prior_geometry/training/protocol.json').read_text())
    assert previous['manifest_sha256'] == signature
    settings = argparse.Namespace(**previous['settings'])
    seeds = [0, 1, 2]
    if args.smoke:
        splits = {name: values[:8 if name == 'train' else 4] for name, values in splits.items()}
        settings.steps = settings.minimum_steps = settings.patience_steps = 2
        settings.eval_every = 1
        seeds = [0]
    protocol = {'arm': ARM, 'formula': 'A + sigmoid(MLP(R))*A; original L2A bypassed',
                'manifest_sha256': signature, 'settings': vars(settings), 'seeds': seeds,
                'sample_counts': {name: len(values) for name, values in splits.items()},
                'checkpoint_selection': 'validation reconstruction only', 'closed_loop': False}
    path = output / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    matched.study.save_json(path, protocol)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    matched.study.seed_all(0)
    model, _ = matched.study.load_model()
    base = model.decoder
    # Observe the actual input to O2O. A constant gate of 1/2 must yield 1.5*A.
    batch = Batch.from_data_list(splits['val'][:4]).cuda()
    decoder = build_decoder(base, ARM).cuda()
    block = decoder.decoder_transformer_blocks[0]
    observed = {}
    def capture_agents(module, inputs):
        observed['A'] = inputs[0].detach().clone()
    def capture_o2o(module, inputs):
        observed['residual'] = inputs[0].detach().clone()
    first = block.register_forward_pre_hook(capture_agents)
    second = block.a2a_transformer_layer.register_forward_pre_hook(capture_o2o)
    with torch.no_grad():
        block.road_gate.score[-1].weight.zero_()
        block.road_gate.score[-1].bias.zero_()
        matched.study.decode(decoder, batch, 'baseline')
        # The supported scene graphs associate every object with lane nodes.
        torch.testing.assert_close(observed['residual'], 1.5 * observed['A'])
    first.remove()
    second.remove()
    del decoder, batch
    baseline, rows = matched.evaluate(base, splits['test'], settings.batch_size)
    matched.study.write_csv(output / 'official_test_scenes.csv', rows)
    results = [matched.train_arm(base, splits, ARM, seed, settings, output) for seed in seeds]
    matched.study.save_json(output / 'results.json', {'official': baseline, 'trained_arms': results})
    print('Corrected vehicle-residual replacement training complete.', flush=True)


if __name__ == '__main__':
    main()
