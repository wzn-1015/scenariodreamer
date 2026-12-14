"""Independent generated-latent pool for sample-aligned decoder experiments."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch_geometric.data import Batch

from experiments.road_prior_full_eval import run as reference
from utils.data_helpers import unnormalize_latents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    output = HERE / 'generated_calibration_pool'
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    ae = ROOT / 'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt'
    ldm = ROOT / 'checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt'
    protocol = {'samples': args.number, 'batch_size': args.batch_size,
                'cohort': 'calibration_pool_v1_20261223',
                'supervision': 'unpaired generation; teacher states are anchors, never ground truth',
                'filtering': 'retain all sampled scenes; no quality or route selection',
                'checkpoint_sha256': {'ae': reference.sha(ae), 'ldm': reference.sha(ldm)}}
    path = output / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    if (output / 'completion.json').exists():
        return
    cfg = reference.official.config(['dataset_name=waymo', 'model_name=ldm', 'ldm.model.num_l2l_blocks=3'])
    model = reference.official.load_inference_ldm(cfg)
    reference.seed(20261223)
    dataset, _ = model._initialize_pyg_dset('initial_scene', args.number, args.batch_size)
    files = []
    for index, start in enumerate(range(0, args.number, args.batch_size)):
        target = output / f'{index:04d}.pt'
        if target.exists():
            files.append(target.name)
            continue
        reference.seed(reference.derived('calibration_pool_v1_20261223', str(index)))
        batch = Batch.from_data_list(dataset[start:min(start + args.batch_size, args.number)]).cuda()
        with torch.no_grad():
            a, l = model.diff_model(batch, mode='initial_scene')
            ds = model.cfg_dataset
            a, l = unnormalize_latents(a, l, ds.agent_latents_mean, ds.agent_latents_std,
                                      ds.lane_latents_mean, ds.lane_latents_std)
            teacher = model.autoencoder.model.decoder(a, l, *reference.get_edge_indices(batch))
        assert torch.isfinite(a).all() and torch.isfinite(l).all()
        assert torch.isfinite(teacher[0]).all() and torch.isfinite(teacher[3]).all()
        batch = batch.cpu()
        batch['agent'].z, batch['lane'].z = a.cpu(), l.cpu()
        record = {'batch': batch, 'teacher_agent_states': teacher[0].cpu(),
                  'teacher_agent_logits': teacher[1].cpu(), 'teacher_lane_states': teacher[3].cpu(),
                  'source_start': start, 'source_count': min(args.batch_size, args.number - start),
                  'split': 'validation' if index % 8 == 7 else 'training'}
        temporary = target.with_suffix('.tmp')
        torch.save(record, temporary)
        temporary.replace(target)
        files.append(target.name)
        print(f'Calibration pool {min(start + args.batch_size, args.number)}/{args.number}', flush=True)
    records = [torch.load(output / name, map_location='cpu', weights_only=False) for name in files]
    assert sum(record['source_count'] for record in records) == args.number
    manifest = {'files': files, 'samples': args.number,
                'training_samples': sum(record['source_count'] for record in records if record['split'] == 'training'),
                'validation_samples': sum(record['source_count'] for record in records if record['split'] == 'validation'),
                'sha256': {name: reference.sha(output / name) for name in files}}
    (output / 'completion.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Independent generated calibration pool complete.', flush=True)


if __name__ == '__main__':
    main()
