"""Train matched vector road gates on the frozen v3 reconstruction split."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from experiments.road_prior_l2o_v2 import study
from experiments.road_prior_vector.model import build_decoder, training_parameters


ARMS = ('control', 'replace', 'retain')


def atomic_save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def evaluate(decoder, samples, batch_size):
    return study.evaluate(decoder, samples, 'baseline', batch_size)


def objective(decoder, batch):
    out = study.decode(decoder, batch, 'baseline')
    which = batch['agent'].batch
    l1 = (out[0] - batch['agent'].x.float()).abs().mean(-1)
    ce = F.cross_entropy(out[1], batch['agent'].type.argmax(-1), reduction='none')
    return study.scene_mean(l1 + ce, which).mean()


def frozen_hash(decoder):
    return study.frozen_digest(decoder)


def train_arm(base, splits, arm, seed, args, output, *,
              decoder_builder=build_decoder, parameter_selector=training_parameters,
              loss_function=objective, final_checkpoint_path=None):
    folder = output / f'{arm}_seed{seed}'
    folder.mkdir(exist_ok=True)
    summary_path = folder / 'summary.json'
    if summary_path.is_file():
        if not (folder / 'best.pt').is_file() or not (folder / 'test_scenes.csv').is_file():
            raise RuntimeError(f'Incomplete saved arm: {folder.name}')
        return json.loads(summary_path.read_text(encoding='utf-8'))

    study.seed_all(seed)
    decoder = decoder_builder(base, arm).cuda()
    backbone, added = parameter_selector(decoder)
    frozen_before = frozen_hash(decoder)
    groups = [{'params': backbone, 'lr': args.backbone_lr}]
    if added:
        groups.append({'params': added, 'lr': args.gate_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    order_rng = random.Random(10000 + seed)
    order = []
    history = []
    latest = folder / 'resume.pt'
    def candidate_path(step):
        return folder / f'candidate-{step:05d}.pt'
    last_improvement = 0
    best_step = 0
    next_step = 1
    if latest.exists():
        resume = torch.load(latest, map_location='cpu', weights_only=False)
        decoder.load_state_dict(resume['decoder'])
        optimizer.load_state_dict(resume['optimizer'])
        order = resume['order']
        order_rng.setstate(resume['order_rng'])
        torch.set_rng_state(resume['torch_rng'])
        torch.cuda.set_rng_state_all(resume['cuda_rng'])
        history = resume['history']
        best_step, best_val = resume['best_step'], resume['best_val']
        next_step = resume['step'] + 1
        last_improvement = resume['last_improvement']
    else:
        best_val, _ = evaluate(decoder, splits['val'], args.batch_size)
        atomic_save({'decoder': decoder.state_dict(), 'mode': arm, 'seed': seed}, candidate_path(0))

    actual_steps = next_step - 1
    stopped = actual_steps >= args.minimum_steps and actual_steps - last_improvement >= args.patience_steps
    for step in range(next_step, next_step if stopped else args.steps + 1):
        if len(order) < args.batch_size:
            order.extend(order_rng.sample(range(len(splits['train'])), len(splits['train'])))
        indices, order = order[:args.batch_size], order[args.batch_size:]
        batch = Batch.from_data_list([splits['train'][i] for i in indices]).cuda()
        decoder.train()
        for group, rate in zip(optimizer.param_groups, (args.backbone_lr, args.gate_lr)):
            group['lr'] = rate * min(1.0, step / 100)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(decoder, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss in {arm}, seed {seed}, step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone + added, 10)
        optimizer.step()
        actual_steps = step
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val, _ = evaluate(decoder, splits['val'], args.batch_size)
            previous_best = best_step
            if val['selection_loss'] < best_val['selection_loss']:
                if val['selection_loss'] < best_val['selection_loss'] * 0.999:
                    last_improvement = step
                best_val, best_step = val, step
                atomic_save({'decoder': decoder.state_dict(), 'mode': arm, 'seed': seed}, candidate_path(step))
            history.append({'step': step, 'loss': float(loss.detach()), 'validation': val})
            atomic_save({'decoder': decoder.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                         'order': order, 'order_rng': order_rng.getstate(), 'torch_rng': torch.get_rng_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all(), 'history': history, 'best_val': best_val,
                         'best_step': best_step, 'last_improvement': last_improvement}, latest)
            if previous_best != best_step:
                candidate_path(previous_best).unlink(missing_ok=True)
            study.save_json(output / 'progress.json', {'stage': 'train', 'arm': arm, 'seed': seed,
                           'step': step, 'total_steps': args.steps, 'best_step': best_step})
            print(f'{arm} seed={seed} step={step}/{args.steps} val={val["selection_loss"]:.6f}', flush=True)
            if step >= args.minimum_steps and step - last_improvement >= args.patience_steps:
                break

    if frozen_hash(decoder) != frozen_before:
        raise RuntimeError(f'Frozen weights changed in {folder.name}')
    if final_checkpoint_path is not None:
        atomic_save({'decoder': decoder.state_dict(), 'mode': arm, 'seed': seed,
                     'step': actual_steps}, final_checkpoint_path)
    best = torch.load(candidate_path(best_step), map_location='cpu', weights_only=False)
    decoder.load_state_dict(best['decoder'])
    validation, _ = evaluate(decoder, splits['val'], args.batch_size)
    test, rows = evaluate(decoder, splits['test'], args.batch_size)
    study.write_csv(folder / 'test_scenes.csv', rows)
    study.save_json(folder / 'history.json', history)
    result = {'arm': arm, 'seed': seed, 'steps': actual_steps, 'best_step': best_step,
              'validation': validation, 'test': test, 'trainable_backbone': sum(p.numel() for p in backbone),
              'trainable_gate': sum(p.numel() for p in added)}
    atomic_save(best, folder / 'best.pt')
    study.save_json(summary_path, result)
    latest.unlink(missing_ok=True)
    candidate_path(best_step).unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'experiments/road_prior_l2o_v3')
    parser.add_argument('--out', type=Path, default=HERE / 'training')
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--minimum-steps', type=int, default=1600)
    parser.add_argument('--patience-steps', type=int, default=1600)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--backbone-lr', type=float, default=1e-5)
    parser.add_argument('--gate-lr', type=float, default=1e-4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--arms', nargs='+', default=list(ARMS),
                        choices=('control', 'replace', 'vehicle_residual_replace', 'retain'),
                        help='replace preserves the archived R residual; vehicle_residual_replace uses A + gate*A')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    study.seed_all(0)

    manifest = json.loads((args.input / 'manifest.json').read_text(encoding='utf-8'))
    calculated = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    data = torch.load(args.input / 'encoded_cache.pt', map_location='cpu', weights_only=False)
    if calculated != data['manifest_sha256']:
        raise RuntimeError('Encoded cache does not match the frozen v3 manifest')
    splits = data['splits']
    for split in ('train', 'val', 'test'):
        if [sample.filename for sample in splits[split]] != manifest[split]:
            raise RuntimeError(f'Encoded cache is out of order or incomplete for {split}')
    if args.smoke:
        splits = {label: samples[:8 if label == 'train' else 4] for label, samples in splits.items()}
        args.steps, args.minimum_steps, args.patience_steps, args.eval_every, args.seeds = 2, 2, 2, 1, [0]
    protocol = {**{k: v for k, v in vars(args).items() if k not in ('input', 'out', 'arms')},
                'split_manifest_sha256': calculated, 'sample_counts': {k: len(v) for k, v in splits.items()},
                'replacement': 'R + sigmoid(MLP(R))*A; no L2A',
                'retained': 'U + gamma*sigmoid(MLP(R))*U; gamma starts at zero',
                'common_backbone_adaptation': 'O2O and agent state/type heads; L2L and original L2A frozen',
                'checkpoint_selection': 'validation only; all three seeds reported'}
    if args.arms != list(ARMS):
        protocol['arms'] = args.arms
        protocol['vehicle_residual_replacement'] = 'A + sigmoid(MLP(R))*A; no L2A'
    p = args.out / 'protocol.json'
    if p.exists() and json.loads(p.read_text(encoding='utf-8')) != protocol:
        raise RuntimeError('Output directory already contains a different training protocol')
    study.save_json(p, protocol)

    model, _ = study.load_model()
    base = model.decoder
    baseline, rows = evaluate(base, splits['test'], args.batch_size)
    study.write_csv(args.out / 'official_test_scenes.csv', rows)
    sample = Batch.from_data_list(splits['val'][:args.batch_size]).cuda()
    with torch.no_grad():
        reference = study.decode(base, sample, 'baseline')
        identity = build_decoder(base, 'retain').cuda()
        actual = study.decode(identity, sample, 'baseline')
        for a, b in zip(reference, actual):
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-5)
    del identity, sample
    result = [train_arm(base, splits, arm, seed, args, args.out) for seed in args.seeds for arm in args.arms]
    if len({r['trainable_backbone'] for r in result}) != 1:
        raise RuntimeError('Backbone adaptation budgets do not match')
    study.save_json(args.out / 'results.json', {'official': baseline, 'trained_arms': result})
    print(f'Completed {len(result)} matched training runs.', flush=True)


if __name__ == '__main__':
    main()
