"""Collect native CtRL-Sim emissions once for fresh development windows."""

import argparse
from pathlib import Path
import pickle
import time

import numpy as np
import torch

import audit


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--skip', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}')
        return
    begin = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    path = args.input / 'manifest.json'
    manifest = audit.load(path)
    start, stop, rank = (manifest[key] - manifest['first_frame'] for key in
                         ('evaluation_first_frame', 'ground_truth_last_frame', 'ranking_frame'))
    checkpoint = audit.ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    if audit.digest(checkpoint) != audit.MODEL_HASH:
        raise ValueError('Published checkpoint changed')
    selected = manifest['scenes'][args.skip:][:args.limit or None]
    protocol = {'manifest_sha256': audit.digest(path), 'checkpoint_sha256': audit.MODEL_HASH,
                'source_sha256': audit.digest(Path(__file__)),
                'scene_names': [row['scene'] for row in selected], 'closed_loop': False, 'confirmation': False}
    check = out / 'protocol.json'
    if check.exists() and audit.load(check) != protocol:
        raise ValueError('Changed protocol')
    if not check.exists():
        audit.save(check, protocol)
    with (audit.ROOT / 'metadata/k_disks_vocab_384_10Hz_seed42.pkl').open('rb') as handle:
        vocabulary = np.asarray(pickle.load(handle)['V'])
    model = audit.CtRLSim.load_from_checkpoint(str(checkpoint), map_location='cpu').cuda().eval().requires_grad_(False)
    model.decoder.causal_mask = model.decoder.causal_mask.cuda()
    for i, row in enumerate(selected):
        target = out / f'{row["scene"]}.npz'
        if target.exists():
            continue
        source = args.input / row['file']
        if audit.digest(source) != row['packed_sha256']:
            raise ValueError(f'Changed packed input: {source}')
        with np.load(source) as raw:
            inputs = audit.prepare(dict(raw), model, vocabulary, rank)
            ids = np.arange(2, len(raw['names']))
        logits = audit.predict(model, inputs, ids, stop)
        if not i:
            anchor = audit.predict(model, inputs, ids, rank+1)[-1]
            torch.testing.assert_close(logits[rank], anchor, atol=3e-4, rtol=2e-4)
        pending = target.with_suffix('.tmp.npz')
        np.savez_compressed(pending, full=logits.numpy(), labels=inputs[1][1, :stop], start=start, end=stop,
                            rank=rank, visible=inputs[0][1, :stop, -1])
        pending.replace(target)
        print(f'{i+1}/{len(selected)} {row["scene"]}', flush=True)
    audit.save(out / 'completion.json', {'scenes': len(selected), 'runtime_s': time.perf_counter()-begin,
                                        'peak_gpu_mib': torch.cuda.max_memory_allocated()/2**20})


if __name__ == '__main__':
    main()
