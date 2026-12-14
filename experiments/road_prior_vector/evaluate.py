"""Evaluate the trained vector decoders on 500 paired generation sources."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.road_prior_full_eval import run as reference
from experiments.road_prior_vector.model import build_decoder


ARMS = ('official', 'control', 'replace', 'retain')
POLICIES = ('idm', 'rl')
SEEDS = (0, 1, 2)
SCENE_COUNT = 500


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare(output, training):
    output.mkdir(parents=True, exist_ok=True)
    if not (training / 'results.json').is_file():
        raise ValueError('End-to-end evaluation requires the completed reconstruction training results')
    checkpoints = {arm: training / f'{arm}_seed0' / 'best.pt' for arm in ARMS[1:]}
    official = {
        'ae': ROOT / 'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt',
        'ldm': ROOT / 'checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt',
        'ctrl_sim': ROOT / 'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt',
        'gpu_drive_rl': ROOT / 'metadata/gpudrive_checkpoint/pretrained.pt',
    }
    protocol = {'cohort': SCENE_COUNT, 'policies': list(POLICIES), 'rollout_seeds': list(SEEDS),
                'trained_checkpoint_seed': 0,
                'scene_selection': 'new fixed cohort, screened only using the official decoder',
                'comparison': 'all arms share each latent draw, lane map and complete ego route',
                'closed_loop': {'steps': 91, 'dt': 0.1, 'agent_scale': 1.0, 'behaviour': 'official CtRL-Sim'},
                'checkpoints': {k: reference.sha(v) for k, v in checkpoints.items()},
                'official_weights': {k: reference.sha(v) for k, v in official.items()},
                'source_hashes': {p.name: reference.sha(p) for p in
                                  (Path(__file__), Path(reference.__file__), HERE / 'model.py')}}
    path = output / 'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError('The existing run uses a different protocol or checkpoint')
    reference.HERE = output
    reference.ARMS = dict.fromkeys(ARMS)
    reference.save('protocol.json', protocol)

    def decoders_for(model):
        base = model.autoencoder.model.decoder.cpu().eval().requires_grad_(False)
        decoders = {'official': base}
        for arm, path in checkpoints.items():
            decoder = build_decoder(base, arm)
            state = torch.load(path, map_location='cpu', weights_only=False)
            if state['mode'] != arm or state['seed'] != 0:
                raise RuntimeError(f'Mislabelled decoder checkpoint: {arm}')
            decoder.load_state_dict(state['decoder'], strict=True)
            decoders[arm] = decoder.eval().requires_grad_(False)
        return decoders

    reference.build_decoders = decoders_for


def report(output):
    data = read_json(output / 'static_metrics.json')
    scenes = [x['scene'] for x in read_json(output / 'scene_manifest.json')['sources']]
    if len(scenes) != SCENE_COUNT or len(set(scenes)) != SCENE_COUNT:
        raise ValueError('Wrong number of unique paired scene IDs')
    if (data['generated_per_arm'] != SCENE_COUNT or data['real_reference_count'] != SCENE_COUNT
        or set(data['arms']) != set(ARMS) or any(len(arm) != 15 for arm in data['arms'].values())):
        raise ValueError('Static counts, arms, or official metrics incomplete')
    rows = [read_json(p) for p in sorted((output / 'episodes').glob('*/*.json'))]
    by_key = {(row['scene'], row['arm'], row['policy'], row['seed']): row for row in rows}
    wanted = {(scene, arm, policy, seed) for scene in scenes for arm in ARMS for policy in POLICIES for seed in SEEDS}
    if set(by_key) != wanted or len(by_key) != len(rows):
        raise ValueError(f'Expected {len(wanted)} unique attempts; observed {len(by_key)}')
    metrics = reference.METRICS
    rng = np.random.default_rng(20261206)
    results = {}
    contrasts = {}
    for policy in POLICIES:
        values = {}
        results[policy] = {}
        for arm in ARMS:
            source_values = {}
            valid_attempts = 0
            for scene in scenes:
                repeats = [by_key[scene, arm, policy, seed] for seed in SEEDS]
                valid_attempts += sum(x['status'] == 'ok' for x in repeats)
                if all(x['status'] == 'ok' for x in repeats):
                    source_values[scene] = np.mean([[x[m] for m in metrics] for x in repeats], axis=0)
            values[arm] = source_values
            array = np.asarray(list(source_values.values()))
            results[policy][arm] = {'valid_attempts': valid_attempts,
                                    'failed_attempts': SCENE_COUNT * len(SEEDS) - valid_attempts,
                                    'complete_source_scenes': len(array),
                                    'metrics': intervals(array, metrics, rng)}
        for arm, comparator in (('replace', 'control'), ('retain', 'control'), ('retain', 'replace')):
            a, b = values[arm], values[comparator]
            ids = [scene for scene in scenes if scene in a and scene in b]
            delta = np.asarray([a[scene] - b[scene] for scene in ids])
            contrasts[f'{policy}:{arm}-{comparator}'] = {'paired_sources': len(ids), 'metrics': intervals(delta, metrics, rng)}
    reference.save('closed_loop_metrics.json', results)
    reference.save('paired_contrasts.json', contrasts)
    reference.save('completion.json', {'complete': True, 'episode_attempts': len(rows), 'static_metrics_per_arm': 15,
                                       'arms': list(ARMS), 'sources': SCENE_COUNT})
    print(f'Complete: {len(rows)} paired rollout attempts and 15 static metrics for each arm.', flush=True)


def intervals(data, metrics, rng):
    if not len(data):
        return {}
    return {key: {'mean': float(value), 'ci95': bounds} for key, value, bounds in
            zip(metrics, data.mean(axis=0), reference.bootstrap(data, rng))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=HERE / 'training')
    parser.add_argument('--out', type=Path, default=HERE / 'paired_eval')
    parser.add_argument('--stage', choices=('all', 'generate', 'static', 'closed_loop', 'report'), default='all')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    out = args.out.resolve()
    prepare(out, args.training)
    for stage, function in (('generate', reference.generate), ('static', reference.static),
                            ('closed_loop', reference.closed_loop), ('report', lambda: report(out))):
        if args.stage in ('all', stage):
            function()


if __name__ == '__main__':
    main()
