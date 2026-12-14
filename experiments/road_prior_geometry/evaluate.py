"""Static generation evaluation for three seeds, without closed-loop jobs."""

import json
import inspect
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.road_prior_full_eval import run as reference
from experiments.road_prior_geometry.model import build_decoder

ARMS = ('official', 'control', 'geometry', 'geometry_loss')


def main(directory=HERE, arms=ARMS, decoder_builder=build_decoder, latent_cache=None,
         checkpoint_paths=None, state_modes=None):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    training = directory / 'training'
    if checkpoint_paths is None:
        assert (training / 'results.json').is_file()
    original_derived = reference.derived
    reference.derived = lambda stage, key, run_seed=0: original_derived('geometry_20261211_' + stage, key, run_seed)
    for seed in (0, 1, 2):
        output = directory / f'static_seed{seed}'
        output.mkdir(exist_ok=True)
        reference.HERE = output
        reference.ARMS = dict.fromkeys(arms)
        checkpoints = {arm: (checkpoint_paths[seed][arm] if checkpoint_paths is not None else
                             training / f'{arm}_seed{seed}/best.pt') for arm in arms[1:]}
        protocol = {'seed': seed, 'sources': 500, 'arms': list(arms), 'closed_loop': False,
                    'cohort': 'geometry_20261211, common latent draws across all training seeds',
                    'latent_cache': 'same diffusion seed and exact graph-edge checks; shared across training seeds',
                    'weights': {arm: reference.sha(path) for arm, path in checkpoints.items()},
                    'sources_sha': {p.name: reference.sha(p) for p in
                                    (Path(__file__), Path(inspect.getfile(decoder_builder)))}}
        if state_modes is not None:
            protocol['checkpoint_modes'] = state_modes
        if (output / 'protocol.json').exists():
            assert json.loads((output / 'protocol.json').read_text()) == protocol
        reference.save('protocol.json', protocol)

        def decoders_for(model):
            diffusion_forward = model.diff_model.forward
            cache_directory = latent_cache if latent_cache is not None else directory / 'latent_cache'
            cache_directory.mkdir(exist_ok=True)

            def cached_forward(batch, mode):
                cache_path = cache_directory / f'{torch.initial_seed()}.pt'
                edges = [edge.cpu() for edge in reference.get_edge_indices(batch)]
                if cache_path.exists():
                    cached = torch.load(cache_path, map_location='cpu', weights_only=False)
                    for left, right in zip(edges, cached['edges']):
                        assert torch.equal(left, right), 'Latent cache graph mismatch'
                    assert cached['mode'] == mode
                    device = next(model.diff_model.parameters()).device
                    return cached['a'].to(device), cached['l'].to(device)
                a, l = diffusion_forward(batch, mode=mode)
                temporary = cache_path.with_suffix('.tmp')
                torch.save({'a': a.cpu(), 'l': l.cpu(), 'edges': edges, 'mode': mode}, temporary)
                temporary.replace(cache_path)
                return a, l

            model.diff_model.forward = cached_forward
            base = model.autoencoder.model.decoder.cpu().eval().requires_grad_(False)
            decoders = {'official': base}
            for arm, path in checkpoints.items():
                state = torch.load(path, map_location='cpu', weights_only=False)
                expected_mode = state_modes[arm] if state_modes is not None else arm
                assert state['mode'] == expected_mode and state['seed'] == seed
                decoder = decoder_builder(base, arm)
                decoder.load_state_dict(state['decoder'], strict=True)
                decoders[arm] = decoder.eval().requires_grad_(False)
            return decoders

        reference.build_decoders = decoders_for
        reference.generate()
        manifest = json.loads((output / 'scene_manifest.json').read_text())
        assert len({item['scene'] for item in manifest['sources']}) == 500
        if (output / 'static_metrics.json').exists():
            continue
        files = list(dict.fromkeys(reference.read(ROOT / 'metadata/waymo_eval_set.pkl')['files']))
        diagnostic = set(np.random.default_rng(20261206).choice(files, 500, replace=False).tolist())
        eligible = [name for name in files if name not in diagnostic]
        names = np.random.default_rng(20261211).choice(eligible, 500, replace=False).tolist()
        reference.save('reference_manifest.json', names)
        real = [reference.mh.convert_data_to_unified_format(reference.read(
            ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt') for name in names]
        samples = {arm: [] for arm in arms}
        for _, group, _ in reference.source_scenes():
            for arm, raw in group.items():
                samples[arm].append(reference.mh.convert_data_to_unified_format(raw, 'waymo'))
        road_metrics = {}
        road_scene_totals = {}
        for arm in arms:
            distances = []
            for sample in samples[arm]:
                points = np.asarray(sample['vehicles'])[:, :2]
                lanes = np.asarray(sample['lanes'])
                start = lanes[:, :-1].reshape(-1, 2)
                delta = (lanes[:, 1:] - lanes[:, :-1]).reshape(-1, 2)
                relative = points[:, None] - start[None]
                fraction = np.clip((relative * delta).sum(-1) / np.maximum((delta ** 2).sum(-1), 1e-10), 0, 1)
                distances.append(np.linalg.norm(relative - fraction[..., None] * delta, axis=-1).min(-1))
            combined = np.concatenate(distances)
            road_scene_totals[arm] = [[float(values.sum()), len(values), int((values > 1.5).sum())]
                                     for values in distances]
            road_metrics[arm] = {'vehicle_centerline_distance_m': float(combined.mean()),
                                 'vehicle_centerline_over_1_5m_percent': float((combined > 1.5).mean() * 100)}
        reference.save('supplementary_road_metrics.json', road_metrics)
        reference.save('road_scene_totals.json', road_scene_totals)
        results = {}
        for arm in arms:
            partial = output / 'static' / f'{arm}.json'
            if partial.exists():
                results[arm] = json.loads(partial.read_text())
            else:
                results[arm] = {**reference.mh.compute_lane_metrics(samples[arm], real),
                                **reference.mh.compute_agent_metrics(samples[arm], real)}
                reference.save(f'static/{arm}.json', results[arm])
            assert len(results[arm]) == 15
        reference.save('static_metrics.json', {'generated_per_arm': 500, 'real_reference_count': 500,
                                              'arms': results})
    print('Static evaluation finished for all three training seeds.', flush=True)


if __name__ == '__main__':
    main()
