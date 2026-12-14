"""Evaluation only: existing decoder checkpoints, shared EMA draws and routes.

No training or changes to official modules. Durable inputs and episode records
permit exact resumption. Completion requires all prescribed episodes, including
explicit construction failures, rather than silently dropping failed scenes.
"""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/road_prior_l2o_v3'))
for key in ('PROJECT_ROOT', 'SCRATCH_ROOT', 'DATASET_ROOT'):
    os.environ[key] = ROOT.as_posix()
os.environ.update(PYTHONUTF8='1', MPLBACKEND='Agg', WANDB_MODE='disabled')
import numpy as np
import torch
from torch_geometric.data import Batch
from experiments.rule_conflict_placement import baseline_loading as official
from experiments.rule_conflict_placement.timing_only import sim_input, add_rl_map, minimum_ttc
from utils.sim_env_helpers import check_scene_validity, sample_route
from utils import metrics_helpers as mh
from utils.data_container import get_edge_indices
from utils.data_helpers import unnormalize_latents, unnormalize_scene, convert_batch_to_scenarios
from utils.sim_helpers import ego_collided


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v3 = module('road_prior_eval_v3', 'experiments/road_prior_l2o_v3/run.py')
v1 = module('road_prior_eval_v1', 'experiments/road_prior_l2o/study.py')
ARMS = {
    'official': None,
    'replace_v1': 'road_prior_l2o/prior_seed0/best.pt',
    'replace_v2': 'road_prior_l2o_v2/prior_seed0/best.pt',
    'placement_control': 'road_prior_l2o_placement/control_seed1/best.pt',
    'placement_constant': 'road_prior_l2o_placement/constant_seed1/best.pt',
    'placement_learned': 'road_prior_l2o_placement/learned_seed1/best.pt',
    'v3_control': 'road_prior_l2o_v3/control_seed0/best.pt',
    'v3_constant': 'road_prior_l2o_v3/constant_seed0/best.pt',
    'v3_learned': 'road_prior_l2o_v3/learned_seed0/best.pt',
}
METRICS = ['collision', 'official_collision', 'off_route', 'completed', 'progress',
           'ttc_lt_3', 'background_collision', 'background_offroad']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(name, data):
    p = HERE / name
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(p)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def read(path):
    with Path(path).open('rb') as f:
        return pickle.load(f)


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def derived(stage, key, run_seed=0):
    return int.from_bytes(hashlib.sha256(f'road_prior_full_eval_v1|20261206|{stage}|{key}|{run_seed}'.encode()).digest()[:4], 'little')


def protected():
    paths = [p for directory in ('models', 'nn_modules') for p in (ROOT / directory).rglob('*.py')]
    paths += [ROOT / 'experiments/rule_conflict_placement/plan.json',
              ROOT / 'experiments/rule_conflict_placement/clarification_resolution.json']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def protocol():
    inputs = {arm: {'path': 'experiments/' + p, 'sha256': sha(ROOT / 'experiments' / p)}
              for arm, p in ARMS.items() if p}
    cfg = official.config(['dataset_name=waymo', 'model_name=ldm', 'ldm.model.num_l2l_blocks=3'])
    from omegaconf import OmegaConf
    scientific = {
        'id': 'road_prior_full_eval_v1', 'evaluation_only': True,
        'paired_scene_count': 500, 'generation_seed': 20261206, 'batch_size': 4,
        'max_candidate_scenes': 10000, 'closed_loop_seeds': [0, 1, 2],
        'policies': ['idm', 'rl'], 'horizon_steps': 91, 'dt': 0.1,
        'arms': inputs, 'official_arm': 'published AE decoder; official LDM-Large EMA',
        'checkpoint_choice': 'Existing validation-selected seed0 checkpoint for v1/v2/v3, seed1 for placement; no retraining or new checkpoint selection.',
        'cohort': 'First 500 candidate scenes with official nonempty lane graph, official map check, and seeded sample_route success. Eligibility uses only the official arm; all paired arms use its exact full route, resampled at 1m with endpoint retained. No risk or cross-arm success selection; failures retained.',
        'ego': 'Each decoder retains its own generated initial ego state/type. No external ego restoration, cleanup, vehicle removal, or risk filtering.',
        'background': 'Original CtRL-Sim checkpoint, all agent types, agent_scale=1, published configuration with tilt=10 and action_temperature=1.',
        'static': 'Unmodified official compute_lane_metrics and compute_agent_metrics: all 8 lane +7 vehicle metrics. Exactly 500 real reference scenes from metadata/waymo_eval_set.pkl, no replacement, reference seed20261206. Static collision_rate means initially overlapping vehicles, not rollout collisions.',
        'closed_loop': 'Any ego contact over observed episode (independent official ego_collided at each step, includes initialization); simulator terminal collision separately; off_route, completed, progress; episode min constant-velocity swept OBB TTC and TTC<3 proportion; original CtRL background collision/offroad metrics. No claim of at-fault collision or paper Table4 reproduction.',
        'failure_handling': 'All 500 source IDs retained. Nonfinite/nonpositive geometry, non-vehicle ego, route/input errors and runtime exceptions explicitly counted. Report all-cohort failure rate; outcome rates on valid episodes with denominator. Paired contrasts use pairwise-complete source clusters and disclose N.',
        'uncertainty': '10000 paired scene-cluster bootstrap draws, seeds averaged within each source and policy; ordinary 95% intervals. No significance claim covering checkpoint training seed variability. Static metrics are official point estimates; no static-JSD bootstrap claimed.',
        'budget_scope': 'Separate authorized road-prior evaluation; does not run or modify the frozen rule-conflict experiment. 9 arms x500 x2 policies x3 rollout seeds=27000 episode attempts.',
        'protected_sha256': protected(), 'runner_sha256': sha(__file__),
        'sim_config': OmegaConf.to_container(cfg.sim, resolve=True),
        'official_weights': {n: sha(ROOT / p) for n, p in {
            'AE': 'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt',
            'LDM': 'checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt',
            'CtRL': cfg.sim.behaviour_model.model_path,
            'RL': str(Path(cfg.sim.rl_model_path) / (cfg.sim.rl_model_name + '.pt'))}.items()},
    }
    p = HERE / 'protocol.json'
    if p.exists():
        old = json.loads(p.read_text(encoding='utf-8'))
        if scientific != old:
            raise RuntimeError('Evaluation protocol or input/source fingerprints changed; refusing mixed resumption.')
    else:
        save('protocol.json', scientific)
    return scientific


def build_decoders(model):
    base = model.autoencoder.model.decoder
    decoders = {'official': base.to('cpu').requires_grad_(False)}
    for arm, path in ARMS.items():
        if arm == 'official':
            continue
        if arm == 'replace_v1':
            decoder = v1.build_decoder(base, 'prior', 0)
        elif arm == 'replace_v2':
            decoder = v3.util.build_decoder(base, 'prior', 0)
        else:
            mode = 'control' if arm.endswith('control') else ('constant' if arm.endswith('constant') else 'learned')
            decoder = v3.build(base, mode, 1 if arm.startswith('placement') else 0)
        state = torch.load(str(ROOT / 'experiments' / path), map_location='cpu', weights_only=False)['decoder']
        decoder.load_state_dict(state, strict=True)
        decoders[arm] = decoder.to('cpu').eval().requires_grad_(False)
    base.eval()
    # The earlier v1/v2 control selected step zero: verify every state tensor
    # before representing these mathematically identical controls by official.
    deduplicated = {}
    for folder in ('road_prior_l2o', 'road_prior_l2o_v2'):
        p = ROOT / 'experiments' / folder / 'control_seed0/best.pt'
        control = torch.load(str(p), map_location='cpu', weights_only=False)['decoder']
        reference = base.state_dict()
        same = reference.keys() == control.keys() and all(torch.equal(reference[k], control[k]) for k in reference)
        if not same:
            raise RuntimeError(f'{folder} control differs; cannot deduplicate evaluation.')
        deduplicated[folder] = {'checkpoint': str(p.relative_to(ROOT)), 'sha256': sha(p), 'all_state_tensors_equal_official': True}
    lane_terms = ('lane_mlp', 'l2l_transformer_layer', 'downsample_lane_emb', 'update_edge_embeddings', 'pred_lane_states', 'pred_lane_conn')
    for arm, decoder in decoders.items():
        state = decoder.state_dict()
        for name, tensor in base.state_dict().items():
            if any(t in name for t in lane_terms):
                assert torch.equal(tensor, state[name]), (arm, name)
    save('decoder_audit.json', {'deduplicated_controls': deduplicated, 'lane_weights_identical': True})
    return decoders


def decode(model, decoder, batch, a, l, index):
    batch = batch.clone()
    for block in decoder.decoder_transformer_blocks:
        if hasattr(block, 'context'):
            block.context = (batch['lane'].batch, batch['agent'].batch)
    states, _, types, lanes, _, _, _, edges = decoder(a, l, *get_edge_indices(batch))
    ds = model.cfg_dataset
    states, lanes = unnormalize_scene(states, lanes, fov=ds.fov, min_speed=ds.min_speed,
        max_speed=ds.max_speed, min_length=ds.min_length, max_length=ds.max_length,
        min_width=ds.min_width, max_width=ds.max_width, min_lane_x=ds.min_lane_x,
        max_lane_x=ds.max_lane_x, min_lane_y=ds.min_lane_y, max_lane_y=ds.max_lane_y)
    if not torch.isfinite(states).all() or not torch.isfinite(lanes).all():
        raise ValueError('Nonfinite decoded state: static metrics cannot be validly computed.')
    batch['agent'].x, batch['lane'].x = states, lanes
    batch['agent'].type = torch.nn.functional.one_hot(types, num_classes=ds.num_agent_types)
    batch['lane', 'to', 'lane'].type = edges
    return convert_batch_to_scenarios(batch, batch.batch_size, index, cache_dir=None)


@torch.no_grad()
def generate():
    folder = HERE / 'paired_batches'
    folder.mkdir(exist_ok=True)
    if (HERE / 'scene_manifest.json').exists():
        return
    cfg = official.config(['dataset_name=waymo', 'model_name=ldm', 'ldm.model.num_l2l_blocks=3'])
    model = official.load_inference_ldm(cfg)
    decoders = build_decoders(model)
    seed(20261206)
    dataset, _ = model._initialize_pyg_dset('initial_scene', 10000, 4)
    accepted, rejected = [], []
    start_time = time.monotonic()
    for index, start in enumerate(range(0, 10000, 4)):
        path = folder / f'{index:04d}.pkl'
        if path.exists():
            record = read(path)
        else:
            seed(derived('diffusion', str(index)))
            batch = Batch.from_data_list(dataset[start:start+4]).to('cuda')
            a, l = model.diff_model(batch, mode='initial_scene')
            ds = model.cfg_dataset
            a, l = unnormalize_latents(a, l, ds.agent_latents_mean, ds.agent_latents_std, ds.lane_latents_mean, ds.lane_latents_std)
            batch, a, l = batch.cpu(), a.cpu(), l.cpu()
            outputs = {arm: decode(model, decoder, batch, a, l, index) for arm, decoder in decoders.items()}
            good, bad, routes = [], [], {}
            for key, raw in outputs['official'].items():
                try:
                    unified = mh.convert_data_to_unified_format(raw, 'waymo')
                    if not len(unified['G']) or not check_scene_validity(raw, 'waymo'):
                        raise ValueError('official_map_check')
                    seed(derived('route', key))
                    route, found = sample_route(raw, 'waymo')
                    if not found or len(route) < 2 or not np.isfinite(route).all():
                        raise ValueError('route_sampling')
                    routes[key] = route
                    good.append(key)
                except (ValueError, AssertionError, IndexError) as exc:
                    bad.append({'scene': key, 'reason': str(exc)})
                for arm in ARMS:
                    np.testing.assert_array_equal(raw['road_points'], outputs[arm][key]['road_points'])
                    np.testing.assert_array_equal(raw['road_connection_types'], outputs[arm][key]['road_connection_types'])
            record = {'arms': outputs, 'eligible': good, 'rejected': bad, 'routes': routes}
            dump(path, record)
        accepted.extend({'scene': key, 'batch': path.name} for key in record['eligible'])
        rejected.extend(record['rejected'])
        status = {'stage': 'generation', 'eligible_sources': min(500, len(accepted)),
                  'candidate_scenes': start+4, 'target': 500, 'elapsed_seconds': time.monotonic()-start_time}
        save('progress.json', status)
        print(json.dumps(status), flush=True)
        if len(accepted) >= 500:
            save('scene_manifest.json', {'sources': accepted[:500], 'rejected_candidates': rejected,
                'candidate_scenes_generated': start+4, 'trailing_eligible_unused': len(accepted)-500})
            break
    else:
        raise RuntimeError('10000 candidate limit reached without 500 map/route-eligible scenes.')
    del model, decoders, dataset
    gc.collect()
    torch.cuda.empty_cache()


def source_scenes():
    manifest = json.loads((HERE / 'scene_manifest.json').read_text(encoding='utf-8'))
    previous, batch = None, None
    for item in manifest['sources']:
        if previous != item['batch']:
            previous = item['batch']
            batch = read(HERE / 'paired_batches' / previous)
        key = item['scene']
        yield key, {arm: batch['arms'][arm][key] for arm in ARMS}, batch['routes'][key]


def static():
    if (HERE / 'static_metrics.json').exists():
        return
    files = list(dict.fromkeys(read(ROOT / 'metadata/waymo_eval_set.pkl')['files']))
    names = np.random.default_rng(20261206).choice(files, 500, replace=False).tolist()
    references = [mh.convert_data_to_unified_format(read(ROOT / 'scenario_dreamer_ae_preprocess_waymo/test' / name), 'waymo_gt') for name in names]
    save('reference_manifest.json', names)
    samples = {arm: [] for arm in ARMS}
    for key, group, route in source_scenes():
        for arm, raw in group.items():
            converted = mh.convert_data_to_unified_format(raw, 'waymo')
            assert len(converted['G']) > 0, (key, arm)
            samples[arm].append(converted)
    results = {}
    for arm in ARMS:
        partial = HERE / 'static' / f'{arm}.json'
        if partial.exists():
            results[arm] = json.loads(partial.read_text(encoding='utf-8'))
        else:
            result = {**mh.compute_lane_metrics(samples[arm], references), **mh.compute_agent_metrics(samples[arm], references)}
            save(f'static/{arm}.json', result)
            results[arm] = result
        save('progress.json', {'stage': 'static', 'completed_arms': len(results), 'total_arms': len(ARMS)})
        print('Static arm complete:', arm, flush=True)
    save('static_metrics.json', {'generated_per_arm': 500, 'real_reference_count': 500, 'arms': results})


def input_for(raw, route):
    a = np.asarray(raw['agent_states'])
    if not np.isfinite(a).all() or (a[:,5:7] <= 0).any():
        raise ValueError('nonfinite_or_nonpositive_state_geometry')
    if raw['agent_types'][0].argmax() != 0:
        raise ValueError('generated_ego_not_vehicle')
    data = sim_input(raw, route)
    if len(data['route']) < 2:
        raise ValueError('route_too_short')
    add_rl_map(data)
    return data


def current_raw(env):
    bg = np.asarray(env.data_dict['agent'][-1])[env.agent_active]
    all_states = np.concatenate((np.asarray(env.ego_state)[None], bg), axis=0)
    valid = all_states[:,-1] == 1
    valid[0] = True
    s = all_states[valid]
    a = np.column_stack((s[:,:2], np.linalg.norm(s[:,2:4],axis=1), np.cos(s[:,4]), np.sin(s[:,4]), s[:,5:7]))
    return {'agent_states': a}


@torch.no_grad()
def closed_loop():
    from simulator import Simulator
    from policies.idm_policy import IDMPolicy
    from policies.rl_policy import RLPolicy
    class InputSimulator(Simulator):
        def load_initial_scene(self, index):
            return copy.deepcopy(self.evaluation_input)
    cfg = official.config(['sim.policy=idm', 'sim.mode=scenario_dreamer', 'sim.verbose=False',
                           'sim.steps=91', 'sim.dt=0.1', 'sim.agent_scale=1.0', 'sim.simulate_vehicles_only=False'])
    cfg.sim.dataset_path = HERE.as_posix()
    torch.set_float32_matmul_precision('highest')
    env = InputSimulator(cfg)
    total = 500 * len(ARMS) * 2 * 3
    done = len(list((HERE / 'episodes').glob('*/*.json'))) if (HERE / 'episodes').exists() else 0
    started = time.monotonic()
    for policy in ('idm', 'rl'):
        cfg.sim.policy = policy
        planner = RLPolicy(cfg.sim) if policy == 'rl' else IDMPolicy(cfg, env)
        for key, group, route in source_scenes():
            prepared = {}
            for arm, raw in group.items():
                try:
                    prepared[arm] = input_for(raw, route)
                except Exception as exc:
                    prepared[arm] = {'failure': str(exc), 'exception_type': type(exc).__name__}
            for run_seed in (0, 1, 2):
                for arm in ARMS:
                    name = f'episodes/{policy}/{key}__{arm}__{run_seed}.json'
                    if (HERE / name).exists():
                        continue
                    record = {'scene': key, 'arm': arm, 'policy': policy, 'seed': run_seed}
                    start = time.monotonic()
                    try:
                        if 'failure' in prepared[arm]:
                            raise ValueError(prepared[arm]['failure'])
                        env.evaluation_input = prepared[arm]
                        seed(derived('rollout', key, run_seed))
                        obs = env.reset(0)
                        if hasattr(planner, 'reset'):
                            planner.reset(obs)
                        min_ttc = minimum_ttc(current_raw(env))
                        any_collision = min_ttc == 0
                        for step in range(91):
                            obs, terminal, info = env.step(planner.act(obs))
                            states = np.asarray(env.data_dict['agent'][-1])[env.agent_active]
                            # Observe independently: official terminal info clears a
                            # simultaneous contact when route completion is true.
                            any_collision |= bool(ego_collided(env.ego_state.copy(), states.copy(), agent_scale=1.0))
                            min_ttc = min(min_ttc, minimum_ttc(current_raw(env)))
                            if terminal:
                                break
                        if not terminal:
                            raise RuntimeError('Simulator did not terminate at the requested horizon.')
                        record.update(status='ok', collision=int(any_collision), official_collision=int(info['collision']),
                            off_route=int(info['off_route']), completed=int(info['completed']), progress=float(info['progress']),
                            ttc_lt_3=int(min_ttc < 3), min_ttc_s=min_ttc if np.isfinite(min_ttc) else None,
                            background_collision=float(env.behaviour_model.collision_rate_scenario[-1]),
                            background_offroad=float(env.behaviour_model.offroad_rate_scenario[-1]), steps=step+1)
                    except Exception as exc:
                        record.update(status='failed', exception_type=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc())
                        # Do not silently continue a broken interface across all
                        # episodes. A genuine geometry/input failure is a result;
                        # unexpected simulator/programming failures halt the job.
                        if not isinstance(exc, ValueError) or 'failure' not in prepared[arm]:
                            save('technical_failure.json', record)
                            raise
                    record['wall_seconds'] = time.monotonic()-start
                    save(name, record)
                    done += 1
                    status = {'stage': 'closed_loop', 'episode_attempts_finished': done, 'episode_attempts_target': total,
                        'last': {k: record[k] for k in ('scene','arm','policy','seed','status')},
                        'session_wall_seconds': time.monotonic()-started}
                    save('progress.json', status)
                    if done % 10 == 0:
                        print(json.dumps(status), flush=True)
            # Original helper retains cumulative background diagnostics. They
            # are not needed after the per-episode rates have been archived.
            for name in ('collision_rate_scenario','offroad_rate_scenario','sim_lin_speeds','gt_lin_speeds',
                         'sim_ang_speeds','gt_ang_speeds','sim_accels','gt_accels','sim_dist_near_veh','gt_dist_near_veh'):
                getattr(env.behaviour_model, name).clear()
        del planner
    del env
    torch.cuda.empty_cache()


def bootstrap(values, rng):
    # N source clusters, columns retained for jointly paired arm outcomes.
    estimates = []
    for _ in range(100):
        ids = rng.integers(len(values), size=(100, len(values)))
        estimates.append(values[ids].mean(axis=1))
    draws = np.concatenate(estimates)
    return np.quantile(draws, [.025,.975], axis=0).T.tolist()


def report():
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((HERE / 'episodes').glob('*/*.json'))]
    expected = 500*len(ARMS)*2*3
    if len(rows) != expected:
        raise RuntimeError(f'Incomplete episode attempts: {len(rows)}/{expected}; refusing final RESULTS.md.')
    static_result = json.loads((HERE / 'static_metrics.json').read_text(encoding='utf-8'))
    keys = [x['scene'] for x in json.loads((HERE / 'scene_manifest.json').read_text(encoding='utf-8'))['sources']]
    byid = {(r['scene'],r['arm'],r['policy'],r['seed']): r for r in rows}
    rng = np.random.default_rng(20261206)
    summaries, contrasts = {}, {}
    for policy in ('idm','rl'):
        summaries[policy] = {}
        for arm in ARMS:
            complete = [k for k in keys if all(byid[k,arm,policy,s]['status']=='ok' for s in (0,1,2))]
            values = np.array([[np.mean([byid[k,arm,policy,s][m] for s in (0,1,2)]) for m in METRICS] for k in complete])
            summaries[policy][arm] = {'source_scenes': len(complete), 'failed_attempts': sum(r['status']!='ok' for r in rows if r['arm']==arm and r['policy']==policy),
                'metrics': {m: {'mean':float(values[:,i].mean()), 'ci95':ci} for i,(m,ci) in enumerate(zip(METRICS,bootstrap(values,rng)))} if len(values) else {}}
        for arm in list(ARMS)[1:]:
            for comparator in ('official', 'placement_control' if arm.startswith('placement') else 'v3_control' if arm.startswith('v3') else 'official'):
                if comparator == arm:
                    continue
                ids = [k for k in keys if all(byid[k,a,policy,s]['status']=='ok' for a in (arm,comparator) for s in (0,1,2))]
                if not ids:
                    continue
                differences = np.array([[np.mean([byid[k,arm,policy,s][m]-byid[k,comparator,policy,s][m] for s in (0,1,2)]) for m in METRICS] for k in ids])
                contrasts[f'{policy}:{arm}-{comparator}'] = {'paired_sources':len(ids),
                    'metrics':{m:{'difference':float(differences[:,i].mean()),'ci95':ci} for i,(m,ci) in enumerate(zip(METRICS,bootstrap(differences,rng)))}}
    save('closed_loop_metrics.json', summaries)
    save('paired_contrasts.json', contrasts)
    lines = ['# 道路先验：500 场景完整评估', '',
        '仅评估既有权重；9 组共用 500 份扩散潜变量、地图和完整自车路线。每策略 3 个闭环种子，最长 9.1 秒。',
        '先按官方组地图检查与路线采样筛选固定样本；其他组失败不替换。各版保留自身生成的自车初态。不是论文表4复现。',
        'v1/v2 的第0步普通微调对照经全部权重张量一致核验后由 official 代表。训练种子不同的版本不能构成严格单因素消融。',
        '', '## 官方静态指标（500 生成场景 / 500 真实参考场景）', '',
        'collision_rate 为初态重叠车辆百分比；六项 JSD 是官方函数的原始返回值。', '',
        '| 指标 | '+' | '.join(ARMS)+' |', '|---|'+'---:|'*len(ARMS)]
    for m in static_result['arms']['official']:
        lines.append('| '+m+' | '+' | '.join(f'{static_result["arms"][a][m]:.6f}' for a in ARMS)+' |')
    lines += ['', '## 闭环结果', '', '比例指标以百分比显示；区间为场景配对重采样 95% 区间，保留同场景全部种子。',
        'collision 包含初态及观测期自车任意接触；official_collision 单列仿真器终止统计。未计算有责碰撞率。失败率与有效分母明确列出。', '',
        '| 策略 | 版本 | 有效源场景/500 | 失败尝试/1500 | 指标 | 均值 [95% CI] |', '|---|---|---:|---:|---|---|']
    for policy, groups in summaries.items():
        for arm, group in groups.items():
            for metric, value in group['metrics'].items():
                factor = 1 if metric=='progress' else 100
                lo,hi = value['ci95']
                lines.append(f'| {policy} | {arm} | {group["source_scenes"]} | {group["failed_attempts"]} | {metric} | {factor*value["mean"]:.3f} [{factor*lo:.3f}, {factor*hi:.3f}] |')
    lines += ['', '## 配对差值', '', '下表为自车任意碰撞率差（百分点）；完整各指标差值见 paired_contrasts.json。正值代表碰撞更多，不自动代表方法更好。', '',
              '| 比较 | 配对源场景数 | 差值 [95% CI] |','|---|---:|---:|']
    for comparison, value in contrasts.items():
        result = value['metrics']['collision']; lo,hi=result['ci95']
        lines.append(f'| {comparison} | {value["paired_sources"]} | {100*result["difference"]:.3f} [{100*lo:.3f}, {100*hi:.3f}] |')
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save('progress.json', {'stage':'completed','episode_attempts_finished':len(rows),'episode_attempts_target':expected,
                            'generated_scenes_per_arm':500,'protected_unchanged':True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['all','generate','static','closed_loop','report'],default='all')
    args=parser.parse_args()
    plan=protocol()
    for name,fn in [('generate',generate),('static',static),('closed_loop',closed_loop),('report',report)]:
        if args.stage in ('all',name):
            fn()
            assert protected()==plan['protected_sha256'], 'Protected source/frozen conflict plan changed.'


if __name__=='__main__':
    try:
        main()
    except Exception:
        save('job_failure.json', {'traceback':traceback.format_exc(),'time_unix':time.time()})
        raise
