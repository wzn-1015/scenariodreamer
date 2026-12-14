"""Fixed five-scene timing exception. Never writes scientific outcome metrics.

No formal evaluator is implemented here. Inputs/trajectories stay in RAM or in
an automatically removed temporary directory. Only time/memory enter plan.json.
"""
import contextlib
import copy
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for key in ('PROJECT_ROOT', 'SCRATCH_ROOT', 'DATASET_ROOT'):
    os.environ[key] = ROOT.as_posix()
os.environ.update(PYTHONUTF8='1', MPLBACKEND='Agg', WANDB_MODE='disabled')

import numpy as np
import torch
from shapely.geometry import LineString, Point, Polygon
from utils.sim_env_helpers import check_scene_validity, sample_route
from utils.metrics_helpers import get_networkx_lane_graph, get_compact_lane_graph
from utils.pyg_helpers import get_edge_index_complete_graph, get_edge_index_bipartite
from utils.collision_helpers import compute_corners, batched_collision_checker
from utils.lane_graph_helpers import resample_polyline_every
from scripts.analyze_conflict_points import analyze_scene

arrival_spec = importlib.util.spec_from_file_location('existing_arrival', ROOT/'experiments/merge_event_control/merge_timing.py')
arrival_module = importlib.util.module_from_spec(arrival_spec)
arrival_spec.loader.exec_module(arrival_module)


def arrival_time(distance, speed):
    times = np.arange(3001)*0.01
    return float(arrival_module.arrival(-distance+speed*times, times=times))


class Sink(io.TextIOBase):
    def write(self, value):
        return len(value)


def quiet():
    return contextlib.ExitStack()


def seed(stage, root, filename, candidate=0):
    value = f'rule_conflict_placement_v1|{stage}|{root}|{filename}|{candidate}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'little') % 2**32


def seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def scientific_sha(plan):
    core = {k: v for k, v in plan.items() if k != 'runtime_notes'}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def augment(raw):
    out = copy.deepcopy(raw)
    nl, na = out['num_lanes'], out['num_agents']
    out['edge_index_lane_to_lane'] = get_edge_index_complete_graph(nl).numpy()
    out['edge_index_agent_to_agent'] = get_edge_index_complete_graph(na).numpy()
    out['edge_index_lane_to_agent'] = get_edge_index_bipartite(nl, na).numpy()
    return out


def curvature_bin(lane):
    d = np.diff(lane, axis=0)
    sizes = np.linalg.norm(d, axis=1)
    d, sizes = d[sizes > 1e-7], sizes[sizes > 1e-7]
    if len(d) < 2:
        return 0
    turns = np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    k = np.abs(turns).sum() / sizes.sum()
    return int(k >= 0.01) + int(k >= 0.05)


def lane_key(raw, graph, lane, conflict=True):
    return (curvature_bin(raw['road_points'][lane]), bool(conflict),
            min(2, graph.in_degree(lane)), min(2, graph.out_degree(lane)))


def conflict_records(raw):
    graph, lanes = get_networkx_lane_graph(raw)
    records = []
    for hit in analyze_scene(augment(raw)):
        records.append(('crossing', hit['lane_a'], hit['lane_b'], np.array([hit['x'], hit['y']])))
    for target in sorted(graph.nodes):
        incoming = sorted(graph.predecessors(target))
        for i, a in enumerate(incoming):
            for b in incoming[i+1:]:
                records.append(('merge', a, b, lanes[target, 0].copy()))
    return graph, records


def tangent(line, station):
    left = np.array(line.interpolate(max(0, station - 0.05)).coords[0])
    right = np.array(line.interpolate(min(line.length, station + 0.05)).coords[0])
    d = right - left
    return d / max(1e-9, np.linalg.norm(d))


def nearest_conflict(raw, route):
    graph, records = conflict_records(raw)
    route_line = LineString(route)
    choices = []
    for kind, a, b, xy in records:
        point = Point(xy)
        station = route_line.project(point)
        if station <= 0 or route_line.distance(point) > 0.5:
            continue
        direction = tangent(route_line, max(0, station - 0.5))
        for own, foe in ((a, b), (b, a)):
            own_line = LineString(raw['road_points'][own])
            own_direction = tangent(own_line, own_line.project(point))
            if np.dot(direction, own_direction) >= np.cos(np.pi/6):
                choices.append((station, kind, own, foe, xy))
    if not choices:
        return None
    return min(choices, key=lambda x: x[:4]), graph


def read_reference_one(job):
    name, needed = job
    tagged = {}
    raw = pickle.loads((ROOT/'scenario_dreamer_ae_preprocess_waymo/test'/name).read_bytes())
    agents = np.asarray(raw['agent_states'])
    moving = (np.argmax(raw['agent_types'], axis=1) == 0) & (agents[:, 2] > 0.5)
    moving &= np.isfinite(agents).all(axis=1) & (agents[:, 5:7] > 0).all(axis=1)
    vehicles = agents[moving]
    moving_records = vehicles[:, [2, 5, 6]].tolist()
    if len(vehicles) and needed:
        graph, lanes = get_networkx_lane_graph(raw)
        start = lanes[:, :-1]
        delta = np.diff(lanes, axis=1)
        length2 = (delta*delta).sum(axis=-1)
        offset = vehicles[:,None,None,:2]-start[None]
        fraction = np.clip((offset*delta[None]).sum(axis=-1)/np.maximum(length2,1e-20),0,1)
        distances = np.linalg.norm(offset-fraction[...,None]*delta[None],axis=-1).min(axis=-1)
        assignments = distances.argmin(axis=1)
        lines = {}
        candidates = []
        for index,vehicle in enumerate(vehicles):
            point = Point(vehicle[:2])
            lane = int(assignments[index])
            if distances[index,lane] > 1.5 or lane_key(raw, graph, lane) not in needed:
                continue
            lines.setdefault(lane,LineString(lanes[lane]))
            station = lines[lane].project(point)
            direction = tangent(lines[lane], station)
            if np.dot(direction, vehicle[3:5]) < np.cos(np.pi/6):
                continue
            candidates.append((vehicle, lane, station))
        if candidates:
            _, records = conflict_records(raw)
            by_lane = {}
            for _, a, b, xy in records:
                for lane in (a, b):
                    lines.setdefault(lane,LineString(lanes[lane]))
                    by_lane.setdefault(lane, []).append(lines[lane].project(Point(xy)))
            for vehicle, lane, station in candidates:
                at_conflict = any(abs(station-s) <= 10 for s in by_lane.get(lane, []))
                key = lane_key(raw, graph, lane, at_conflict)
                if key in needed:
                    tagged.setdefault(key, []).append(vehicle[[2, 5, 6]].tolist())
    return moving_records, tagged

def reference_worker_setup():
    torch.set_num_threads(1)


def real_speed_pools(needed):
    """Read the complete real reference; retain only transient method inputs."""
    names = pickle.loads((ROOT/'metadata/waymo_eval_set.pkl').read_bytes())['files']
    pools = {k: [] for k in needed}
    global_pool = []
    # Ordered map preserves donor record ordering and all quantiles exactly.
    with ProcessPoolExecutor(max_workers=4, initializer=reference_worker_setup) as executor:
        serial = [read_reference_one((name,needed)) for name in names[:4]]
        parallel = list(executor.map(read_reference_one,[(name,needed) for name in names[:4]]))
        assert pickle.dumps(serial)==pickle.dumps(parallel), 'Reference preprocessing differs across execution modes.'
        for start in range(0,len(names),256):
            for moving_records, tagged in executor.map(read_reference_one,[(name,needed) for name in names[start:start+256]],chunksize=8):
                global_pool.extend(moving_records)
                for key,values in tagged.items():
                    pools[key].extend(values)
            if start//10000 != min(start+256,len(names))//10000:
                print('Timing input preprocessing in progress.',flush=True)
    if not global_pool:
        raise RuntimeError('No usable real moving vehicles; no speed substitution is permitted.')
    return {k: np.asarray(v if v else global_pool) for k, v in pools.items()}, np.asarray(global_pool)


def corners(states):
    return compute_corners(states[None, :, :2],
                          np.arctan2(states[None, :, 4], states[None, :, 3]),
                          states[None, :, 5], states[None, :, 6])[0]


def overlap_any(raw):
    a = np.asarray(raw['agent_states'])
    boxes = a[:, [0, 1, 3, 5, 6]].copy()
    boxes[:, 2] = np.arctan2(a[:, 4], a[:, 3])
    for i in range(len(a)-1):
        if batched_collision_checker(boxes[i:i+1, None], boxes[i+1:, None]).any():
            return True
    return False


def minimum_ttc(raw):
    """Ephemeral constant-heading OBB swept SAT score, never serialized."""
    a = np.asarray(raw['agent_states'], dtype=float)
    ego = a[0]
    best = float('inf')
    for other in a[1:]:
        dirs = np.array([ego[3:5], [-ego[4], ego[3]], other[3:5], [-other[4], other[3]]])
        delta = (other[:2]-ego[:2]) @ dirs.T
        dv = (other[2]*other[3:5]-ego[2]*ego[3:5]) @ dirs.T
        r = (ego[5]/2*np.abs(dirs@ego[3:5]) + ego[6]/2*np.abs(dirs@np.array([-ego[4],ego[3]]))
             + other[5]/2*np.abs(dirs@other[3:5]) + other[6]/2*np.abs(dirs@np.array([-other[4],other[3]])))
        entry, leave = 0.0, 30.0
        for d, v, radius in zip(delta, dv, r):
            if abs(v) < 1e-12:
                if abs(d) > radius:
                    entry = float('inf')
                    break
            else:
                times = sorted(((-radius-d)/v, (radius-d)/v))
                entry, leave = max(entry, times[0]), min(leave, times[1])
        if entry <= leave:
            best = min(best, entry)
    return best


def placed_pair(raw, route, conflict, pools, global_pool, name):
    if conflict is None or raw['agent_states'][0, 2] <= 0.5:
        return copy.deepcopy(raw), copy.deepcopy(raw)
    (ego_distance, _, _, foe, xy), graph = conflict
    pool = pools.get(lane_key(raw, graph, foe), global_pool)
    speed = float(np.quantile(pool[:, 0], .5, method='linear'))
    rng = np.random.default_rng(seed('placement', 20261209, name))
    length, width = pool[rng.integers(len(pool)), 1:]
    ego_time = arrival_time(ego_distance,raw['agent_states'][0, 2])
    if not 0 < ego_time <= 30:
        return copy.deepcopy(raw), copy.deepcopy(raw)
    chains = [[foe]]
    front = [[foe]]
    for _ in range(3):
        nxt = [[p]+chain for chain in front for p in sorted(graph.predecessors(chain[0])) if p not in chain]
        chains.extend(nxt)
        front = nxt
    other_polys = [Polygon(c) for c in corners(np.asarray(raw['agent_states']))]
    choices = []
    for low, high in ((0, 1.5), (3, 5)):
        options = []
        for chain in chains:
            line = LineString(np.concatenate([raw['road_points'][i] for i in chain]))
            stop = line.project(Point(xy))
            for gap in np.arange(round(low*10), round(high*10)+1)/10:
                for sign in (-1, 1):
                    actor_time = ego_time + sign*gap
                    if not 0 < actor_time <= 30:
                        continue
                    station = stop - speed*actor_time
                    if station < 0:
                        continue
                    position = np.array(line.interpolate(station).coords[0])
                    direction = tangent(line, station)
                    actor = np.r_[position, speed, direction, length, width]
                    poly = Polygon(corners(actor[None])[0])
                    if not np.all(np.abs(np.asarray(poly.exterior.coords)) <= 32):
                        continue
                    box = actor[[0, 1, 3, 5, 6]].copy()
                    box[2] = np.arctan2(actor[4], actor[3])
                    others = raw['agent_states'][:, [0, 1, 3, 5, 6]].copy()
                    others[:, 2] = np.arctan2(raw['agent_states'][:, 4],raw['agent_states'][:, 3])
                    if batched_collision_checker(box[None, None], others[:, None]).any():
                        continue
                    clearance = min(poly.distance(o) for o in other_polys)
                    options.append((gap, -clearance, tuple(chain), station, actor))
        if not options:
            return copy.deepcopy(raw), copy.deepcopy(raw)
        actor = min(options, key=lambda x:x[:4])[-1]
        out = copy.deepcopy(raw)
        out['agent_states'] = np.concatenate([raw['agent_states'], actor[None]])
        out['agent_types'] = np.concatenate([raw['agent_types'], np.eye(raw['agent_types'].shape[1])[:1]])
        out['num_agents'] += 1
        choices.append(out)
    return tuple(choices)


def sim_input(raw, route):
    graph, lanes = get_networkx_lane_graph(raw)
    compact, lines = get_compact_lane_graph(graph, lanes, num_points_per_lane=50)
    a = raw['agent_states']
    states = np.zeros((len(a),1,8))
    states[:,0,:2] = a[:,:2]
    states[:,0,2:4] = a[:,2,None]*a[:,3:5]
    states[:,0,4] = np.arctan2(a[:,4],a[:,3])
    states[:,0,5:7] = a[:,5:7]
    states[:,0,7] = 1
    kinds = np.eye(5)[np.argmax(raw['agent_types'],axis=1)+1]
    # Same full geometric path/endpoints, converted to the policy's expected metre spacing.
    physical_route = resample_polyline_every(route,every=1)
    if not np.allclose(physical_route[-1],route[-1],rtol=0,atol=1e-8):
        physical_route = np.vstack((physical_route,route[-1]))
    return {'agents':np.roll(states,-1,axis=0), 'agent_types':np.roll(kinds,-1,axis=0),
            'num_agents':len(a),'lanes':lines,'lane_graph':compact,'num_lanes':len(lines),'route':physical_route}


def add_rl_map(data):
    from data_processing.waymo.convert_pickles_to_jsons import compute_route_road_edges
    from utils.gpudrive_helpers import from_json_Map
    roads = []
    for kind, lines in (('lane',data['lanes']),('road_edge',compute_route_road_edges(data['route']))):
        for line in lines:
            roads.append({'type':kind,'geometry':[{'x':float(x),'y':float(y)} for x,y in line]})
    route = [{'x':float(x),'y':float(y)} for x,y in data['route']]
    objects = []
    for i,a in enumerate(data['agents'][:,0]):
        objects.append({'id':i,'type':'vehicle' if data['agent_types'][i,1] else 'pedestrian',
                        'position':[{'x':float(a[0]),'y':float(a[1])}], 'velocity':[{'x':float(a[2]),'y':float(a[3])}],
                        'heading':[float(a[4])],'width':float(a[6]),'length':float(a[5]),'height':1.5,
                        'valid':[True],'goalPosition':route[-1],'mark_as_expert':i != len(data['agents'])-1})
    payload = {'roads':roads,'route':route,'objects':objects,'tl_states':{},'name':'timing',
               'ego_idx':len(objects)-1,'metadata':{'sdc_track_index':len(objects)-1,'objects_of_interest':[],'tracks_to_predict':[]}}
    converted = from_json_Map(payload, polylineReductionThreshold=0.1)
    data['lanes_compressed'] = converted['lanes_compressed']
    data['world_mean'] = converted['world_mean']


class TimingSimulatorMixin:
    def load_initial_scene(self, i):
        return copy.deepcopy(self.timing_input)


def main():
    from torch_geometric.data import Batch
    from datasets.waymo.dataset_autoencoder_waymo import WaymoDatasetAutoEncoder
    from simulator import Simulator
    from policies.idm_policy import IDMPolicy
    from policies.rl_policy import RLPolicy
    spec = importlib.util.spec_from_file_location('baseline_loading', HERE/'baseline_loading.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    path = HERE/'plan.json'
    plan = json.loads(path.read_text(encoding='utf-8'))
    names = plan['runtime_notes']['timing_scene_ids']
    assert len(names) == 5 and len(set(names)) == 5
    assert names == plan['sample']['excluded_timing_ids']
    if plan['runtime_notes']['measurement_status'] == 'completed':
        raise RuntimeError('Timing already completed; refusing a second pilot.')
    fingerprint = scientific_sha(plan)
    protected = {p:hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('models','nn_modules') for p in (ROOT/folder).glob('*.py')}
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('medium')
    records, scenes, routes, conflicts = [], {}, {}, {}
    for name in names:
        raw = pickle.loads((ROOT/plan['sample']['source']/name).read_bytes())
        assert check_scene_validity(raw,'waymo')
        random.seed(seed('route',20261207,name))
        route, valid = sample_route(raw,'waymo')
        assert valid
        scenes[name], routes[name] = raw,route
        conflicts[name] = nearest_conflict(raw,route)
    needed = {lane_key(scenes[n], conflicts[n][1], conflicts[n][0][3]) for n in names if conflicts[n] is not None}
    input_cache = HERE/'timing_inputs.tmp.pkl'
    assert input_cache.resolve().parent == HERE.resolve()
    cached_initializations = {}
    if input_cache.is_file():
        cached = pickle.loads(input_cache.read_bytes())
        assert cached['protocol_sha256'] == fingerprint
        pools,global_pool,reference_seconds = cached['pools'],cached['global_pool'],cached['wall_seconds']
        cached_initializations = cached.get('initialized',{})
        records = cached.get('initialization_timings',[])
        del cached
    else:
        start = time.perf_counter()
        pools, global_pool = real_speed_pools(needed)
        reference_seconds = time.perf_counter()-start
        with input_cache.open('wb') as handle:
            pickle.dump({'protocol_sha256':fingerprint,'pools':pools,'global_pool':global_pool,
                         'wall_seconds':reference_seconds},handle)
    print('Real speed input preprocessing finished; starting timed model inference.',flush=True)
    sink = Sink()
    def measured(label, fn, **identifiers):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        before_records = len(records)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), torch.no_grad():
            value = fn()
        torch.cuda.synchronize()
        records.append({'operation':label,**identifiers,'wall_seconds':time.perf_counter()-start,
                        'peak_allocated_gpu_bytes':max([torch.cuda.max_memory_allocated()]+[r['peak_allocated_gpu_bytes'] for r in records[before_records:]]),
                        'peak_reserved_gpu_bytes':max([torch.cuda.max_memory_reserved()]+[r['peak_reserved_gpu_bytes'] for r in records[before_records:]])})
        return value
    cfg = official.config(['dataset_name=waymo','model_name=ldm','ldm.model.num_l2l_blocks=3',
                           'ldm.eval.run_name=scenario_dreamer_ldm_large_waymo','ldm.eval.batch_size=1'])
    if len(cached_initializations)==5:
        model=None
    elif records:
        with contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            model=official.load_inference_ldm(cfg)
    else:
        model=measured('load_ldm',lambda:official.load_inference_ldm(cfg))
    dataset = object.__new__(WaymoDatasetAutoEncoder)
    dataset.cfg, dataset.mode, dataset.preprocess = cfg.ae.dataset,'eval',True
    initialized = {}
    with tempfile.TemporaryDirectory(prefix='rule_conflict_timing_') as temp:
        work = Path(temp).resolve()
        assert work.is_relative_to(Path(tempfile.gettempdir()).resolve()) and work.name.startswith('rule_conflict_timing_')
        conditioning = work/'conditioning'
        conditioning.mkdir()
        for name in names:
            raw,route = scenes[name],routes[name]
            if name in cached_initializations:
                initialized[name]=cached_initializations[name]
                continue
            initialized[name] = {}
            initialized[name]['a'] = measured('construct_a',lambda:copy.deepcopy(raw),scene=name)
            def build_b():
                source = augment(raw)
                encoder_input = copy.deepcopy(source)
                for field in ('edge_index_lane_to_lane','edge_index_lane_to_agent','edge_index_agent_to_agent'):
                    encoder_input[field] = torch.as_tensor(encoder_input[field], dtype=torch.long)
                data = dataset.get_data(encoder_input,0)
                batch = Batch.from_data_list([data]).to('cuda')
                am,lm,al,ll = model.autoencoder.model.forward_encoder(batch,return_stats=True)
                source.update(agent_mu=am.cpu().numpy(),lane_mu=lm.cpu().numpy(),
                              agent_log_var=al.cpu().numpy(),lane_log_var=ll.cpu().numpy(),
                              scene_type=torch.tensor([int(np.asarray(raw['lg_type']).reshape(-1)[0])]),
                              nocturne_compatible=torch.tensor([int(np.asarray(raw['map_id']).reshape(-1)[0])]))
                with (conditioning/'timing-of-1_000_0_0.pkl').open('wb') as handle:
                    pickle.dump(source,handle)
                candidates=[]
                for candidate in range(8):
                    seed_all(seed('best_of_8',20261208,name,candidate))
                    result=measured('ldm_single_draw',lambda:model.generate(mode='lane_conditioned',num_samples=1,batch_size=1,
                                          conditioning_path=str(conditioning),return_samples=True,
                                          cache_samples=False,visualize=False),scene=name,candidate=candidate)
                    sampled=next(iter(result.values()))
                    restored=copy.deepcopy(raw)
                    restored['agent_states']=sampled['agent_states'].copy()
                    restored['agent_types']=sampled['agent_types'].copy()
                    restored['agent_states'][0]=raw['agent_states'][0]
                    restored['agent_types'][0]=raw['agent_types'][0]
                    if not np.isfinite(restored['agent_states']).all() or (restored['agent_states'][:,5:7]<=0).any():
                        continue
                    if not overlap_any(restored):
                        candidates.append((minimum_ttc(restored),candidate,restored))
                return min(candidates,key=lambda x:x[:2])[-1] if candidates else copy.deepcopy(raw)
            initialized[name]['b']=measured('construct_b_best_of_8',build_b,scene=name)
            pair=measured('construct_c_and_d',lambda:placed_pair(raw,route,conflicts[name],pools,global_pool,name),scene=name)
            initialized[name]['c'],initialized[name]['d']=pair
            # These are transient simulator INPUTS, never trajectories or outcome scores.
            # Shared-workspace staging survives per-command sandbox Temp isolation.
            with input_cache.open('wb') as handle:
                pickle.dump({'protocol_sha256':fingerprint,'pools':pools,'global_pool':global_pool,
                             'wall_seconds':reference_seconds,'initialized':initialized,
                             'initialization_timings':records},handle)
            print('Five-scene timing: initialization timing recorded.',flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision('highest')
        class TimingSimulator(TimingSimulatorMixin,Simulator):
            pass
        simcfg=official.config(['sim.policy=idm','sim.verbose=False','sim.steps=91','sim.dt=0.1',
                               'sim.agent_scale=1.0','sim.simulate_vehicles_only=False'])
        simcfg.sim.dataset_path=work.as_posix()
        env=measured('load_ctrl_sim',lambda:TimingSimulator(simcfg))
        for policy in ('idm','rl'):
            simcfg.sim.policy=policy
            planner=measured('load_'+policy,lambda:RLPolicy(simcfg.sim) if policy=='rl' else IDMPolicy(simcfg,env))
            for name in names:
                for arm in ('a','b','c','d'):
                    def run():
                        data=sim_input(initialized[name][arm],routes[name])
                        if policy=='rl': add_rl_map(data)
                        env.timing_input=data
                        seed_all(seed('timing',20261213,name))
                        obs=env.reset(0)
                        if hasattr(planner,'reset'): planner.reset(obs)
                        for _ in range(91):
                            obs,terminated,discarded=env.step(planner.act(obs))
                            del discarded
                            if terminated: break
                        # The duration-per-step exists only transiently for a conservative runtime projection.
                        return env.t
                    before=len(records)
                    nsteps=measured('rollout',run,scene=name,arm=arm,policy=policy)
                    records[before]['wall_seconds_per_executed_step']=records[before]['wall_seconds']/max(1,nsteps)
                    del nsteps
                    print('Five-scene timing: rollout wall time and GPU memory recorded.',flush=True)
            del planner
        del env,initialized,scenes,routes,pools,global_pool
    assert scientific_sha(json.loads(path.read_text(encoding='utf-8')))==fingerprint
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected.items())
    roll=[r for r in records if r['operation']=='rollout']
    assert len(roll)==40
    primary=sensitivity=0.0
    for policy in ('idm','rl'):
        for arm in ('a','b','c','d'):
            seconds=max(r['wall_seconds_per_executed_step'] for r in roll if r['policy']==policy and r['arm']==arm)*91
            primary+=seconds*500*3
            if arm in ('c','d'): sensitivity+=seconds*500*3*2
    initialization=500/5*sum(r['wall_seconds'] for r in records if r['operation'].startswith('construct_'))
    loading=sum(r['wall_seconds'] for r in records if r['operation'].startswith('load_'))
    measured_projection=primary+sensitivity+initialization+loading+reference_seconds
    plan=json.loads(path.read_text(encoding='utf-8'))
    plan['runtime_notes'].update(measurement_status='completed',
        measurements={'real_reference_preprocess_wall_seconds':reference_seconds,'operations':records},
        estimated_components_seconds={'primary_closed_loop_upper_projection':primary,
            'P25_P75_closed_loop_upper_projection':sensitivity,'initialization_projection':initialization,
            'loading':loading,'real_reference_preprocess':reference_seconds},
        estimated_total_seconds=measured_projection,
        estimate_scope='Measured compute components only; bootstrap and final visualization are not benchmarked by this timing-only authorization and must not be invented. This is a lower bound on total project wall time, with conservative 91-step rollout extrapolation.',
        exceeds_7_days=measured_projection>604800,
        scientific_protocol_sha256=fingerprint)
    path.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    input_cache.unlink()
    print('Timing-only pilot complete. Formal experiments were not started.',flush=True)
    print('Measured-component projected wall seconds:',measured_projection,flush=True)


if __name__=='__main__':
    main()
