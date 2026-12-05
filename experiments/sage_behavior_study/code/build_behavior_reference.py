"""SAGE-style first stage: frozen ego/reference traffic rollout and encounter selection."""
import argparse,json,pickle,time
import numpy as np
import torch
from study_common import ROOT,save_json,seed_all,configure_torch,sha256
from behavior_protocol import BEHAVIOR_STORE,protocol
from behavior_rollout import make_environment,stable_seed
from behavior_incremental import IncrementalTargetIntervention
from behavior_snapshots import snapshot
from study_methods import footprint


def build_reference(env,ego,scene,p):
    destination=BEHAVIOR_STORE/'reference_bank'/env.cfg.sim.policy/f'{scene[:-4]}.pt'
    if destination.exists():return torch.load(str(destination),weights_only=False)
    names=[str(path).replace('\\','/').split('/')[-1] for path in env.test_files]
    episode_seed=stable_seed('frozen_ego_reference_v6',env.cfg.sim.policy,scene)
    seed_all(episode_seed);obs=env.reset(names.index(scene))
    if hasattr(ego,'reset'):ego.reset(obs)
    target=None;controller=IncrementalTargetIntervention(env,target,episode_seed,capture=False)
    snapshots={};ego_trace=[];background=[];active=[];infos=[];started=time.time()
    types=env.data_dict['agent_type'][0].copy()
    def record():
        ego_trace.append(env.ego_state.copy());background.append(env.data_dict['agent'][-1].copy())
        active.append((env.data_dict['agent_active']&~env.left_scene).copy())
    record()
    try:
        with torch.no_grad():
            for step in range(env.steps):
                if step%20==0:snapshots[step]=snapshot(env,ego,obs)
                seed_all(stable_seed(episode_seed,'step',step))
                obs,terminated,info=env.step(ego.act(obs));record();infos.append(info)
                if terminated:break
    finally:controller.close()
    et=np.asarray(ego_trace);bt=np.asarray(background);flags=np.asarray(active)
    best=None;best_score=float('inf')
    for start,state in snapshots.items():
        end=min(start+90,len(et)-1)
        if end-start<10:continue
        speed=np.linalg.norm(bt[start,:,2:4],axis=1)
        vehicles=np.flatnonzero((types[:,1]==1)&flags[start]&(speed>=1.))
        for vehicle in vehicles:
            # No initial-overlap attacks. The same precomputed context/target
            # is used for every method and every test sampling replicate.
            a=bt[start,vehicle];e=et[start]
            sa=np.r_[a[:2],np.linalg.norm(a[2:4]),np.cos(a[4]),np.sin(a[4]),a[5:7]]
            se=np.r_[e[:2],np.linalg.norm(e[2:4]),np.cos(e[4]),np.sin(e[4]),e[5:7]]
            if footprint(sa).intersection(footprint(se)).area>1e-8:continue
            valid=flags[start:end+1,vehicle]
            if not valid.any():continue
            distances=np.linalg.norm(bt[start:end+1,vehicle,:2]-et[start:end+1,:2],axis=1)
            distances[~valid]=np.inf;closest=int(np.argmin(distances))
            score=float(distances[closest]+.01*abs(closest-45))
            if score<best_score:
                best_score=score;best={'start':start,'target':int(vehicle),'reference_min_gap_m':float(distances[closest]),'closest_step_in_window':closest}
    if best is None:best={'start':0,'target':None,'reference_min_gap_m':None,'closest_step_in_window':None}
    result={'scene':scene,'policy':env.cfg.sim.policy,'reference_seed':episode_seed,'snapshot':snapshots[best['start']],
        'selection':best,'ego_trace':et,'background_trace':bt,'all_active_trace':flags,'source_types':types,
        'reference_info':infos[-1] if infos else {},'seconds':time.time()-started,
        'source_sha256':sha256(ROOT/'metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles'/scene),
        'policy_frozen':True,'model_checkpoint':'ctrl_sim_waymo_1M_steps','selection_uses_reference_not_proposed_outputs':True,
        'batch_parity_max_error':controller.batch_parity_max_error}
    destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save(result,str(destination.with_suffix('.tmp')));destination.with_suffix('.tmp').replace(destination)
    print('REFERENCE_READY',scene,env.cfg.sim.policy,best,'seconds',result['seconds'],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['development','test'],required=True)
    parser.add_argument('--policy',choices=['idm','rl'],default='idm');parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args();configure_torch();torch.set_num_threads(1);p=protocol()
    names=p['train_scenes']+p['validation_scenes'] if args.split=='development' else p['test_scenes']
    cfg,env,ego=make_environment(args.policy,400)
    for scene in names[args.shard::args.shards]:
        result=build_reference(env,ego,scene,p)
        save_json(BEHAVIOR_STORE/f'progress_reference_{args.split}_{args.policy}_{args.shard}.json',
                  {'scene':scene,'selection':result['selection'],'seconds':result['seconds']})


if __name__=='__main__':main()
