"""Target-only head intervention while all other CtRL-Sim behavior stays frozen."""
import copy,hashlib,json,math,pickle,time
import numpy as np
import torch
from study_common import ROOT,config,seed_all
from study_methods import footprint,lane_distance
from simulator import Simulator
from policies.idm_policy import IDMPolicy
from policies.rl_policy import RLPolicy
from utils.k_disks_helpers import forward_k_disks
from behavior_selection import moving_threat_target


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')%2147483647


def make_environment(policy='idm',steps=400):
    cfg=config();cfg.sim.policy=policy;cfg.sim.steps=steps;cfg.sim.visualize=False;cfg.sim.verbose=False
    cfg.sim.agent_scale=1.;cfg.sim.simulate_vehicles_only=False
    env=Simulator(cfg);env.test_files=sorted(path.replace(chr(92), "/") for path in env.test_files)
    actor=RLPolicy(cfg.sim) if policy=='rl' else IDMPolicy(cfg,env)
    return cfg,env,actor


def select_target(env):
    actors=env.data_dict['agent'][0];types=env.data_dict['agent_type'][0]
    return moving_threat_target(actors,types,env.ego_state,env.data_dict['agent_active'],env.left_scene)


class TargetIntervention:
    def __init__(self,env,target,episode_seed,candidate=0,heads=None,method='reference',intensity=.5,bias=0.,capture=False):
        self.env=env;self.target=target;self.episode_seed=episode_seed;self.candidate=candidate
        self.heads=heads;self.method=method;self.intensity=intensity;self.bias=bias;self.capture=capture
        self.features=[];self.actions=[];self.calls=[]
        self.behavior=env.behaviour_model;self.original=self.behavior.predict
        self.reference_head=self.behavior.model.decoder.predict_action
        self.original_rtg=self.behavior.process_predicted_rtg
        self.handle=self.reference_head.register_forward_pre_hook(lambda module,args:self.calls.append(args[0].detach()))
        self.behavior.predict=self.predict
        if method=='rtg_control':self.behavior.process_predicted_rtg=self.process_rtg
    def close(self):
        self.handle.remove();self.behavior.predict=self.original;self.behavior.process_predicted_rtg=self.original_rtg;self.calls=[]
    def process_rtg(self,*args,**kwargs):
        old=self.behavior.tilt
        vehicle=kwargs.get('veh_id',args[5] if len(args)>5 else None)
        if vehicle==self.target:self.behavior.tilt=self.intensity
        try:return self.original_rtg(*args,**kwargs)
        finally:self.behavior.tilt=old
    def predict(self,motion_datas,data_dict,correspondences):
        self.calls=[]
        result=self.original(motion_datas,data_dict,correspondences)
        if self.target is None:return result
        repeats=2 if self.behavior.predict_rtgs else 1
        if len(self.calls)!=repeats*len(motion_datas):raise RuntimeError('Action-head capture count mismatch')
        feature=None
        for ordinal,key in enumerate(motion_datas):
            match=np.flatnonzero(correspondences[key]==self.target)
            if len(match):
                if match[0]==0:raise RuntimeError('Attempt to intervene on ego')
                values=self.calls[(ordinal+1)*repeats-1]
                length=self.behavior.cfg_dataset.train_context_length;agents=self.behavior.cfg_dataset.max_num_agents
                token=self.behavior.t if self.behavior.t<length else length-1
                feature=values.reshape(1,length,agents,-1)[0,token,int(match[0])];break
        if feature is None:return result
        if self.method=='probability_mix':
            a,b=self.heads
            probabilities=(1-self.intensity)*torch.softmax(a(feature[None])[0],-1)+self.intensity*torch.softmax(b(feature[None])[0],-1)
        else:
            head=self.heads if self.heads is not None else self.reference_head
            logits=head(feature[None])[0]/self.behavior.action_temperature
            if self.bias:
                current=self.env.data_dict['agent'][-1][self.target]
                states=np.repeat(current[None],len(logits),axis=0)
                next_states=forward_k_disks(states,np.arange(len(logits)),self.env.ctrl_sim_dset.V,.1,np.ones(len(logits)))
                # Proposal coverage only; final preference labels use ACTUAL
                # rollout rewards. No proposal score is reported as success.
                target_pos=current[:2]+2.*next_states[:,2:4]
                ego_pos=self.env.ego_state[:2]+2.*self.env.ego_state[2:4]
                threat=np.exp(-.2*np.linalg.norm(target_pos-ego_pos,axis=1))
                acceleration=np.linalg.norm(next_states[:,2:4]-current[2:4],axis=1)/.1
                score=threat-.01*np.maximum(acceleration-7.,0)
                logits=logits+self.bias*torch.as_tensor(score,device=logits.device,dtype=logits.dtype)
            probabilities=torch.softmax(logits,dim=-1)
        generator=torch.Generator(device=probabilities.device).manual_seed(stable_seed(self.episode_seed,'target',self.candidate,self.behavior.t))
        action=int(torch.multinomial(probabilities,1,generator=generator))
        result['agent_next_action'][self.target]=action
        if self.capture:self.features.append(feature.cpu().float());self.actions.append(action)
        return result


def run_episode(env,policy,scene,episode_seed,candidate=0,heads=None,method='reference',intensity=.5,bias=0.,capture=False,intervention_class=TargetIntervention,reference_context=None,rollout_steps=None):
    names=[str(p).replace('\\','/').split('/')[-1] for p in env.test_files]
    index=names.index(scene);seed_all(episode_seed)
    if reference_context is None:
        obs=env.reset(index)
        if hasattr(policy,'reset'):policy.reset(obs)
        target=select_target(env)
    else:
        from behavior_snapshots import restore
        obs=restore(env,policy,reference_context['snapshot']);target=reference_context['selection']['target']
    window_start=int(env.t)
    from utils.sim_helpers import ego_progress
    start_progress=float(ego_progress(env.local_frame['center'],env.scenario_dict['route']))
    intervention=intervention_class(env,target,episode_seed,candidate,heads,method,intensity,bias,capture)
    target_trace=[];ego_trace=[];background_trace=[];active_trace=[];all_active=[];all_invalid=[];start=time.time();info={}
    source=copy.deepcopy(env.scenario_dict)
    def record():
        ego_trace.append(env.ego_state.copy())
        all_active.append(env.data_dict['agent_active'].copy());all_invalid.append(env.left_scene.copy())
        if target is not None:
            target_trace.append(env.data_dict['agent'][-1][target].copy())
            background_trace.append(env.data_dict['agent'][-1].copy())
            active_trace.append(bool(env.data_dict['agent_active'][target]))
    record()
    try:
        with torch.no_grad():
            horizon=int(rollout_steps or env.steps)
            for step in range(min(horizon,env.steps-window_start)):
                # Common random numbers for the unchanged traffic/ego policy;
                # selected target action uses its own generator above.
                seed_all(stable_seed(episode_seed,'step',env.t))
                obs,terminated,info=env.step(policy.act(obs));record()
                if terminated:break
    finally:intervention.close()
    if not info:
        info={'collision':False,'collision_agent_ids':[],'collision_events':[],
              'off_route':False,'completed':False,'progress':float(ego_progress(env.local_frame['center'],env.scenario_dict['route']))}
    features=torch.stack(intervention.features) if intervention.features else torch.empty(0,256)
    result={'scene':scene,'episode_seed':episode_seed,'candidate':candidate,'method':method,'intensity':intensity,
        'target':target,'features':features,'actions':torch.tensor(intervention.actions,dtype=torch.long),
        'rtg_features':torch.stack(intervention.rtg_features) if getattr(intervention,'rtg_features',[]) else torch.empty(0,256),
        'rtg_labels':torch.tensor(getattr(intervention,'rtg_labels',[]),dtype=torch.long),
        'batch_parity_max_error':getattr(intervention,'batch_parity_max_error',None),
        'target_trace':np.asarray(target_trace),'ego_trace':np.asarray(ego_trace),
        'background_trace':np.asarray(background_trace),'active_trace':np.asarray(active_trace),
        'all_active_trace':np.asarray(all_active),'all_invalid_trace':np.asarray(all_invalid),
        'source_types':source['agent_types'],'lanes':source['lanes'],
        'info':info,'seconds':time.time()-start,'steps':len(ego_trace)-1,'window_start_step':window_start,'start_progress':start_progress}
    result['metrics']=trajectory_metrics(result,horizon)
    result['metrics']['progress_in_window']=float(info['progress']-start_progress)
    return result


def trajectory_metrics(record,horizon):
    info=record['info'];target=record['target'];trace=record['target_trace'];ego=record['ego_trace'];active=record['active_trace']
    metrics={'eligible':target is not None,'ego_collision':bool(info.get('collision',False)),
             'off_route':bool(info.get('off_route',False)),'completed':bool(info.get('completed',False)),
             'progress':float(info.get('progress',0))}
    if target is None:
        return {**metrics,'target_ego_collision':False,'valid_attack_success':False,'valid_any_ego_collision':False,'adversarial_reward':None,'realism_penalty':None,'feasible':False,'reason':'no_initial_active_moving_vehicle'}
    states=np.c_[trace[:,:2],np.linalg.norm(trace[:,2:4],axis=1),np.cos(trace[:,4]),np.sin(trace[:,4]),trace[:,5:7]]
    ego_states=np.c_[ego[:,:2],np.linalg.norm(ego[:,2:4],axis=1),np.cos(ego[:,4]),np.sin(ego[:,4]),ego[:,5:7]]
    transition_active=active|np.r_[False,active[:-1]]
    collisions=[i for i,(a,b) in enumerate(zip(states,ego_states)) if transition_active[i] and trace[i,7]>0 and footprint(a).intersection(footprint(b)).area>1e-8]
    if target in info.get('collision_agent_ids',[]) and len(trace)-1 not in collisions:collisions.append(len(trace)-1)
    minimum=float(np.linalg.norm(trace[:,:2]-ego[:,:2],axis=1)[active].min()) if active.any() else float('inf')
    reward=10*(1-collisions[0]/max(1,horizon)) if collisions else float(np.exp(-.2*minimum))
    position=trace[:,:2];speed_all=np.linalg.norm(np.diff(position,axis=0),axis=1)/.1
    yaw=np.unwrap(trace[:,4]);omega_all=np.diff(yaw)/.1
    pair_mask=active[:-1]&active[1:]
    triple_mask=active[:-2]&active[1:-1]&active[2:]
    speed=speed_all[pair_mask];omega=omega_all[pair_mask]
    acceleration=(np.diff(speed_all)/.1)[triple_mask];lateral=speed*omega
    soft=lambda x,threshold:np.logaddexp(0,np.abs(x)-threshold)
    kin=float(5*(soft(acceleration,7).mean() if len(acceleration) else 0)+5*(soft(lateral,6).mean() if len(lateral) else 0)+5*(soft(omega,.8).mean() if len(omega) else 0))
    valid_yaw=yaw[active]
    beh=float(5*soft(valid_yaw[-1]-valid_yaw[0],np.pi)+3*(np.mean(np.abs(omega)/(speed+.1)) if len(speed) else 0))
    distances=lane_distance(position,record['lanes'])
    corridor_limit=max(2.5,float(distances[0])+.2)
    corridor_bad=bool(np.any(distances[active]>corridor_limit))
    first=record['background_trace'][0];types=record['source_types']
    static=np.flatnonzero((types[:,1]==1)&(np.linalg.norm(first[:,2:4],axis=1)<.2)&(np.arange(len(first))!=target))
    if 'all_invalid_trace' in record:static=static[~record['all_invalid_trace'][0,static]]
    static_collision=False
    for t,state in enumerate(states):
        if not active[t]:continue
        poly=footprint(state)
        for other in static:
            if 'all_active_trace' in record and not record['all_active_trace'][t,other]:continue
            raw=record['background_trace'][t,other]
            other_state=np.r_[raw[:2],np.linalg.norm(raw[2:4]),np.cos(raw[4]),np.sin(raw[4]),raw[5:7]]
            if raw[-1]>0 and poly.intersection(footprint(other_state)).area>1e-8:static_collision=True;break
        if static_collision:break
    feasible=not corridor_bad and not static_collision
    return {**metrics,'target_ego_collision':bool(collisions),'target_collision_time_step':collisions[0] if collisions else None,
        'min_target_ego_center_distance_m':minimum,'adversarial_reward':reward,'kinematic_penalty':kin,'behavior_penalty':beh,
        'realism_penalty':kin+beh,'corridor_violation':corridor_bad,'static_vehicle_collision':static_collision,
        'feasible':feasible,'valid_attack_success':bool(feasible and collisions),'valid_any_ego_collision':bool(feasible and metrics['ego_collision']),
        'mean_speed_mps':float(speed.mean()) if len(speed) else 0.,'mean_abs_acceleration_mps2':float(np.abs(acceleration).mean()) if len(acceleration) else 0.,
        'mean_abs_yaw_rate_rps':float(np.abs(omega).mean()) if len(omega) else 0.}
