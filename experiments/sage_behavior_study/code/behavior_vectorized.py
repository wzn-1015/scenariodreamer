"""Batch independent CtRL-Sim contexts, with target-only joint head adapters.

Checks actual frozen-model logits against sequential inference before use.
Uses independent Gumbel categorical draws keyed by actor/context/step, shared
across experiment arms. No policy weights or state dynamics are approximated.
"""
import numpy as np
import torch
from torch_geometric.data import Batch
from behavior_rollout import stable_seed
from behavior_protocol import protocol
from utils.k_disks_helpers import forward_k_disks


class VectorizedTargetIntervention:
    def __init__(self,env,target,episode_seed,candidate=0,heads=None,method='reference',intensity=.5,bias=0.,capture=False):
        self.env=env;self.target=target;self.episode_seed=episode_seed;self.candidate=candidate
        self.heads=heads;self.method=method;self.intensity=intensity;self.bias=bias;self.capture=capture
        self.behavior=env.behaviour_model;self.original=self.behavior.predict
        self.features=[];self.actions=[];self.rtg_features=[];self.rtg_labels=[]
        self.action_full=None;self.rtg_full=None;self.batch_parity_max_error=0.;self.parity_checked=False
        self.handles=[self.behavior.model.decoder.predict_action.register_forward_pre_hook(self.capture_action),
                      self.behavior.model.decoder.predict_rtg.register_forward_pre_hook(self.capture_rtg)]
        self.behavior.predict=self.predict
        p=protocol()
        self.proposal_tilt=p.get('proposal_tilts',[10.,10.,10.,10.])[candidate] if capture else 10.
    def capture_action(self,module,args):self.action_full=args[0].detach()
    def capture_rtg(self,module,args):self.rtg_full=args[0].detach()
    def close(self):
        for handle in self.handles:handle.remove()
        self.behavior.predict=self.original
    def _scores(self,kind,feature,raw,tilt=0.):
        temperature=self.behavior.action_temperature if kind=='action' else 1.
        if self.heads is None:return raw/temperature+tilt
        if self.method=='probability_mix':
            left,right=self.heads
            a=left[kind](feature[None])[0]/temperature+tilt
            b=right[kind](feature[None])[0]/temperature+tilt
            return ((1-self.intensity)*torch.softmax(a,-1)+self.intensity*torch.softmax(b,-1)).clamp_min(1e-30).log()
        return self.heads[kind](feature[None])[0]/temperature+tilt
    def _sample(self,scores,kind,correspondences):
        noise=torch.zeros_like(scores);n=len(self.env.data_dict['agent'][0]);k=scores.shape[-1]
        for bi,corr in enumerate(correspondences):
            ids=np.flatnonzero((np.asarray(corr)>=0)&(np.arange(len(corr))!=0))
            generator=torch.Generator(device=scores.device).manual_seed(stable_seed(self.episode_seed,self.behavior.t,kind,bi))
            uniform=torch.rand((n,k),device=scores.device,dtype=scores.dtype,generator=generator).clamp(1e-12,1-1e-12)
            if self.target is not None:
                target_generator=torch.Generator(device=scores.device).manual_seed(stable_seed(self.episode_seed,self.candidate,self.behavior.t,kind,bi,'target'))
                uniform[self.target]=torch.rand(k,device=scores.device,dtype=scores.dtype,generator=target_generator).clamp(1e-12,1-1e-12)
            draws=-torch.log(-torch.log(uniform))
            if len(ids):noise[bi,torch.as_tensor(ids,device=scores.device)]=draws[torch.as_tensor(np.asarray(corr)[ids],device=scores.device)]
        return (scores+noise).argmax(-1).cpu().numpy()
    def _verify(self,motion_datas,batched):
        if self.parity_checked:return
        a,r=self.action_full,self.rtg_full;maximum=0.
        for bi,md in enumerate(motion_datas):
            sequential=self.behavior.model(md.clone().cuda(),eval=True)
            for key in ('action_preds','rtg_preds'):
                maximum=max(maximum,float((sequential[key]-batched[key][bi:bi+1]).abs().max()))
        self.action_full=a;self.rtg_full=r
        if maximum>.0005:raise RuntimeError(f'Batched reference inference differs from sequential logits: {maximum}')
        self.batch_parity_max_error=max(self.batch_parity_max_error,maximum)
        self.parity_checked=True
    def _forward(self,items):
        outputs=[];actions=[];returns=[]
        # Bound attention memory on the 8 GB laptop GPU. Both sequential
        # calibration and every experiment arm use the same microbatch policy.
        for start in range(0,len(items),2):
            outputs.append(self.behavior.model(Batch.from_data_list(items[start:start+2]).cuda(),eval=True))
            actions.append(self.action_full);returns.append(self.rtg_full)
        self.action_full=torch.cat(actions,dim=0);self.rtg_full=torch.cat(returns,dim=0)
        return {key:torch.cat([out[key] for out in outputs],dim=0) for key in outputs[0]}
    def predict(self,motion_datas,data_dict,correspondences):
        data_dict['agent_next_action']=np.zeros(len(data_dict['agent'][0]));data_dict['agent_next_rtg']=np.zeros(len(data_dict['agent'][0]))
        if not motion_datas:return data_dict
        keys=list(motion_datas);items=[motion_datas[key] for key in keys];corr=[np.asarray(correspondences[key]) for key in keys]
        length=self.behavior.cfg_dataset.train_context_length;agents=self.behavior.cfg_dataset.max_num_agents
        token=min(self.behavior.t,length-1);bins=self.behavior.cfg_dataset.rtg_discretization
        first=self._forward(items)
        self._verify(items,first)
        rfeatures=self.rtg_full.reshape(len(items),length,agents,-1)[:,token]
        raw_rtg=first['rtg_preds'][:,:,token].reshape(len(items),agents,bins,-1)[:,:,:,0]
        ramp=torch.linspace(0,1,bins,device=raw_rtg.device,dtype=raw_rtg.dtype)
        rscores=(raw_rtg+self.behavior.tilt*ramp).double();last_rfeature=None;last_location=None
        for bi,correspondence in enumerate(corr):
            match=np.flatnonzero(correspondence==self.target) if self.target is not None else []
            if len(match):
                ti=int(match[-1]);feature=rfeatures[bi,ti]
                tilt=self.intensity if self.method=='rtg_control' else self.proposal_tilt
                rscores[bi,ti]=self._scores('rtg',feature,raw_rtg[bi,ti],tilt*ramp).double()
                last_rfeature=feature.detach();last_location=(bi,ti)
        rdraw=self._sample(rscores,'rtg',corr)
        for bi,(md,correspondence) in enumerate(zip(items,corr)):
            ids=np.flatnonzero((correspondence>=0)&(np.arange(len(correspondence))!=0))
            if len(ids):
                values=torch.as_tensor(rdraw[bi,ids],device=md['agent'].rtgs.device,dtype=md['agent'].rtgs.dtype)
                md['agent'].rtgs[0,torch.as_tensor(ids,device=values.device),token,0]=values
                data_dict['agent_next_rtg'][correspondence[ids]]=rdraw[bi,ids]
        second=self._forward(items)
        afeatures=self.action_full.reshape(len(items),length,agents,-1)[:,token]
        action_raw=second['action_preds'][:,:,token];scores=action_raw/self.behavior.action_temperature
        scores=scores.clone();last_afeature=None
        for bi,correspondence in enumerate(corr):
            match=np.flatnonzero(correspondence==self.target) if self.target is not None else []
            if len(match):
                ti=int(match[-1]);feature=afeatures[bi,ti]
                target_scores=self._scores('action',feature,action_raw[bi,ti])
                if self.bias:
                    current=data_dict['agent'][-1][self.target];n=len(target_scores)
                    next_states=forward_k_disks(np.repeat(current[None],n,axis=0),np.arange(n),self.env.ctrl_sim_dset.V,.1,np.ones(n))
                    future=current[:2]+2.*next_states[:,2:4];ego_future=self.env.ego_state[:2]+2.*self.env.ego_state[2:4]
                    threat=np.exp(-.2*np.linalg.norm(future-ego_future,axis=1))
                    accel=np.linalg.norm(next_states[:,2:4]-current[2:4],axis=1)/.1
                    target_scores=target_scores+self.bias*torch.as_tensor(threat-.01*np.maximum(accel-7,0),device=scores.device,dtype=scores.dtype)
                scores[bi,ti]=target_scores;last_afeature=feature.detach()
        adraw=self._sample(scores,'action',corr)
        for bi,correspondence in enumerate(corr):
            ids=np.flatnonzero((correspondence>=0)&(np.arange(len(correspondence))!=0))
            data_dict['agent_next_action'][correspondence[ids]]=adraw[bi,ids]
        if self.capture and last_afeature is not None:
            self.features.append(last_afeature.cpu().float());self.actions.append(int(data_dict['agent_next_action'][self.target]))
            self.rtg_features.append(last_rfeature.cpu().float());self.rtg_labels.append(int(data_dict['agent_next_rtg'][self.target]))
        return data_dict
