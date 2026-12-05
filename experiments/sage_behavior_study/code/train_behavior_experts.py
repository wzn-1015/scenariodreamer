"""Offline hierarchical preference learning on frozen CtRL-Sim head features."""
import copy,itertools,json,random,time
import numpy as np
import torch
import torch.nn.functional as F
from study_common import ROOT,configure_torch,save_json,seed_all,sha256
from behavior_protocol import protocol,BEHAVIOR_STORE
from behavior_lora import adapted_head,adapter_state
from behavior_rollout import trajectory_metrics
from models.ctrl_sim import CtRLSim


def dataset(split,p,reference):
    records=[];groups={};pairs={role:[] for role in ('real','adv')}
    for scene in p[split+'_scenes']:
        candidates=[]
        for candidate in range(p['candidates_per_group']):
            path=BEHAVIOR_STORE/p.get('collection_folder','preferences')/split/f'{scene[:-4]}__candidate_{candidate}.pt'
            if not path.is_file():raise RuntimeError('Incomplete preference collection: '+str(path))
            record=torch.load(str(path),map_location='cpu',weights_only=False)
            if record.get('protocol_sha256')!=sha256(BEHAVIOR_STORE/'protocol.json'):
                raise RuntimeError('Preference data was produced under another protocol: '+str(path))
            if len(record['features'])==0:continue
            record['metrics']=trajectory_metrics(record,p['train_rollout_steps'])
            record['features']=record['features'].cuda();record['actions']=record['actions'].cuda()
            if len(record['rtg_features'])!=len(record['features']):raise RuntimeError('RTG/action trajectory feature mismatch')
            record['rtg_features']=record['rtg_features'].cuda();record['rtg_labels']=record['rtg_labels'].cuda()
            with torch.no_grad():
                logits=reference['action'](record['features'])
                record['reference_logps']=F.log_softmax(logits,dim=-1)
                rlogits=reference['rtg'](record['rtg_features'])
                ramp=torch.linspace(0,10,rlogits.shape[-1],device=rlogits.device)
                record['reference_rtg_logps']=F.log_softmax(rlogits+ramp,dim=-1)
                record['reference_sum']=(record['reference_logps'].gather(1,record['actions'][:,None]).sum()+record['reference_rtg_logps'].gather(1,record['rtg_labels'][:,None]).sum()).detach()
            idx=len(records);records.append(record);candidates.append(idx)
        groups[scene]=candidates
        for i,j in itertools.combinations(candidates,2):
            a,b=records[i]['metrics'],records[j]['metrics']
            for role,w in p['expert_preference_weights'].items():
                if a['feasible']!=b['feasible']:winner,loser=(i,j) if a['feasible'] else (j,i)
                elif a['feasible'] and b['feasible']:
                    ra=w*a['adversarial_reward']-(1-w)*a['realism_penalty']
                    rb=w*b['adversarial_reward']-(1-w)*b['realism_penalty']
                    if abs(ra-rb)<=p['pair_margin']:continue
                    winner,loser=(i,j) if ra>rb else (j,i)
                else:continue
                pairs[role].append({'scene':scene,'winner':winner,'loser':loser})
    return records,pairs,groups


def likelihood(head,record):
    logps=F.log_softmax(head['action'](record['features']),dim=-1)
    rlogits=head['rtg'](record['rtg_features']);ramp=torch.linspace(0,10,rlogits.shape[-1],device=rlogits.device)
    rlogps=F.log_softmax(rlogits+ramp,dim=-1)
    selected=logps.gather(1,record['actions'][:,None]).sum()+rlogps.gather(1,record['rtg_labels'][:,None]).sum()
    kl=((record['reference_logps'].exp()*(record['reference_logps']-logps)).sum(-1).mean()+
        (record['reference_rtg_logps'].exp()*(record['reference_rtg_logps']-rlogps)).sum(-1).mean())/2
    return selected-record['reference_sum'],kl


def pair_loss(head,records,pairs,beta,kl_weight):
    losses=[];accuracies=[];cache={}
    for pair in pairs:
        for idx in (pair['winner'],pair['loser']):
            if idx not in cache:cache[idx]=likelihood(head,records[idx])
        winner,kw=cache[pair['winner']];loser,kl=cache[pair['loser']]
        margin=beta*(winner-loser)
        losses.append(-F.logsigmoid(margin)+kl_weight*(kw+kl)/2)
        accuracies.append(float(margin.detach()>0))
    return torch.stack(losses).mean(),float(np.mean(accuracies))


def main():
    configure_torch();p=protocol();seed_all(1801)
    path=ROOT/'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt'
    model=CtRLSim.load_from_checkpoint(str(path),map_location='cpu').eval().cuda()
    for par in model.parameters():par.requires_grad_(False)
    reference=torch.nn.ModuleDict({'action':model.decoder.predict_action,'rtg':model.decoder.predict_rtg})
    before={k:v.detach().cpu().clone() for k,v in reference.state_dict().items()}
    train,train_pairs,train_groups=dataset('train',p,reference)
    val,val_pairs,val_groups=dataset('validation',p,reference)
    audit={'train_trajectories':len(train),'validation_trajectories':len(val),
        'train_pairs':{k:len(v) for k,v in train_pairs.items()},'validation_pairs':{k:len(v) for k,v in val_pairs.items()},
        'train_feasible_trajectories':sum(r['metrics']['feasible'] for r in train),
        'validation_feasible_trajectories':sum(r['metrics']['feasible'] for r in val),
        'train_scene_groups':len(train_groups),'validation_scene_groups':len(val_groups),
        'rewards':[{'scene':r['scene'],'candidate':r['candidate'],'metrics':r['metrics']} for r in train+val]}
    def disagreement(pairs):
        labels={role:{(min(r['winner'],r['loser']),max(r['winner'],r['loser'])):r['winner'] for r in values} for role,values in pairs.items()}
        common=set(labels['real'])&set(labels['adv'])
        return {'comparable':len(common),'opposing':sum(labels['real'][key]!=labels['adv'][key] for key in common)}
    audit['train_preference_disagreement']=disagreement(train_pairs)
    audit['validation_preference_disagreement']=disagreement(val_pairs)
    save_json(BEHAVIOR_STORE/'preference_data_audit.json',audit)
    for role in ('real','adv'):
        if not train_pairs[role] or not val_pairs[role]:
            raise RuntimeError(f'Cannot claim a trained {role} expert: missing training or validation preference pairs. See preference_data_audit.json')
    logs=[];experts={}
    for role in ('real','adv'):
        seed_all(1801);head=adapted_head(reference,p['rank'],1801)
        parameters=[v for v in head.parameters() if v.requires_grad]
        optimizer=torch.optim.AdamW(parameters,lr=p['learning_rate'],weight_decay=.01)
        grouped={scene:[pair for pair in train_pairs[role] if pair['scene']==scene] for scene in train_groups}
        grouped={k:v for k,v in grouped.items() if v};names=sorted(grouped)
        rng=random.Random(1801);best=float('inf');best_state=None;best_step=0;started=time.time()
        for step in range(p['train_steps']):
            minibatch=[rng.choice(grouped[rng.choice(names)]) for _ in range(p['batch_pairs'])]
            optimizer.zero_grad();loss,accuracy=pair_loss(head,train,minibatch,p['dpo_beta'],p['kl_weight'])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite expert loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
            if step%20==0 or step==p['train_steps']-1:
                with torch.no_grad():validation,va=pair_loss(head,val,val_pairs[role],p['dpo_beta'],0.)
                row={'role':role,'step':step+1,'train_loss':float(loss),'validation_pair_loss':float(validation),
                     'train_pair_accuracy':accuracy,'validation_pair_accuracy':va,'elapsed_seconds':time.time()-started}
                logs.append(row);print(json.dumps(row),flush=True)
                if float(validation)<best:best=float(validation);best_state=adapter_state(head);best_step=step+1
                save_json(BEHAVIOR_STORE/'training_log.json',{'rows':logs})
        if best_state is None:raise RuntimeError('No finite selected expert')
        norm=float(sum(v.square().sum() for name,v in best_state.items() if name.endswith('.B')).sqrt())
        if norm<=0:raise RuntimeError('Adapter did not train')
        expert={'role':role,'adapter':best_state,'rank':p['rank'],'selected_step':best_step,'validation_loss':best,
                'trainable_parameters':sum(v.numel() for v in parameters),'trained_B_norm':norm,
                'reference_checkpoint_sha256':sha256(path),'protocol_sha256':sha256(BEHAVIOR_STORE/'protocol.json')}
        expert['trained_B_norm_by_head']={kind:float(sum(v.square().sum() for name,v in best_state.items() if name.startswith(kind+'.') and name.endswith('.B')).sqrt()) for kind in ('action','rtg')}
        destination=BEHAVIOR_STORE/'experts'/f'{role}.pt';destination.parent.mkdir(parents=True,exist_ok=True)
        torch.save(expert,str(destination));experts[role]={k:v for k,v in expert.items() if k!='adapter'}
    for key,value in reference.state_dict().items():torch.testing.assert_close(value.cpu(),before[key],rtol=0,atol=0)
    save_json(BEHAVIOR_STORE/'training_summary.json',{'experts':experts,'reference_unchanged':True,'test_evaluated_during_training':False})
    print('TWO_PREFERENCE_BRANCHES_TRAINING_FINISHED_VALIDATION_RECORDED',flush=True)


if __name__=='__main__':main()
