import argparse,json,os,pickle,time
import torch
from study_common import ROOT,configure_torch,save_json,sha256
from behavior_protocol import protocol,BEHAVIOR_STORE
from behavior_lora import merged_head
from behavior_rollout import make_environment,run_episode,stable_seed
from behavior_incremental import IncrementalTargetIntervention
from build_behavior_reference import build_reference


def verify_heldout_lock():
    lock = BEHAVIOR_STORE / 'heldout_started.json'
    digests = {'protocol_sha256': sha256(BEHAVIOR_STORE / 'protocol.json'),
               'real_sha256': sha256(BEHAVIOR_STORE / 'experts/real.pt'),
               'adv_sha256': sha256(BEHAVIOR_STORE / 'experts/adv.pt')}
    if not lock.exists():
        prepared = lock.with_name(f'{lock.name}.{os.getpid()}.pending')
        save_json(prepared, {**digests, 'time_unix': time.time(),
                             'no_further_training_or_selection_on_test': True})
        try:
            # Publish a complete record once, even when shards start together.
            os.link(prepared, lock)
        except FileExistsError:
            pass
        finally:
            prepared.unlink()
    recorded = json.loads(lock.read_text(encoding='utf-8'))
    if any(recorded.get(key) != value for key, value in digests.items()):
        raise RuntimeError('Protocol or trained expert changed after held-out evaluation started')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--policy',choices=['idm','rl'],required=True)
    parser.add_argument('--split',choices=['validation','test'],default='test')
    parser.add_argument('--suite',choices=['primary','robustness','long'],default='primary')
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args();configure_torch();torch.set_num_threads(1);p=protocol()
    if not (BEHAVIOR_STORE/'training_summary.json').exists():raise RuntimeError('Expert training is incomplete')
    real=torch.load(str(BEHAVIOR_STORE/'experts/real.pt'),map_location='cpu',weights_only=False)
    adv=torch.load(str(BEHAVIOR_STORE/'experts/adv.pt'),map_location='cpu',weights_only=False)
    for expert in (real,adv):
        if expert['protocol_sha256']!=sha256(BEHAVIOR_STORE/'protocol.json'):
            raise RuntimeError('Expert was trained under a different protocol')
    if args.split=='test':
        verify_heldout_lock()
    if args.suite!='primary' and (args.policy!='idm' or args.split!='test'):
        raise ValueError('Robustness/long suites are prespecified IDM test subsets')
    names=(p[args.split+'_scenes'] if args.suite=='primary' else p[args.suite+'_scenes'])[args.shard::args.shards]
    variants=(p['primary_variants'] if args.policy=='idm' else p['transfer_variants']) if args.suite=='primary' else p[args.suite+'_variants']
    seeds=(p['test_seeds'] if args.policy=='idm' else [p['transfer_seed']]) if args.suite=='primary' else p['robustness_seeds'] if args.suite=='robustness' else p['test_seeds']
    horizon=p['long_rollout_steps'] if args.suite=='long' else p['test_rollout_steps']
    cfg,env,ego=make_environment(args.policy,p['reference_rollout_steps'])
    reference=torch.nn.ModuleDict({'action':env.behaviour_model.model.decoder.predict_action,'rtg':env.behaviour_model.model.decoder.predict_rtg})
    heads={w:merged_head(reference,real['adapter'],adv['adapter'],w) for w in (0.,.5,1.)}
    done=0;total=len(names)*len(seeds)*len(variants)
    for scene in names:
        context=build_reference(env,ego,scene,p)
        for seed in seeds:
            # Predetermined balanced order per source scene/seed, so ordering
            # cannot be chosen based on a favorable result.
            order=list(variants);generator=torch.Generator().manual_seed(stable_seed(scene,seed,'order'))
            order=[order[i] for i in torch.randperm(len(order),generator=generator).tolist()]
            for method,intensity in order:
                key=method+('_'+str(intensity) if intensity is not None else '')
                folder=BEHAVIOR_STORE/'evaluation'/args.split if args.suite=='primary' else BEHAVIOR_STORE/'evaluation'/args.suite
                dest=folder/args.policy/str(seed)/f'{scene[:-4]}__{key}.pt'
                if dest.exists():done+=1;continue
                head=heads[float(intensity)] if method=='weight_mix' else (heads[0.],heads[1.]) if method=='probability_mix' else None
                episode_seed=stable_seed('heldout_behavior',args.policy,seed,scene)
                result=run_episode(env,ego,scene,episode_seed,heads=head,method=method,
                    intensity=float(intensity) if intensity is not None else 0.,capture=False,
                    intervention_class=IncrementalTargetIntervention,reference_context=context,rollout_steps=horizon)
                result['policy']=args.policy;result['replicate_seed']=seed
                result['suite']=args.suite;result['requested_horizon_steps']=horizon
                result['available_horizon_steps']=min(horizon,p['reference_rollout_steps']-result['window_start_step'])
                result['protocol_sha256']=sha256(BEHAVIOR_STORE/'protocol.json')
                dest.parent.mkdir(parents=True,exist_ok=True)
                torch.save(result,str(dest.with_suffix('.tmp')));dest.with_suffix('.tmp').replace(dest)
                done+=1
                progress={'stage':'behavior_evaluation','suite':args.suite,'split':args.split,'policy':args.policy,'shard':args.shard,
                          'completed':done,'total':total,'scene':scene,'method':method,'intensity':intensity,
                          'seconds':result['seconds'],'metrics':result['metrics']}
                save_json(BEHAVIOR_STORE/f'progress_eval_{args.suite}_{args.split}_{args.policy}_{args.shard}.json',progress)
                print(json.dumps(progress),flush=True)
    print('EVALUATION_SHARD_COMPLETE',args.policy,args.shard,done,total,flush=True)


if __name__=='__main__':main()
