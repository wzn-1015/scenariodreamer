import argparse,json,pickle,time
from study_common import configure_torch,save_json,sha256,ROOT
from behavior_protocol import protocol,BEHAVIOR_STORE
from behavior_rollout import make_environment,run_episode,stable_seed
from behavior_incremental import IncrementalTargetIntervention
from build_behavior_reference import build_reference
import torch


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['train','validation'],required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--limit',type=int,default=0);parser.add_argument('--candidates',type=int,default=0)
    args=parser.parse_args();configure_torch();p=protocol()
    names=p[args.split+'_scenes'][args.shard::args.shards]
    if args.limit:names=names[:args.limit]
    count=args.candidates or p['candidates_per_group']
    path=ROOT/'checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt';digest=sha256(path)
    if digest!='8ed2d3a0546a06907f797224492c44b38013ae804af1de0fe9991814d12d0062':raise RuntimeError('Official CtRL-Sim checkpoint hash mismatch')
    save_json(BEHAVIOR_STORE/'checkpoint_verification.json',{'ctrl_sim_sha256':digest})
    cfg,env,ego=make_environment('idm',p['reference_rollout_steps'])
    out=BEHAVIOR_STORE/p.get('collection_folder','preferences')/args.split;out.mkdir(parents=True,exist_ok=True)
    for scene in names:
        context=build_reference(env,ego,scene,p)
        for candidate in range(count):
            dest=out/f'{scene[:-4]}__candidate_{candidate}.pt'
            if dest.exists():continue
            if context['selection']['target'] is None:
                result={'scene':scene,'candidate':candidate,'target':None,'features':torch.empty(0,256),
                        'actions':torch.empty(0,dtype=torch.long),'rtg_features':torch.empty(0,256),
                        'rtg_labels':torch.empty(0,dtype=torch.long),'seconds':0.,
                        'derived_no_target_record':True,'metrics':{'eligible':False,'reason':'no_valid_moving_interaction_context'}}
            else:
                result=run_episode(env,ego,scene,stable_seed(p['candidate_seed'],scene),candidate=candidate,
                    bias=p['proposal_biases'][candidate],capture=True,intervention_class=IncrementalTargetIntervention,
                    reference_context=context,rollout_steps=p['train_rollout_steps'])
            if len(result['features'])!=len(result['rtg_features']):raise RuntimeError('Joint likelihood feature alignment failed')
            result['protocol_sha256']=sha256(BEHAVIOR_STORE/'protocol.json')
            result['source_sha256']=sha256(ROOT/'metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles'/scene)
            torch.save(result,str(dest.with_suffix('.tmp')));dest.with_suffix('.tmp').replace(dest)
            metrics={'stage':'preference_collection','split':args.split,'shard':args.shard,'scene':scene,
                     'candidate':candidate,'feature_steps':len(result['features']),'seconds':result['seconds'],'metrics':result['metrics']}
            save_json(BEHAVIOR_STORE/f'progress_collect_{args.split}_{args.shard}.json',metrics)
            print(json.dumps(metrics),flush=True)


if __name__=='__main__':main()
