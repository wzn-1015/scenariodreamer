import argparse,copy,json,pickle,time
from study_common import *
from study_methods import collision_pairs,feasibility
from steer_cohort import edit_case,target_for
from closed_adapter import crop_environment,apply_residual,global_scene_arrays


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['dev','test'],required=True);args=parser.parse_args()
    configure_torch();p=initialize_protocol();selection=json.loads((STORE/'frozen_selection.json').read_text());cfg=config();model=load_ae(cfg)
    variants=p['primary_closed_variants'];source=ROOT/'metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles'
    out=STORE/'closed_variants'/args.split;records=[]
    for index,name in enumerate(p['closed_'+args.split]):
        done=out/'metadata'/name.replace('.pkl','.json')
        if done.exists():records.append(json.loads(done.read_text()));continue
        original=pickle.load((source/name).open('rb'))
        if sha256(source/name)!=p['closed_source_hashes'][name]:raise RuntimeError('Source environment changed')
        seed_all(481516+index);payload,reason=crop_environment(original,model,cfg)
        case={'scene':name,'eligible':payload is not None,'reason':reason,'rows':[]}
        if payload is not None:
            results,_=edit_case(model,cfg,payload,selection['weight'],['baseline','geometric','latent_v2'],[0.,.5,1.],p['steps'],p['latent_rms_budget'],residual_source=payload['base'],target_spec=target_for(payload['base'],anchor=0))
        else:results=[]
        original_pairs=collision_pairs(global_scene_arrays(original))
        for method,w in variants:
            key=f'{method}_{w:.2f}';dest=out/key/'pickles'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if method=='baseline' or not payload:
                edited=copy.deepcopy(original);row={'method':method,'intensity':w,'eligible':payload is not None,'effective_scale':0. if payload is None else 1.}
            else:
                match=next(r for r in results if r['method']==method and r['intensity']==w)
                row={k:v for k,v in match.items() if k!='scene'}
                edited=apply_residual(original,match['scene'],payload)
                extra=collision_pairs(global_scene_arrays(edited))-original_pairs
                if extra:
                    # The crop guard cannot see actors outside its FOV. Enforce
                    # the same full-environment guard for BOTH editing methods.
                    edited=copy.deepcopy(original);row['effective_scale']=0.;row['global_collision_fallback']=True
            assert np.array_equal(edited['agents'][-1],original['agents'][-1])
            assert np.array_equal(edited['route'],original['route'])
            assert np.array_equal(edited['lanes'],original['lanes'])
            with dest.with_suffix('.tmp').open('wb') as f:pickle.dump(edited,f)
            dest.with_suffix('.tmp').replace(dest)
            case['rows'].append(row)
        save_json(done,case);records.append(case)
        progress={'stage':'closed_preparation','split':args.split,'completed':index+1,'total':len(p['closed_'+args.split])}
        save_json(STORE/'progress.json',progress);print(json.dumps(progress),flush=True)
    save_json(out/'manifest.json',{'split':args.split,'scenes':records,'source_map_ego_route_fixed':True,'residual_adapter':True})


if __name__=='__main__':main()
