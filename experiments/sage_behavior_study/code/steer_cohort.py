"""Develop on fixed seeds, freeze selection, then run paired held-out edits."""
import argparse,copy,csv,json,pickle,time
from study_common import *
from study_methods import *


def target_for(base,anchor=None):
    vehicles=np.flatnonzero(base['classes']==0)
    if len(vehicles)<2:return None
    if anchor is None:anchor=int(vehicles[np.argmin(np.linalg.norm(base['states'][vehicles,:2],axis=1))])
    others=vehicles[vehicles!=anchor]
    if not len(others):return None
    target=int(others[np.argmin(np.linalg.norm(base['states'][others,:2]-base['states'][anchor,:2],axis=1))])
    vector=base['states'][target,:2]-base['states'][anchor,:2];distance=np.linalg.norm(vector)
    desired=base['states'][target,:2]-vector/max(distance,1e-8)*min(2.,distance*.25)
    return anchor,target,desired


def edit_case(model,cfg,payload,weight,methods,intensities,steps,budget,residual_source=None,target_spec=None):
    za=torch.as_tensor(payload['za'],device='cuda');zl=torch.as_tensor(payload['zl'],device='cuda')
    n=len(za);nl=len(zl);data=graph(n,nl,payload.get('map_id',0))
    with torch.no_grad():decoded0=decode(model,za,zl,data,cfg.ae.dataset)
    # Static samples decode original LDM latents. Closed-loop inputs use the AE
    # encoder; transfer decoder residuals to the source so zero intensity is
    # exactly the original simulation environment, not an AE reconstruction.
    base=copy.deepcopy(residual_source if residual_source is not None else payload['base'])
    base_tensor=torch.as_tensor(base['states'],device='cuda',dtype=torch.float32)
    base_lanes=torch.as_tensor(base['lanes'],device='cuda',dtype=torch.float32)
    def callback(z):
        raw=decode(model,z,zl,data,cfg.ae.dataset)
        s=base_tensor+raw[0]-decoded0[0]
        lanes=base_lanes+raw[1]-decoded0[1]
        return s,lanes
    def numpy_decode(z):
        with torch.no_grad():
            raw=decode(model,z,zl,data,cfg.ae.dataset)
            return {'states':(base_tensor+raw[0]-decoded0[0]).cpu().numpy(),
                    'lanes':(base_lanes+raw[1]-decoded0[1]).cpu().numpy(),
                    'classes':raw[2].cpu().numpy()}
    spec=target_spec or target_for(base)
    if spec is None:
        return [{'method':m,'intensity':w,'eligible':False,'scene':copy.deepcopy(base),
                 'reason':'fewer_than_two_vehicle_actors','effective_scale':0.} for m in methods for w in intensities],[]
    anchor,target,desired=spec;desired_tensor=torch.as_tensor(desired,device='cuda',dtype=torch.float32)
    endpoints={};costs={}
    for name,penalty,ablation in [('latent_v1',0.,None),('latent_v2',weight,None),('no_lane',weight,'no_lane'),('no_shape',weight,'no_shape')]:
        if name in methods or (name=='latent_v2' and 'output_mix' in methods):
            start=time.time();endpoints[name]=optimize_latent(za,callback,target,desired_tensor,anchor,penalty,steps,budget,ablation=ablation)
            costs[name]=time.time()-start
    if 'random' in methods:
        endpoint=endpoints.get('latent_v2')
        if endpoint is None:endpoint=za
        direction=torch.randn_like(za[target]);direction/=direction.norm().clamp_min(1e-8)
        random=za.clone();random[target]+=direction*(endpoint[target]-za[target]).norm();endpoints['random']=random
    optimized_output=numpy_decode(endpoints['latent_v2']) if 'output_mix' in methods else None
    results=[]
    original_pairs=collision_pairs(base)
    for method in methods:
        for w in intensities:
            started=time.time()
            if method=='baseline' or w==0:
                raw=copy.deepcopy(base)
            elif method=='geometric':raw=geometric_candidate(base,target,desired,w)
            elif method=='output_mix':
                raw={'states':base['states']+w*(optimized_output['states']-base['states']),
                     'lanes':base['lanes']+w*(optimized_output['lanes']-base['lanes']),
                     'classes':base['classes'].copy()}
                heading=raw['states'][:,3:5];raw['states'][:,3:5]=heading/np.maximum(np.linalg.norm(heading,axis=1,keepdims=True),1e-8)
            else:raw=numpy_decode(za+w*(endpoints[method]-za))
            raw_check=feasibility(raw,base,target,anchor)
            guard=method in ('geometric','latent_v2','output_mix','no_lane','no_shape')
            scene,scale=repair_candidate(raw,base,target,anchor) if guard else (raw,1.)
            check=feasibility(scene,base,target,anchor)
            requested=base['states'][target,:2]+w*(desired-base['states'][target,:2])
            distance=float(np.linalg.norm(scene['states'][target,:2]-scene['states'][anchor,:2]))
            error=float(np.linalg.norm(scene['states'][target,:2]-requested))
            base_dist=np.linalg.norm(base['states'][target,:2]-base['states'][anchor,:2])
            desired_move=float(np.linalg.norm(requested-base['states'][target,:2]))
            row={'method':method,'intensity':w,'eligible':True,'anchor':anchor,'target':target,
                'requested_position_error_m':error,'target_center_distance_m':distance,
                'achieved_approach_m':float(base_dist-distance),'requested_approach_m':desired_move,
                'attainment':float((base_dist-distance)/max(desired_move,1e-8)) if w else 1.,
                'target_lane_distance_m':float(lane_distance(scene['states'][target:target+1,:2],base['lanes'])[0]),
                'actor_drift_mean_m':float(np.linalg.norm(scene['states'][:,:2]-base['states'][:,:2],axis=1).mean()),
                'shape_change_max_fraction':check['max_dimension_fraction'],
                'heading_change_max_rad':check['max_heading_change_rad'],
                'raw_feasible':raw_check['feasible'],'feasible':check['feasible'],
                'raw_violations':raw_check['violations'],'violations':check['violations'],
                'new_vehicle_collision_pairs':len(collision_pairs(scene)-original_pairs),
                'baseline_vehicle_collision_pairs':len(original_pairs),'effective_scale':scale,
                'decode_guard_seconds':time.time()-started,'endpoint_seconds':costs.get(method,costs.get('latent_v2',0.) if method=='output_mix' else 0.),
                'scene':scene}
            results.append(row)
    return results,{'anchor':anchor,'target':target,'desired':desired.tolist()}


def run_validation(model,cfg,protocol):
    path=STORE/'frozen_selection.json'
    if path.exists():return json.loads(path.read_text())
    records=[]
    for weight in protocol['validation_weights']:
        path_w=STORE/'development'/f'weight_{weight}.json'
        if path_w.exists():records+=json.loads(path_w.read_text())['rows'];continue
        rows=[]
        for seed in protocol['static_dev_seeds']:
            seed_all(seed+991)
            with (STORE/'cohort/dev'/f'{seed}.pkl').open('rb') as f:payload=pickle.load(f)
            results,_=edit_case(model,cfg,payload,weight,['latent_v2'],[1.],protocol['steps'],protocol['latent_rms_budget'])
            for row in results:
                row.pop('scene');row.update({'seed':seed,'weight':weight});rows.append(row)
            save_json(STORE/'progress.json',{'stage':'development','weight':weight,'completed':len(rows),'total':20})
            print('DEVELOPMENT',weight,seed,flush=True)
        save_json(path_w,{'rows':rows});records+=rows
    scores={}
    for weight in protocol['validation_weights']:
        group=[r for r in records if r['weight']==weight and r['eligible']]
        scores[str(weight)]=float(np.mean([r['requested_position_error_m']+5*(not r['raw_feasible']) for r in group]))
    chosen=min(protocol['validation_weights'],key=lambda w:scores[str(w)])
    selection={'weight':chosen,'validation_scores':scores,'frozen_before_test':True,'protocol_sha256':sha256(STORE/'protocol.json'),
               'selection_rule':protocol['validation_rule'],'time_unix':time.time()}
    save_json(path,selection);print('SELECTION_FROZEN',selection,flush=True);return selection


def evaluate_test(model,cfg,protocol,selection):
    methods=protocol['static_methods'];weights=protocol['intensities'];out=STORE/'static_test';out.mkdir(parents=True,exist_ok=True)
    for index,seed in enumerate(protocol['static_test_seeds']):
        destination=out/f'{seed}.pkl'
        if destination.exists():continue
        with (STORE/'cohort/test'/f'{seed}.pkl').open('rb') as f:payload=pickle.load(f)
        seed_all(seed+991)
        rows,spec=edit_case(model,cfg,payload,selection['weight'],methods,weights,protocol['steps'],protocol['latent_rms_budget'])
        with destination.with_suffix('.tmp').open('wb') as f:pickle.dump({'seed':seed,'target_spec':spec,'rows':rows},f)
        destination.with_suffix('.tmp').replace(destination)
        progress={'stage':'static_test','completed':index+1,'total':len(protocol['static_test_seeds']),'seed':seed}
        save_json(STORE/'progress.json',progress);print(json.dumps(progress),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['validate','test'],required=True);args=parser.parse_args()
    configure_torch();protocol=initialize_protocol();cfg=config();model=load_ae(cfg)
    if args.stage=='validate':run_validation(model,cfg,protocol)
    else:
        path=STORE/'frozen_selection.json'
        if not path.exists():raise RuntimeError('No frozen development selection')
        evaluate_test(model,cfg,protocol,json.loads(path.read_text()))


if __name__=='__main__':main()
