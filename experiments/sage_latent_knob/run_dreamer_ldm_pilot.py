"""Actual official Scenario Dreamer LDM sampling + SAGE-inspired latent knob.

Uses the user's existing D:/scenario-dreamer code, environment and checkpoints.
All writes go to this experiment directory, without touching existing results.
"""
import argparse,csv,gc,hashlib,io,json,os,pathlib,pickle,sys,time
import numpy as np
import torch
from latent_knob import optimize_endpoint,interpolate_latents

HERE=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path('D:/scenario-dreamer') if os.name=='nt' else pathlib.Path('/mnt/d/scenario-dreamer')
sys.path.insert(0,str(ROOT))
for name in ('PROJECT_ROOT','SCRATCH_ROOT','DATASET_ROOT'):os.environ[name]=str(ROOT).replace('\\','/')
os.environ['CONFIG_PATH']=str(ROOT/'cfgs').replace('\\','/')
os.environ['MPLBACKEND']='Agg';os.environ['WANDB_MODE']='disabled'
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from eval import load_ldm_for_inference
from utils.train_helpers import set_latent_stats
from utils.data_helpers import unnormalize_latents
from utils.metrics_helpers import compute_collision_rate
from shapely.geometry import Polygon


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def decode_physical(model,agent,lane,data,c):
    a,l,types,lt,conn=model.autoencoder.model.forward_decoder(agent,lane,data)
    a=a.clamp(-1,1)
    states=torch.stack([a[:,0]*c.fov/2,a[:,1]*c.fov/2,
        (a[:,2]+1)/2*(c.max_speed-c.min_speed)+c.min_speed,a[:,3],a[:,4],
        (a[:,5]+1)/2*(c.max_length-c.min_length)+c.min_length,
        (a[:,6]+1)/2*(c.max_width-c.min_width)+c.min_width],dim=1)
    lanes=torch.stack([(l[:,:,0]+1)/2*(c.max_lane_x-c.min_lane_x)+c.min_lane_x,
                       (l[:,:,1]+1)/2*(c.max_lane_y-c.min_lane_y)+c.min_lane_y],dim=-1)
    return states,lanes,types,conn


def box(s):
    x,y,_,c,si,length,width=s
    rotation=np.array([[c,-si],[si,c]])/max(np.hypot(c,si),1e-8)
    return Polygon(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[length/2,width/2] @ rotation.T+[x,y])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--seed',type=int,default=20261130)
    parser.add_argument('--steps',type=int,default=40)
    parser.add_argument('--budget',type=float,default=.35)
    args=parser.parse_args()
    out=HERE/'outputs/sage_ldm_pilot';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed);np.random.seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    checkpoint=ROOT/'checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt'
    print('Stage 1/3: verify existing official Scenario Dreamer Waymo checkpoints.',flush=True)
    expected='06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5'
    if checkpoint.stat().st_size!=13068645146:raise RuntimeError('Incomplete LDM checkpoint')
    digest=sha256(checkpoint)
    if digest!=expected:raise RuntimeError('Official LDM SHA256 mismatch')
    ae_path=ROOT/'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt'
    ae_hash=sha256(ae_path)
    if ae_hash!='3c3033a107de727ca1c2399a8e0df107e5eb1a84bce3d7e18cc2e01698ccf6ac':
        raise RuntimeError('Official Waymo AE SHA256 mismatch')
    print('Both official checkpoint hashes verified.',flush=True)
    with initialize_config_dir(version_base=None,config_dir=str(ROOT/'cfgs')):
        cfg=compose(config_name='config',overrides=['dataset_name=waymo','model_name=ldm','ldm.model.num_l2l_blocks=3'])
    for sub in (cfg.ldm,cfg.ae):
        OmegaConf.set_struct(sub,False);sub.dataset_name='waymo'
    cfg.ldm=set_latent_stats(cfg.ldm)
    print('Stage 2/3: strict LDM load; restore official EMA once and freeze weights.',flush=True)
    model=load_ldm_for_inference(str(checkpoint),cfg.ldm,cfg.ae).eval()
    params=list(model.diff_model.parameters());shadows=model.ema.shadow_params
    if len(params)!=len(shadows):raise RuntimeError('EMA alignment mismatch')
    with torch.no_grad():
        for parameter,shadow in zip(params,shadows):
            if parameter.shape!=shadow.shape:raise RuntimeError('EMA tensor shape mismatch')
            parameter.copy_(shadow)
    ema_count=len(shadows);del params,shadows
    model.ema=None;gc.collect()
    model=model.cuda()
    for p in model.parameters():p.requires_grad_(False)
    OmegaConf.save(cfg,out/'resolved_config.yaml')
    print('Stage 3/3: ACTUAL 100-step diffusion generation and paired controls.',flush=True)
    rows=[];skipped=[];examples={};timings=[]
    for sample in range(args.samples):
        seed=args.seed+sample;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        dset,_=model._initialize_pyg_dset('initial_scene',1,1)
        data=next(iter(DataLoader(dset,batch_size=1,shuffle=False))).cuda()
        start=time.time()
        with torch.no_grad():
            za,zl=model.diff_model(data,mode='initial_scene')
            za,zl=unnormalize_latents(za,zl,cfg.ldm.dataset.agent_latents_mean,
                cfg.ldm.dataset.agent_latents_std,cfg.ldm.dataset.lane_latents_mean,cfg.ldm.dataset.lane_latents_std)
            decoded=decode_physical(model,za,zl,data,cfg.ldm.dataset)
        timings.append(time.time()-start)
        base_states,base_lanes,base_types,base_conn=decoded
        base=base_states.cpu().numpy();base_l=base_lanes.cpu().numpy();base_c=base_types.cpu().numpy()
        np.savez_compressed(out/f'latent_seed_{seed}.npz',agent_latents=za.cpu().numpy(),lane_latents=zl.cpu().numpy())
        def save_scene(states,lanes,classes,conn,method,intensity):
            scene={'agent_states':states,'road_points':lanes,'agent_types':np.eye(3)[classes],
                'road_connection_types':conn,'num_agents':len(states),'num_lanes':len(lanes),
                'map_id':int(data.map_id[0]),'lg_type':0}
            with (out/f'seed_{seed}_{method}_{intensity:.2f}.pkl').open('wb') as f:pickle.dump(scene,f)
            return scene
        save_scene(base,base_l,base_c,base_conn.cpu().numpy(),'original_ldm',0.)
        vehicles=np.flatnonzero(base_c==0)
        if len(vehicles)<2:
            skipped.append({'seed':seed,'reason':'Fewer than two generated vehicles; no approach target.'})
            print('SKIP target steering:',seed,flush=True);continue
        # Generated scenes have no ego identity: choose anchor nearest origin.
        anchor=int(vehicles[np.argmin(np.linalg.norm(base[vehicles,:2],axis=1))])
        other=vehicles[vehicles!=anchor]
        actor=int(other[np.argmin(np.linalg.norm(base[other,:2]-base[anchor,:2],axis=1))])
        delta=base_states[actor,:2]-base_states[anchor,:2];distance=float(delta.norm())
        target=base_states[actor,:2]-delta/delta.norm().clamp_min(1e-8)*min(2.,distance*.25)
        callback=lambda z:decode_physical(model,z,zl,data,cfg.ldm.dataset)[:2]
        opt_start=time.time()
        endpoint=optimize_endpoint(za,callback,actor,target,steps=args.steps,budget=args.budget,anchor_actor=anchor)
        with torch.no_grad():end=decode_physical(model,endpoint,zl,data,cfg.ldm.dataset)
        opt_seconds=time.time()-opt_start
        torch.manual_seed(seed+10000);direction=torch.randn_like(za[actor]);direction/=direction.norm().clamp_min(1e-8)
        random=za.clone();random[actor]+=direction*(endpoint[actor]-za[actor]).norm()
        for method,w in [(m,w) for m in ('latent','output_mix','random_latent') for w in [0.,.25,.5,.75,1.]]:
            with torch.no_grad():
                if method=='output_mix':
                    states=base_states+w*(end[0]-base_states);lanes=base_lanes+w*(end[1]-base_lanes)
                    heading=states[:,3:5];states[:,3:5]=heading/heading.norm(dim=1,keepdim=True).clamp_min(1e-8)
                    classes=base_types;conn=base_conn
                else:
                    latent=interpolate_latents(za,endpoint if method=='latent' else random,w)
                    states,lanes,classes,conn=decode_physical(model,latent,zl,data,cfg.ldm.dataset)
            s=states.cpu().numpy();l=lanes.cpu().numpy();c=classes.cpu().numpy()
            if not np.isfinite(s).all() or not np.isfinite(l).all():raise RuntimeError('Nonfinite decoded result')
            boxes=[box(x) for x in s[c==0]]
            collision=float(compute_collision_rate([{'vehicles':s[c==0]}]))
            row={'seed':seed,'method':method,'intensity':w,'num_agents':len(s),'anchor':anchor,'target_actor':actor,
                'target_center_distance_m':float(np.linalg.norm(s[actor,:2]-s[anchor,:2])),
                'requested_position_error_m':float(np.linalg.norm(s[actor,:2]-(base[actor,:2]+w*(target.cpu().numpy()-base[actor,:2])))),
                'target_box_clearance_m':float(box(s[actor]).distance(box(s[anchor]))),
                'vehicle_collision_rate_official':collision,
                'vehicle_obb_intersecting_pairs':sum(a.intersection(b).area>0 for i,a in enumerate(boxes) for b in boxes[i+1:]),
                'target_lane_point_distance_m':float(np.linalg.norm(s[actor,None,None,:2]-base_l,axis=-1).min()),
                'actor_xy_drift_mean_m':float(np.linalg.norm(s[:,:2]-base[:,:2],axis=1).mean()),
                'anchor_xy_drift_m':float(np.linalg.norm(s[anchor,:2]-base[anchor,:2])),
                'lane_point_drift_mean_m':float(np.linalg.norm(l-base_l,axis=-1).mean()),
                'class_change_count':int(np.sum(c!=base_c)),
                'target_length_change_m':float(s[actor,5]-base[actor,5]),
                'target_width_change_m':float(s[actor,6]-base[actor,6]),
                'endpoint_optimization_seconds':opt_seconds}
            rows.append(row);scene=save_scene(s,l,c,conn.cpu().numpy(),method,w)
            if sample==0 and method=='latent':examples[w]=scene
        print(f'SAMPLE_DONE seed={seed}, agents={len(base)}, diffusion={timings[-1]:.2f}s, optimize={opt_seconds:.2f}s',flush=True)
    summary=[]
    for method,w in [(m,w) for m in ('latent','output_mix','random_latent') for w in [0.,.25,.5,.75,1.]]:
        group=[r for r in rows if r['method']==method and r['intensity']==w]
        if not group:continue
        item={'method':method,'intensity':w,'generated_scenes':len(group)}
        for key in rows[0]:
            if key not in ('seed','method','intensity','anchor','target_actor'):
                item[key+'_mean']=float(np.mean([r[key] for r in group]));item[key+'_std']=float(np.std([r[key] for r in group]))
        summary.append(item)
    report={'experiment':'SAGE-inspired latent interpolation on ACTUAL Scenario Dreamer LDM samples',
        'actual_ldm_sampling':True,'ldm_steps':int(cfg.ldm.model.n_diffusion_timesteps),
        'checkpoint_sha256':digest,'autoencoder_sha256':ae_hash,'ema_tensors_restored':ema_count,
        'project':str(ROOT),'python':sys.executable,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
        'seed':args.seed,'requested_samples':args.samples,'generated_samples':len(timings),
        'paired_eligible_samples':len(rows)//15,'skipped':skipped,'diffusion_seconds':timings,
        'rows':rows,'summary':summary,'training_performed':False,'LMC_guarantee':False,
        'source':'https://github.com/tongnie/SAGE',
        'limits':['Five generated seeds are a pilot, not a paper benchmark or significance test.',
                  'Static proximity steering; not closed-loop adversarial reward or attack success.',
                  'Nearest-origin generated vehicle is an anchor, not an identified ego.',
                  'Per-input optimized latent endpoints; no model/expert training.',
                  'Output mix shares optimized endpoints; it is an interpolation-space control.',
                  'Random control uses the same target actor and endpoint latent norm.']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for name,records in [('metrics.csv',rows),('summary.csv',summary)]:
        if records:
            with (out/name).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    print('\nACTUAL LDM PILOT RESULTS: method, intensity, scenes, center distance, lane sample distance, official collision rate',flush=True)
    for r in summary:print(r['method'],r['intensity'],r['generated_scenes'],round(r['target_center_distance_m_mean'],3),round(r['target_lane_point_distance_m_mean'],3),round(r['vehicle_collision_rate_official_mean'],4),flush=True)
    print('PILOT_COMPLETE',out,flush=True)


if __name__=='__main__':
    logdir=HERE/'outputs/sage_ldm_pilot';logdir.mkdir(parents=True,exist_ok=True)
    log=(logdir/'terminal.log').open('w',encoding='utf-8',buffering=1)
    class Tee(io.TextIOBase):
        def __init__(self,original):self.original=original
        def write(self,text):log.write(text);return self.original.write(text)
        def flush(self):log.flush();self.original.flush()
    sys.stdout=Tee(sys.stdout);sys.stderr=Tee(sys.stderr)
    main()
