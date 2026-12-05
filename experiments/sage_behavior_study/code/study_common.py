import hashlib,json,os,pathlib,pickle,sys,time
import numpy as np
ROOT=pathlib.Path('D:/scenario-dreamer') if os.name=='nt' else pathlib.Path('/mnt/d/scenario-dreamer')
STORE=ROOT/'experiments/sage_latent_study'
SOURCE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
for name in ('PROJECT_ROOT','SCRATCH_ROOT','DATASET_ROOT'):os.environ[name]=str(ROOT).replace('\\','/')
os.environ['CONFIG_PATH']=str(ROOT/'cfgs').replace('\\','/');os.environ['MPLBACKEND']='Agg';os.environ['WANDB_MODE']='disabled'
import torch
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.data import Batch
from utils.data_container import ScenarioDreamerData
from utils.pyg_helpers import get_edge_index_complete_graph,get_edge_index_bipartite
from utils.data_helpers import normalize_scene,unnormalize_latents
from utils.train_helpers import set_latent_stats


def save_json(path,data):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp');temp.write_text(json.dumps(data,indent=2,default=float)+'\n',encoding='utf-8');temp.replace(path)


def sha256(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def config():
    with initialize_config_dir(version_base=None,config_dir=str(ROOT/'cfgs')):
        cfg=compose(config_name='config',overrides=['dataset_name=waymo','model_name=ldm','ldm.model.num_l2l_blocks=3'])
    for sub in (cfg.ae,cfg.ldm):OmegaConf.set_struct(sub,False);sub.dataset_name='waymo'
    return cfg


def seed_all(seed):
    import random
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def configure_torch():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.benchmark=False


def load_ae(cfg):
    from nn_modules.autoencoder import AutoEncoder
    path=ROOT/'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt'
    ckpt=torch.load(str(path),map_location='cpu',mmap=True,weights_only=False)
    model=AutoEncoder(cfg.ae.model)
    model.load_state_dict({k[6:]:v for k,v in ckpt['state_dict'].items() if k.startswith('model.')},strict=True)
    model.eval().cuda()
    for p in model.parameters():p.requires_grad_(False)
    return model


def decode(model,za,zl,data,c):
    a,l,classes,_,conn=model.forward_decoder(za,zl,data);a=a.clamp(-1,1)
    s=torch.stack([a[:,0]*c.fov/2,a[:,1]*c.fov/2,
        (a[:,2]+1)/2*(c.max_speed-c.min_speed)+c.min_speed,a[:,3],a[:,4],
        (a[:,5]+1)/2*(c.max_length-c.min_length)+c.min_length,
        (a[:,6]+1)/2*(c.max_width-c.min_width)+c.min_width],dim=1)
    lane=torch.stack([(l[:,:,0].clamp(-1000,1000)+1)/2*(c.max_lane_x-c.min_lane_x)+c.min_lane_x,
                       (l[:,:,1].clamp(-1000,1000)+1)/2*(c.max_lane_y-c.min_lane_y)+c.min_lane_y],dim=-1)
    return s,lane,classes,conn


def graph(nagents,nlanes,map_id=0,states=None,classes=None,lanes=None,conn=None,cfg=None):
    d=ScenarioDreamerData();d['num_agents']=nagents;d['num_lanes']=nlanes;d['lg_type']=0;d['map_id']=map_id
    d['agent'].x=torch.empty(nagents,8);d['lane'].x=torch.empty(nlanes,24)
    d['agent','to','agent'].edge_index=get_edge_index_complete_graph(nagents)
    d['lane','to','lane'].edge_index=get_edge_index_complete_graph(nlanes)
    d['lane','to','agent'].edge_index=get_edge_index_bipartite(nlanes,nagents)
    if states is not None:
        c=cfg
        s,l=normalize_scene(states.copy(),lanes.copy(),**{k:getattr(c,k) for k in
            ('fov','min_speed','max_speed','min_length','max_length','min_width','max_width','min_lane_x','max_lane_x','min_lane_y','max_lane_y')})
        d['agent'].x=torch.as_tensor(s,dtype=torch.float32);d['agent'].type=torch.as_tensor(classes,dtype=torch.float32)
        d['lane'].x=torch.as_tensor(l,dtype=torch.float32);d['lane'].partition_mask=torch.zeros(nlanes,dtype=torch.bool)
        d['lane','to','lane'].type=torch.as_tensor(conn,dtype=torch.float32)
        for edge in [('agent','to','agent'),('lane','to','lane'),('lane','to','agent')]:
            d[edge].encoder_mask=torch.ones(d[edge].edge_index.shape[1],dtype=torch.bool)
    return Batch.from_data_list([d]).cuda()


def scene_arrays(decoded):
    return {'states':decoded[0].detach().cpu().numpy(),'lanes':decoded[1].detach().cpu().numpy(),
            'classes':decoded[2].detach().cpu().numpy()}


def initialize_protocol():
    path=STORE/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    files=sorted((ROOT/'metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles').glob('*.pkl'))
    # Known calibration examples are held in development, never test.
    known=[p for p in files if p.name in ('0_2.pkl','0_7.pkl')]
    remaining=[p for p in files if p not in known];rng=np.random.default_rng(481516);rng.shuffle(remaining)
    dev=known+remaining[:15-len(known)];test=remaining[15-len(known):]
    protocol={'version':'2026-11-30_v1','hypothesis':'Inference-time constrained latent steering improves controllability-realism tradeoff over unmodified and direct geometric/output controls.',
        'status':'preregistered_before_new_development_and_test_results',
        'static_dev_seeds':list(range(310000,310020)),'static_test_seeds':list(range(710000,710100)),
        'closed_dev':[p.name for p in dev],'closed_test':[p.name for p in test],
        'closed_source_hashes':{p.name:sha256(p) for p in files},
        'validation_weights':[.1,1.,10.],'steps':50,'latent_rms_budget':.35,'desired_approach_m':2.,
        'intensities':[0.,.25,.5,.75,1.],
        'static_methods':['baseline','geometric','random','latent_v1','latent_v2','output_mix','no_lane','no_shape'],
        'primary_closed_policy':'idm','primary_closed_seeds':[1001,2002],
        'primary_closed_variants':[['baseline',0.],['geometric',1.],['latent_v2',.5],['latent_v2',1.]],
        'transfer_closed_policy':'rl','transfer_closed_seeds':[3003],
        'transfer_closed_variants':[['baseline',0.],['geometric',1.],['latent_v2',1.]],
        'closed_steps':400,'dt':.1,'agent_scale':1.,'simulate_vehicles_only':False,
        'analyses':'Paired scene-level bootstrap CIs (10000 resamples). Average simulator seeds within scene before scene inference. No significance claim from treating intensities as independent.',
        'validation_rule':'Minimize mean requested position error + 5*raw infeasible fraction; weight fixed before test.',
        'failure_policy':'No redraws, no dropping unsuccessful edits. Report ineligible scenes, backtracking and fallback explicitly.',
        'interpretation':'Static proximity/feasibility does not establish closed-loop adversariality. No LMC guarantee or expert training claim.'}
    save_json(path,protocol);return protocol
