"""Generate fresh pretrained LDM latents. Resume only completed per-seed artifacts."""
import argparse,gc,json,pathlib,pickle,time
from study_common import *


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['dev','test'],required=True);args=parser.parse_args()
    configure_torch();protocol=initialize_protocol()
    if args.split=='test' and not (STORE/'frozen_selection.json').is_file():raise RuntimeError('Test generation waits for frozen development selection')
    seeds=protocol['static_'+args.split+'_seeds'];out=STORE/'cohort'/args.split;out.mkdir(parents=True,exist_ok=True)
    pending=[s for s in seeds if not (out/f'{s}.pkl').is_file()]
    if not pending:print('COHORT_ALREADY_COMPLETE',args.split,len(seeds),flush=True);return
    from eval import load_ldm_for_inference
    cfg=config();cfg.ldm=set_latent_stats(cfg.ldm)
    checkpoint=ROOT/'checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt'
    verification=STORE/'checkpoint_verification.json'
    if not verification.is_file():
        digest=sha256(checkpoint)
        if digest!='06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5':raise RuntimeError('Official LDM hash mismatch')
        ae_digest=sha256(ROOT/'checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt')
        if ae_digest!='3c3033a107de727ca1c2399a8e0df107e5eb1a84bce3d7e18cc2e01698ccf6ac':raise RuntimeError('Official AE hash mismatch')
        save_json(verification,{'ldm_sha256':digest,'ae_sha256':ae_digest})
    print('STRICT_LOAD_START',flush=True)
    model=load_ldm_for_inference(str(checkpoint),cfg.ldm,cfg.ae).eval()
    with torch.no_grad():
        for p,shadow in zip(model.diff_model.parameters(),model.ema.shadow_params):
            if p.shape!=shadow.shape:raise RuntimeError('EMA shape mismatch')
            p.copy_(shadow)
    model.ema=None;gc.collect();model.cuda()
    for p in model.parameters():p.requires_grad_(False)
    for index,seed in enumerate(pending):
        seed_all(seed);start=time.time()
        dset,_=model._initialize_pyg_dset('initial_scene',1,1)
        from torch_geometric.loader import DataLoader
        data=next(iter(DataLoader(dset,batch_size=1,shuffle=False))).cuda()
        with torch.no_grad():
            za,zl=model.diff_model(data,mode='initial_scene')
            za,zl=unnormalize_latents(za,zl,cfg.ldm.dataset.agent_latents_mean,cfg.ldm.dataset.agent_latents_std,
                                     cfg.ldm.dataset.lane_latents_mean,cfg.ldm.dataset.lane_latents_std)
            decoded=decode(model.autoencoder.model,za,zl,data,cfg.ldm.dataset)
        payload={'seed':seed,'map_id':int(data.map_id[0]),'za':za.cpu().numpy(),'zl':zl.cpu().numpy(),
                 'base':scene_arrays(decoded),'conn':decoded[3].cpu().numpy(),'seconds':time.time()-start}
        if not np.isfinite(payload['base']['states']).all():raise RuntimeError('Nonfinite original LDM output')
        path=out/f'{seed}.pkl';temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:pickle.dump(payload,f)
        temp.replace(path)
        progress={'stage':'generation','split':args.split,'completed':len(seeds)-len(pending)+index+1,'total':len(seeds),'seed':seed,'sample_seconds':payload['seconds']}
        save_json(STORE/'progress.json',progress);print(json.dumps(progress),flush=True)
    print('COHORT_COMPLETE',args.split,len(seeds),flush=True)


if __name__=='__main__':main()
