from feasible_e1 import P,freeze,c,r,torch,load,save,np,pulse,Path,repair_background
from paired_e1 import forward_k_disks
from contextlib import contextmanager
import sys,inspect
Q=P.parent/"e1_v3"
B=P.parent/"e1_v2"
def sep(a,b,times):
    # signed separating-axis clearance for broadcast oriented boxes
    def axes(x):
        u=np.stack([np.cos(x[...,4]),np.sin(x[...,4])],-1)
        return np.stack([u,u[...,::-1]*[-1,1]],-2)
    A,D=axes(a),axes(b)
    axis=np.concatenate(np.broadcast_arrays(A,D),axis=-2)
    def rad(M,s):return (abs(axis@M.swapaxes(-2,-1))*s[...,None,5:7]).sum(-1)/2
    R=rad(A,a)+rad(D,b)
    dp=a[...,:2]-b[...,:2];dv=a[...,2:4]-b[...,2:4]
    return np.minimum.reduce([(abs((axis*(dp+t*dv)[...,None,:]).sum(-1))-R).max(-1) for t in times])

@contextmanager
def shield(env,j,horizon):
    model=env.behaviour_model
    orig=model.predict
    hist=[]
    def predict(motion,data,correspondence):
        res=orig(motion,data,correspondence)
        s=data["agent"][-1]
        v=env.ctrl_sim_dset.V
        act=res["agent_next_action"]
        f=forward_k_disks(s.copy(),act.copy(),v,env.dt,env.agent_active.copy())
        mask=env.agent_active.astype(bool)&~env.left_scene.astype(bool)&(env.scenario_dict["agent_types"][:,1]==1)&(s[:,7]==1)
        idx=np.flatnonzero(mask)
        allowed={int(k) for packet in motion for k in list(correspondence[packet])[1:]}
        times=[0.,horizon/2,horizon]
        u,w=np.triu_indices(len(idx),1)
        u,w=idx[u],idx[w]
        dist=sep(f[u],f[w],times)
        done=set()
        for l in np.argsort(dist):
            if dist[l]>=0:break
            a,b=int(u[l]),int(w[l])
            if sep(f[a],f[b],times)>=0:continue
            for i in sorted([a,b],key=lambda i:np.dot(f[i,:2]-f[b if i==a else a,:2],f[i,2:4])):
                if i==j or i not in allowed or i in done:continue
                cand=forward_k_disks(np.repeat(s[i:i+1],len(v),axis=0),np.arange(len(v)),v,env.dt,np.ones(len(v)))
                ok=(np.linalg.norm(cand[:,2:4]-s[i,2:4],axis=1)<=1.2)&(np.abs(np.angle(np.exp(1j*(cand[:,4]-s[i,4]))))<=.15)&(np.linalg.norm(cand[:,2:4],axis=1)<=45)
                ids=np.flatnonzero(ok)
                if not len(ids):continue
                peers=np.vstack([f[idx[idx!=i]],env.ego_state[None,:f.shape[1]]])
                opts=np.vstack([f[i],cand[ids]])
                loss=np.maximum(0,.02-sep(opts[:,None,:],peers[None,:,:],times)).sum(1)
                cost=loss[1:]+.03*np.linalg.norm(cand[ids,2:4]-f[i,2:4],axis=1)+.2*abs(cand[ids,4]-f[i,4])
                z=cost.argmin()
                if cost[z]+1e-6>=loss[0]:continue
                hist.append([int(env.t),i,int(act[i]),int(ids[z])])
                act[i]=ids[z];f[i]=cand[ids[z]];done.add(i)
                if sep(f[a],f[b],times)>=0:break
        return res
    model.predict=predict
    try:yield hist
    finally:model.predict=orig

def main():
    d=load(B/"plan.json")
    proto=d["protocol"]
    freeze(Q/"plan.json",dict(input=r.sha(B/"plan.json"),code=r.sha(Path(__file__)),primary="non_target_collision",checks=["valid_target","target_event","kinematics_ok","road_off_edge"],stages=["0.6s all 17 vs cached brake","0.3s all 17 if 0.6s changes actions and all traces pass execution"],paired=True))
    r.HERE=Q;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    manifest=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    for arm,h in [("long",.6),("short",.3)]:
        total=0;rows=[]
        for n,t in enumerate(d["tasks"],1):
            p=t["pool"];i=t["i"];j=t["j"]
            geo,_,lanes,frame,_=c.map_input(manifest[t["ordinal"]])
            key=r.key(p["scenario_id"],p["seed"],i)
            log=Q/"diag"/f"{arm}_{key}.json"
            with torch.no_grad(),repair_background(env,-1,proto["thresholds"]) as diag,pulse(env,j) as hist,shield(env,j,h) as edits:
                a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke",arm,proto)
            if not log.exists():save(log,dict(repair=diag,pulse=hist,edits=edits))
            assert a["status"]=="completed" and not a["evaluation_error"],str(a["failure"] or a["evaluation_error"])
            ref=load(B/"trajectories"/"smoke"/f"brake_{key}.json")
            for path,run in [(Q,a),(B,ref)]:assert r.sha(path/run["trace_relative"])==run["trajectory_sha256"]
            edits=load(log)["edits"]
            with np.load(Q/a["trace_relative"]) as z,np.load(B/ref["trace_relative"]) as b:
                assert np.array_equal(z["states"][0],b["states"][0]) and a["target"]==ref["target"]
                if not edits:assert np.array_equal(z["states"],b["states"])
            total+=len(edits)
            rows.append(dict(ordinal=t["ordinal"],edits=len(edits),**{k:a["metrics"][k] for k in ["non_target_collision","valid_target","target_event","kinematics_ok","road_off_edge","dynamic_overlaps"]}))
            print(arm,n,t["ordinal"],len(edits),rows[-1]["non_target_collision"],rows[-1]["target_event"],flush=True)
        freeze(Q/(arm+".json"),dict(total=total,rows=rows))
        if not total:break
if __name__=="__main__":main()
