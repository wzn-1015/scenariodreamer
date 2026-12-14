from guard_e1 import Q,B,c,r,load,save,torch,freeze,repair_background,pulse,shield,forward_k_disks,sep,np,contextmanager,Path
J=Q/"joint"
@contextmanager
def joint(env,j,h):
    model=env.behaviour_model;orig=model.predict;history=[]
    def predict(motion,data,correspondence):
        res=orig(motion,data,correspondence)
        s=data["agent"][-1];v=env.ctrl_sim_dset.V;act=res["agent_next_action"]
        f=forward_k_disks(s.copy(),act.copy(),v,env.dt,env.agent_active.copy())
        mask=env.agent_active.astype(bool)&~env.left_scene.astype(bool)&(env.scenario_dict["agent_types"][:,1]==1)&(s[:,7]==1)
        ids=np.flatnonzero(mask)
        bg=ids[ids!=j]
        u,w=np.triu_indices(len(bg),1);u,w=bg[u],bg[w]
        collision=sep(f[u],f[w],[0])<0
        allowed={int(k) for packet in motion for k in list(correspondence[packet])[1:]}
        for a,b in zip(u[collision],w[collision]):
            if a not in allowed or b not in allowed or sep(f[a],f[b],[0])>=0:continue
            peers=np.vstack([f[ids[(ids!=a)&(ids!=b)]],env.ego_state[None]])
            def options(i):
                y=forward_k_disks(np.repeat(s[i:i+1],len(v),axis=0),np.arange(len(v)),v,env.dt,np.ones(len(v)))
                ok=(np.linalg.norm(y[:,2:4]-s[i,2:4],axis=1)<=1.2)&(abs(np.angle(np.exp(1j*(y[:,4]-s[i,4]))))<=.15)&(np.linalg.norm(y[:,2:4],axis=1)<=45)
                k=np.flatnonzero(ok)
                k=k[(sep(y[k,None],peers[None],[0])>=0).all(1)]
                return k,y[k],np.linalg.norm(y[k,2:4]-f[i,2:4],axis=1)
            ia,A,ca=options(a);ib,D,cb=options(b)
            gap=sep(A[:,None],D[None],[0])
            if not (gap>=0).any():continue
            forecast=sep(A[:,None],D[None],[0,h/2,h])
            loss=np.where(gap>=0,np.maximum(0,.1-forecast)+.02*(ca[:,None]+cb[None]),np.inf)
            l,m=np.unravel_index(loss.argmin(),loss.shape)
            history.append([int(env.t),int(a),int(b),int(ia[l]),int(ib[m]),int((gap>=0).sum()),float(gap[l,m])])
            act[a]=ia[l];act[b]=ib[m];f[a]=A[l];f[b]=D[m]
        return res
    model.predict=predict
    try:yield history
    finally:model.predict=orig
def main():
    d=load(B/"plan.json");proto=d["protocol"]
    cases=[t for t in d["tasks"] if t["ordinal"] in load(Q/"stats.json")["long"]["non_target"]]
    freeze(J/"plan.json",dict(source=r.sha(Q/"stats.json"),code=r.sha(Path(__file__)),ordinals=[t["ordinal"] for t in cases],posthoc=True))
    r.HERE=J;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    for t in cases:
        p=t["pool"];i=t["i"];j=t["j"]
        geo,_,lanes,frame,_=c.map_input(load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"][t["ordinal"]])
        for arm,h in [("long",.6),("short",.3)]:
            key=r.key(p["scenario_id"],p["seed"],i)
            with torch.no_grad(),repair_background(env,-1,proto["thresholds"]),pulse(env,j),shield(env,j,h),joint(env,j,h) as edits:
                a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke",arm,proto)
            assert a["status"]=="completed" and a["metrics"],a["failure"]
            log=J/"diag"/f"{arm}_{key}.json"
            if not log.exists():save(log,dict(edits=edits))
            with np.load(J/a["trace_relative"]) as z, np.load(Q/a["trace_relative"]) as ref:
                assert np.array_equal(z["states"][0],ref["states"][0])
                for k,u,w,tu,tw,_,_ in load(log)["edits"]:
                    assert list(z["action_tokens"][k-1,[u,w]])==[tu,tw]
            print(arm,t["ordinal"],a["steps"],len(load(log)["edits"]),a["metrics"]["dynamic_overlaps"],a["metrics"]["kinematics_ok"],flush=True)
if __name__=="__main__":main()
