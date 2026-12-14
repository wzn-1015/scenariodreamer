from guard_e1 import B,Q,c,r,torch,load,freeze,save,np,repair_background,shield,pulse,Path
from paired_e1 import forward_k_disks,contextmanager
import inspect
D=B.parent/"e1_v5"
@contextmanager
def extend(env,j):
    # Original pulse unchanged. After 13 steps continue its speed reference
    # to a full stop and hold for 5 frames, maximum total duration 4 seconds.
    orig=env.behaviour_model.predict
    history=[]
    def predict(motion,data,correspondence):
        res=orig(motion,data,correspondence)
        n=len(history)+1
        s=data["agent"][-1][j]
        v0=history[0]["v0"] if history else float(np.linalg.norm(s[2:4]))
        info=dict(n=n,v0=v0,available=False,changed=False)
        history.append(info)
        if n<=13 or n>min(40,int(np.ceil(v0/.5))+5):return res
        if not env.agent_active[j] or env.left_scene[j] or not any(j in list(correspondence[k])[1:] for k in motion):return res
        V=env.ctrl_sim_dset.V
        f=forward_k_disks(np.repeat(s[None],len(V),axis=0),np.arange(len(V)),V,env.dt,np.ones(len(V)))
        speed=np.linalg.norm(f[:,2:4],axis=1)
        yaw=abs(np.angle(np.exp(1j*(f[:,4]-s[4]))))/env.dt
        dv=np.linalg.norm(f[:,2:4]-s[2:4],axis=1)/env.dt
        ok=(speed<=45)&(yaw<=.5)&(dv<=8)
        if not ok.any():return res
        goal=max(0,v0-.5*n)
        choice=int(np.argmin(np.where(ok,(speed-goal)**2+.1*yaw**2,np.inf)))
        old=int(res["agent_next_action"][j])
        res["agent_next_action"][j]=choice
        info.update(available=True,changed=old!=choice,new=choice,old=old)
        return res
    env.behaviour_model.predict=predict
    try:yield history
    finally:env.behaviour_model.predict=orig
def main():
    d=load(B/"plan.json");proto=d["protocol"]
    files=[Path(__file__),B/"plan.json",Q/"plan.json"]+[Path(inspect.getfile(inspect.unwrap(fn))) for fn in (pulse,shield,repair_background,r.execute,r.baseline.transition_metrics)]
    freeze(D/"design.json",dict(files={str(p):r.sha(p) for p in files},primary="any new ego and frozen target vehicle footprint intersection area >0.0001 m^2; exact paired vs e1_v3 long",secondary=["kinematics","other vehicle contact","outer edge support","target contact with joint quality","target jerk and deceleration","E1","visible time","min bumper separation"],selection="all 17 previously seen v3 windows, no independent generalization",horizon=.6,extension="same reference through nominal stop plus 5 steps, capped 40, no shortening",tasks=d["tasks"]))
    r.HERE=D;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    rec=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    prior=load(Q/"logs/runtime.json")
    assert all(v==prior[k] for k,v in load(D/"logs/runtime.json").items() if k!="sim")
    for n,t in enumerate(d["tasks"],1):
        p=t["pool"];i=t["i"];j=t["j"]
        geo,_,lanes,frame,_=c.map_input(rec[t["ordinal"]])
        key=r.key(p["scenario_id"],p["seed"],i)
        log=D/"diag"/(key+".json")
        with torch.no_grad(),repair_background(env,-1,proto["thresholds"]) as diag,pulse(env,j) as hist,extend(env,j) as extra,shield(env,j,.6) as edits:
            a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke","extend",proto)
        if not log.exists():save(log,dict(repair=diag,pulse=hist,extra=extra,edits=edits))
        assert a["status"]=="completed" and a["metrics"],str(a["failure"] or a["evaluation_error"])
        ref=load(Q/"trajectories"/"smoke"/f"long_{key}.json")
        for path,run in [(D,a),(Q,ref)]:assert r.sha(path/run["trace_relative"])==run["trajectory_sha256"]
        assert a["target"]==ref["target"]
        with np.load(D/a["trace_relative"]) as z,np.load(Q/ref["trace_relative"]) as b:
            assert np.array_equal(z["states"][:14],b["states"][:14])
            for h in load(log)["extra"]:
                if h["available"]:assert z["action_tokens"][h["n"]-1,j]==h["new"]
        print(n,t["ordinal"],a["steps"],sum(h["changed"] for h in load(log)["extra"]),flush=True)
if __name__=="__main__":main()
