"""Exploratory paired simulator stress test. Native tokens, no state edits."""
from run_e1 import P,freeze,c,r,torch,load,save,np
from run import forward_k_disks
from contextlib import contextmanager
from pathlib import Path
Q=P/"paired"

@contextmanager
def pulse(env,j):
    model=env.behaviour_model
    original=model.predict
    hist=[]
    def predict(motion,data,correspondence):
        result=original(motion,data,correspondence)
        if len(hist)>=13:return result
        h={"step":len(hist)+1,"changed":False,"available":False}
        hist.append(h)
        if not env.agent_active[j] or env.left_scene[j]:return result
        if not any(j in list(correspondence[key])[1:] for key in motion):return result
        s=data["agent"][-1][j]
        V=env.ctrl_sim_dset.V
        f=forward_k_disks(np.repeat(s[None],len(V),axis=0),np.arange(len(V)),V,env.dt,np.ones(len(V)))
        speed=np.linalg.norm(f[:,2:4],axis=1)
        yaw=np.abs(np.angle(np.exp(1j*(f[:,4]-s[4]))))/env.dt
        dv=np.linalg.norm(f[:,2:4]-s[2:4],axis=1)/env.dt
        allowed=(speed<=45)&(yaw<=0.5)&(dv<=8)
        if not allowed.any():return result
        v0=np.linalg.norm(s[2:4])
        if len(hist)==1:h["v0"]=float(v0)
        goal=max(0,hist[0].get("v0",v0)-5*len(hist)*env.dt)
        loss=(speed-goal)**2+0.1*yaw**2
        token=int(np.argmin(np.where(allowed,loss,np.inf)))
        before=int(result["agent_next_action"][j])
        result["agent_next_action"][j]=token
        h.update(available=True,changed=token!=before,old=before,new=token,goal=goal,speed=float(speed[token]))
        return result
    model.predict=predict
    try:yield hist
    finally:model.predict=original

def main():
    d=load(P/"design.json")
    freeze(Q/"plan.json",dict(sha=r.sha(Path(__file__)),design=r.sha(P/"design.json"),selectors=["score","shortest"],steps=13,desired_decel=5,primary="valid_target",label="exploratory"))
    r.HERE=Q
    r.ARCHIVE=P
    env,planner=r.runtime()
    records=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    count=0
    for t in d["tasks"]:
        p=t["pool"]
        geo,_,lanes,frame,_=c.map_input(records[t["ordinal"]])
        for i in sorted({t["selectors"][k] for k in ("shortest","score")}):
            j=p["candidates"][i]["e1_target"]["target"]
            key=r.key(p["scenario_id"],p["seed"],i)
            log=Q/"actions"/(key+".json")
            with torch.no_grad(),pulse(env,j) as hist:
                a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke","pulse",d["protocol"])
            if hist:freeze(log,hist)
            else:hist=load(log)
            assert r.sha(Q/a["trace_relative"])==a["trajectory_sha256"]
            count+=1
            print(count,key,a["status"],a["steps"],sum(z["changed"] for z in hist),flush=True)
    assert count==19
if __name__=="__main__":main()
