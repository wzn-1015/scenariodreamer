from guard_e1 import B,Q,c,r,torch,load,freeze,save,np,repair_background,shield,Path,contextmanager
D=B.parent/"e1_v5"/"tilt"
@contextmanager
def change(env,j):
    m=env.behaviour_model
    orig=m.process_predicted_rtg
    assert m.tilt==10
    rows=[]
    def local(rtg_logits,token_index,data_dict,motion_data,tensor_id,veh_id,is_tilted=False):
        val=m.tilt
        try:
            if veh_id==j:
                assert is_tilted
                m.tilt=-10
                rows.append(int(env.t))
            return orig(rtg_logits,token_index,data_dict,motion_data,tensor_id,veh_id,is_tilted)
        finally:m.tilt=val
    m.process_predicted_rtg=local
    try:yield rows
    finally:m.process_predicted_rtg=orig
def main():
    d=load(B/"plan.json")
    freeze(D/"design.json",dict(source=r.sha(B/"plan.json"),code=r.sha(Path(__file__)),target_only=-10,background=10,shield_seconds=.6,primary="ego-target contact",label="local matched baseline, no finetuning"))
    r.HERE=D;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    manifest=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    for n,t in enumerate(d["tasks"],1):
        p=t["pool"];j=t["j"];i=t["i"]
        geo,_,lanes,frame,_=c.map_input(manifest[t["ordinal"]])
        key=r.key(p["scenario_id"],p["seed"],i)
        log=D/"diag"/(key+".json")
        with torch.no_grad(),repair_background(env,-1,d["protocol"]["thresholds"]) as diag,change(env,j) as calls,shield(env,j,.6) as edits:
            a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke","tilt",d["protocol"])
        if not log.exists():save(log,dict(repair=diag,calls=calls,edits=edits))
        assert a["status"]=="completed" and a["metrics"] and env.behaviour_model.tilt==10
        assert r.sha(D/a["trace_relative"])==a["trajectory_sha256"]
        with np.load(D/a["trace_relative"]) as z,np.load(Q/"trajectories"/"smoke"/f"long_{key}.npz") as b:
            assert np.array_equal(z["states"][0],b["states"][0])
        print(n,t["ordinal"],a["steps"],len(load(log)["calls"]),flush=True)
if __name__=="__main__":main()
