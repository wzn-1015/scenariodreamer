from joint_e1 import B,c,r,load,save,torch,freeze,repair_background,pulse,shield,joint,np,Path
from contextlib import nullcontext
import inspect
D=B.parent/"e1_v4"
def main():
    d=load(B/"plan.json")
    old={(t["pool"]["scenario_id"],t["pool"]["seed"],t["i"]) for t in d["tasks"]}
    tasks={}
    for x in sorted(load(B.parent/"event_eligibility.json"),key=lambda a:(a["ordinal"],a["seed"])):
        if x["partition"]!="development_evaluation":continue
        sid,s=x["scenario_id"],x["seed"]
        path=c.OLD/"candidate_cache"/sid/f"{s}.json"
        cs=load(path)["candidates"]
        for i,a in enumerate(x["candidates"]):
            t=a["E1"]
            if sid in tasks or (sid,s,i) in old or t["status"]!="eligible" or cs[i]["metrics"]["collision_scenario"]:continue
            pool=dict(scenario_id=sid,seed=s,pool_sha256=r.sha(path),candidates=[{"e1_target":None} for _ in cs])
            pool["candidates"][i]["e1_target"]=dict(t,decoder_token_id=t["target_token"])
            tasks[sid]=dict(ordinal=x["ordinal"],pool=pool,i=i,j=t["target"])
    arms=["brake","single","joint"]
    proto=d["protocol"]
    freeze(D/"design.json",dict(tasks=list(tasks.values()),arms=arms,protocol=proto,selection="first other eligible collision-free candidate sorted seed,id per development window; not independent maps",primary="paired non_target_collision single vs brake, two sided exact McNemar",secondary=["joint vs single","target_event","kinematics_ok","road_off_edge","valid_target","non-target pair overlap after inflating each side of all vehicles by 0.05,0.10 m including t0 reported separately"],horizon=.3,code={p.name:r.sha(p) for p in [Path(__file__)]+[Path(inspect.getfile(inspect.unwrap(fn))) for fn in (pulse,shield,joint,repair_background,r.execute,r.baseline.transition_metrics)]}))
    print("windows",len(tasks),flush=True)
    r.HERE=D;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    for n,t in enumerate(tasks.values(),1):
        p=t["pool"];i=t["i"];j=t["j"]
        geo,_,lanes,frame,_=c.map_input(load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"][t["ordinal"]])
        key=r.key(p["scenario_id"],p["seed"],i)
        for arm in arms:
            log=D/"diag"/f"{arm}_{key}.json"
            with torch.no_grad(),repair_background(env,-1,proto["thresholds"]) as diag,pulse(env,j) as hist,(shield(env,j,.3) if arm!="brake" else nullcontext([])) as one,(joint(env,j,.3) if arm=="joint" else nullcontext([])) as two:
                a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke",arm,proto)
            if not log.exists():save(log,dict(repair=diag,pulse=hist,single=one,joint=two))
            assert a["status"]=="completed" and a["metrics"],str(a["failure"] or a["evaluation_error"])
            assert r.sha(D/a["trace_relative"])==a["trajectory_sha256"]
            with np.load(D/a["trace_relative"]) as z:
                if arm=="brake":x=z["states"][0].copy()
                assert np.array_equal(x,z["states"][0]) and a["target"]==p["candidates"][i]["e1_target"]
                if arm=="single":prior=z["states"].copy()
                if arm=="joint" and not load(log)["joint"]:assert np.array_equal(prior,z["states"])
            print(n,t["ordinal"],arm,a["steps"],flush=True)
if __name__=="__main__":main()
