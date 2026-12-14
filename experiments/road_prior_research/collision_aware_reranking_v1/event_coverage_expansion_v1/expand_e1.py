from feasible_e1 import P,freeze,c,r,torch,load,save,np,pulse,Path,repair_background
from contextlib import nullcontext
import inspect
Q=P.parent/"e1_v2"
def main():
    tasks={}
    old=load(P/"design.json")
    proto=old["protocol"]
    windows=set()
    for x in sorted(load(P.parent/"event_eligibility.json"),key=lambda x:(x["ordinal"],x["seed"])):
        if x["partition"]!="development_evaluation":continue
        sid,s=x["scenario_id"],x["seed"]
        windows.add(sid)
        path=c.OLD/"candidate_cache"/sid/f"{s}.json"
        cs=load(path)["candidates"]
        for i,a in enumerate(x["candidates"]):
            t=a["E1"]
            if sid in tasks or t["status"]!="eligible" or cs[i]["metrics"]["collision_scenario"]:continue
            pool=dict(scenario_id=sid,seed=s,pool_sha256=r.sha(path),candidates=[{"e1_target":None} for _ in cs])
            pool["candidates"][i]["e1_target"]=dict(t,decoder_token_id=t["target_token"])
            tasks[sid]=dict(ordinal=x["ordinal"],pool=pool,i=i,j=t["target"])
    assert len(tasks)==17 and len(windows)==48 and not windows.intersection(x["pool"]["scenario_id"] for x in old["tasks"])
    freeze(Q/"plan.json",dict(windows=sorted(windows),tasks=list(tasks.values()),selection="first eligible no overlap sorted seed then id, one pair per window",arms=["repair only","repair plus pulse"],primary="valid_target",secondary=["target_event","kinematics_ok","non_target_collision"],protocol=proto,hashes={p.name:r.sha(p) for p in [Path(__file__),Path(inspect.getfile(repair_background)),Path(inspect.getfile(pulse)),Path(inspect.getfile(r.execute)),Path(inspect.getfile(r.baseline.transition_metrics)),P.parent/"event_eligibility.json"]}))
    r.HERE=Q
    r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    records=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    for n,t in enumerate(tasks.values(),1):
        p=t["pool"]
        geo,_,lanes,frame,_=c.map_input(records[t["ordinal"]])
        key=r.key(p["scenario_id"],p["seed"],t["i"])
        for arm in ["control","brake"]:
            log=Q/"diag"/f"{arm}_{key}.json"
            with torch.no_grad(),repair_background(env,-1,proto["thresholds"]) as diag,(pulse(env,t["j"]) if arm=="brake" else nullcontext([])) as hist:
                a=r.execute(env,planner,t,p,t["i"],geo,lanes,frame,"smoke",arm,proto)
            if not log.exists():
                assert diag["inspected"] or a["failure"] or a["steps"]>0
                save(log,dict(repair=diag,pulse=hist))
            assert r.sha(Q/a["trace_relative"])==a["trajectory_sha256"]
            print(n,t["ordinal"],arm,a["steps"],a["status"],flush=True)
if __name__=="__main__":main()
