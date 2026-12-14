"""Exhaustive fresh E1 tuning replay. No selector sees outcomes."""
import closed_pilot as c
from closed_pilot import HERE, OLD, load, save, repaired as r, torch
import numpy as np
P=HERE/"e1_v1"
def freeze(f,x):
    if not f.exists():save(f,x)
    assert load(f)==x
def main():
    assert torch.cuda.is_available()
    data=load(HERE/"logs/k16_eligibility.json")
    probe={(x["sid"],x["seed"]):x for x in load(HERE/"brake_probe.json") if x["k"]==16}
    tasks=[]
    for x in data:
        sid,s=x["scenario_id"],x["seed"]
        assert x["partition"]=="tuning"
        path="candidate_cache/"+sid+"/"+str(s)+".json"
        cs=load(OLD/path)["candidates"]+load(HERE/path)["additions"]
        ids=[i for i,a in enumerate(x["candidates"]) if a["E1"]["status"]=="eligible" and not cs[i]["metrics"]["collision_scenario"]]
        b=probe[sid,s]
        assert ids==b["eligible"]
        if not ids:continue
        freeze(P/path,{"candidates":cs})
        pool=dict(scenario_id=sid,seed=s,pool_sha256=r.sha(P/path),candidates=[{"e1_target":None} for _ in cs])
        for i in ids:
            t=x["candidates"][i]["E1"]
            pool["candidates"][i]["e1_target"]=dict(t,decoder_token_id=t["target_token"])
        tasks.append(dict(pool=pool,ordinal=x["ordinal"],ids=ids,selectors=dict(x["sizes"]["16"]["indices"],first=ids[0],shortest=b["shortest"],score=b["pick"]),margin=b["margin"]))
    assert len(tasks)==12 and sum(len(t["ids"]) for t in tasks)==38
    proto=load(c.VALIDATION/"EXPERIMENT_PROTOCOL.json")
    freeze(P/"design.json",dict(tasks=tasks,protocol=proto,windows=8,pools=24,primary="valid_target",secondary=["target_event","target_ttc_s"],score="min margin b5 lag1",inputs={str(f.name):r.sha(f) for f in [HERE/"brake_probe.json",HERE/"logs/k16_eligibility.json",c.REPAIR/"run_repair.py",c.VALIDATION/"rollouts.py",HERE/"run_e1.py"]}))
    r.HERE=P
    r.ARCHIVE=P
    env,planner=r.runtime()
    old=load(HERE/"logs/runtime.json")
    now=load(P/"logs/runtime.json")
    for k in old:
        if k!="sim":assert now[k]==old[k]
    records=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    n=0
    for task in tasks:
        pool=task["pool"]
        geo,_,lanes,frame,_=c.map_input(records[task["ordinal"]])
        for i in task["ids"]:
            with torch.no_grad():
                a=r.execute(env,planner,task,pool,i,geo,lanes,frame,"smoke","fresh",proto)
            assert r.sha(P/a["trace_relative"])==a["trajectory_sha256"]
            n+=1
            print(n,task["ordinal"],pool["seed"],i,a["steps"],a["status"],bool(a["evaluation_error"]),flush=True)
if __name__=="__main__":main()
