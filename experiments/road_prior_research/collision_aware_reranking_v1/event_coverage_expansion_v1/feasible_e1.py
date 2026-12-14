from paired_e1 import P,freeze,c,r,torch,load,save,np,pulse,Path
from run_background_repair import repair_background
import inspect
Q=P/"feasible"
def main():
    d=load(P/"design.json")
    freeze(Q/"plan.json",dict(sha=r.sha(Path(__file__)),design=r.sha(P/"design.json"),pulse_code=r.sha(Path(__file__).with_name("paired_e1.py")),repair_code=r.sha(Path(inspect.getfile(repair_background))),selectors=["score","shortest"],primary="valid_target",label="post hoc feasibility on all pulse cases"))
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
            with torch.no_grad(),repair_background(env,-1,d["protocol"]["thresholds"]) as diag,pulse(env,j) as hist:
                a=r.execute(env,planner,t,p,i,geo,lanes,frame,"smoke","fixed",d["protocol"])
            if hist:
                freeze(log,hist)
                freeze(Q/"diag"/(key+".json"),diag)
            assert r.sha(Q/a["trace_relative"])==a["trajectory_sha256"]
            count+=1
            print(count,key,a["status"],a["steps"],diag,flush=True)
    assert count==19
if __name__=="__main__":main()
