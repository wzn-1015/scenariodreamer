from pathlib import Path
import json
p=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text(encoding="utf-8-sig"))
data=read(p/"logs/k16_eligibility.json")
assert len(data)==24
def margin(e,b,lag):
    # Constant lead braking for 1.3s; follower brakes at 3 after lag.
    g=e['initial_gap_m']
    u=e['initial_ego_speed_mps']
    v=e['initial_target_speed_mps']
    def travel(w,a,t):
        t=min(w/a,t)
        return w*t-a*t*t/2
    def score(t):
        h=max(0,t-lag)
        gap=g+travel(v,b,t)-u*min(t,lag)-travel(u,3,h)
        return gap-1.5*max(0,max(0,u-3*h)-max(0,v-b*t))
    return min(score(i/10) for i in range(3,14))
out=[]
for x in data:
    f=Path("candidate_cache")/x["scenario_id"]/(str(x["seed"])+".json")
    cs=read(p.parent/f)["candidates"]+read(p/f)["additions"]
    assert len(cs)==len(x["candidates"])==16
    for k in [4,16]:
        idx=x["sizes"][str(k)]["indices"]
        clean=[i for i in range(k) if not cs[i]["metrics"]["collision_scenario"]]
        assert all((i in clean)==(x["sizes"][str(k)]["selected_metrics"][m]["collision"]==0) for m,i in idx.items())
        E={i:x["candidates"][i]["E1"] for i in clean if x["candidates"][i]["E1"]["status"]=="eligible"}
        row=dict(sid=x["scenario_id"],seed=x["seed"],k=k,eligible=list(E),**{m:int(i in E) for m,i in idx.items()})
        for b in [3,5,7]:
            for lag in [.5,1.,1.3]:
                z={i:margin(e,b,lag) for i,e in E.items()}
                row[f"{b}_{lag}"]=[i for i in z if z[i]<=0]
                if b==5 and lag==1.:
                    row["pick"]=min(z,key=z.get,default=None)
                    row["shortest"]=min(E,key=lambda i:E[i]["initial_headway_s"],default=None)
                    row["margin"]=z
        out.append(row)
for k in [4,16]:
    rows=[r for r in out if r["k"]==k]
    print(k,sum(len(r["eligible"]) for r in rows))
    for key in ["M2","M5","eligible"]+[f"{b}_{l}" for b in [3,5,7] for l in [.5,1.,1.3]]:
        a=[r for r in rows if r[key]]
        print(key,len(a),len(set(r["sid"] for r in a)),sum(r["shortest"] in r[key] for r in a) if "_" in key else "")
(p/"brake_probe.json").write_text(json.dumps(out,indent=2))
schedule=read(p/"logs/rollout_schedule.json")["trials"]
print(schedule[0].keys())
for key in ["3_1.0","5_0.5","5_1.0","5_1.3","7_1.0","7_1.3"]:
    print(key,[(method,sum(r[method] in r[key] for r in rows)) for method in ["pick","shortest"]])
for r in rows:
    if r["5_1.0"]:
        print(r["sid"],r["seed"],r["pick"],[t["methods"] for t in schedule if (t["scenario_id"],t["seed"],t["candidate_id"])==(r["sid"],r["seed"],r["pick"])])
