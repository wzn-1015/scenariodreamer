"""Decision summary for the frozen background-repair development test."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"experiment_results/controller_complementarity"
NEW=HERE/"rollouts"

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def counts(trials):
    rows=[x for x,p in trials]
    result={k:sum(bool(x["metrics"][k]) for x in rows) for k in ("target_event_success","joint_proxy_success","non_target_collisions","road_valid_proxy","background_kinematic_valid")}
    result["trials"]=len(rows)
    result["joint_sources"]=sorted({x["source_key"] for x in rows if x["metrics"]["joint_proxy_success"]})
    result["action_repair"]=dict(sum((Counter(x.get("background_token_repair",{})) for x in rows),Counter()))
    max_accel={}
    markers=Counter()
    for row,path in trials:
        with np.load(path.parent/row["trajectory"]) as a:
            s,m=a["states"],a["observable_transition"]
        z=s[1:]-s[:-1]
        valid=m[1:]&m[:-1]
        accel=np.linalg.norm(z[...,2:4],axis=-1)/.1
        yaw=np.abs(np.angle(np.exp(1j*z[...,4])))/.1
        jump=np.linalg.norm(z[...,:2],axis=-1)
        speed=np.linalg.norm(s[...,2:4],axis=-1)
        limit={"accel":accel>12,"yaw":yaw>1.5,
               "position":jump>np.maximum(speed[:-1],speed[1:])*.1+.75,
               "speed":speed[1:]>45}
        role=np.full(s.shape[1],"background",dtype=object)
        role[[row["target_index"],-1]]=["target","ego"]
        for group in ("background","target","ego"):
            for problem,bad in limit.items():
                steps=np.flatnonzero((bad[:,role==group]&valid[:,role==group]).any(axis=1))
                if len(steps):
                    markers[group+"_"+problem]+=1
                    markers[group+"_"+problem+"_first_frame"]+=int(steps[0]==0)
            values=accel[:,role==group][valid[:,role==group]]
            if len(values):
                max_accel[group]=max(max_accel.get(group,0),float(values.max()))
    result["guard_failure_counts"]=dict(markers)
    result["max_accel_mps2"]=max_accel
    return result

def main():
    results={}
    for arm in "ABCD":
        root=BASE if arm in "AB" else NEW
        rows=[(read(p),p) for p in sorted(root.glob(f"E3_*_{arm}.json"))]
        assert len(rows)==12,(arm,len(rows))
        results[arm]=counts(rows)
    proceed=(len(results["C"]["joint_sources"])>=3 and results["C"]["non_target_collisions"]<=results["A"]["non_target_collisions"])
    value={"scope":"six historical sources, two common seeds each","primary_outcome":results,
           "target_ranking_stage": "READY" if proceed else "BLOCKED BY DEVELOPMENT GATE",
           "final_confirmation_access":False}
    (HERE/"summary.json").write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    for a,s in results.items():
        print(a,s,flush=True)
    print(value["target_ranking_stage"],flush=True)
if __name__=="__main__":
    main()
