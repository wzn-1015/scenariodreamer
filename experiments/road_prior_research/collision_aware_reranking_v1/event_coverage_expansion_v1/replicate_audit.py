from edge_checks import P,read,corners
import numpy as np
from shapely.geometry import Polygon
from scipy.stats import binomtest
import csv,json,time,hashlib
D=P/'e1_v4'
def audit(t,arm,root,proto):
    p=t['pool'];sid=p["scenario_id"]
    name=f'{arm}_{sid}_{p["seed"]}_{t["i"]}'
    f=root/"trajectories"/"smoke"/(name+".json")
    for _ in range(300):
        if (root/"diag"/(name+".json")).exists():break
        time.sleep(2)
    a=read(f);m=a['metrics'];trace=root/a["trace_relative"]
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==a["trajectory_sha256"]
    assert a["initial_errors"]["all_actor_state_bitwise_equal"] and a["status"]=="completed" and a["target"]==p["candidates"][t["i"]]["e1_target"]
    cache=P.parent/"candidate_cache"/sid/f'{p["seed"]}.json'
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==p["pool_sha256"]
    classes=np.array(read(cache)["candidates"][t["i"]]["classes"])
    with np.load(trace) as z:
        ids=z["decoder_token_ids"];x=z["states"];act=z["action_tokens"];vis=z["visible"]&(classes[ids]==0)
    hist=read(root/"diag"/(name+".json"))
    single=hist.get("single",hist.get("edits",[])); joint=hist.get("joint",[])
    assert all(t["j"] not in (i,j) for k,i,j,*_ in joint)
    expected={(k,i):new for k,i,old,new in single}
    for k,i,j,u,v,*_ in joint:expected[k,i]=u;expected[k,j]=v
    assert all(i!=t["j"] and act[k-1,i]==v for (k,i),v in expected.items())
    pair=tuple(sorted((0,int(ids[t["j"]]))))
    assert pair[1]==a["target"]["target_token"]
    out=dict(ordinal=t["ordinal"],seed=p["seed"],cid=t["i"],arm=arm,single=len(single),joint=len(joint),steps=a["steps"],seconds=a["wall_s"],**{k:m[k] for k in ("non_target_collision","target_event","target_ttc_s","valid_target","kinematics_ok","road_off_edge")})
    peak=0
    for cm in (0,5,10):
        margin=cm/100
        episodes=set();prev=set();initial=set()
        for k,(frame,mask) in enumerate(zip(x,vis)):
            indices=np.flatnonzero(mask);i,j=np.triu_indices(len(indices),1);i,j=indices[i],indices[j]
            radii=np.linalg.norm(frame[:,5:7]+margin*2,axis=1)*.5
            close=np.linalg.norm(frame[i,:2]-frame[j,:2],axis=1)<=radii[i]+radii[j]
            current=set()
            def polygon(l):return Polygon(corners(*frame[l,:2],frame[l,4],*(frame[l,5:7]+margin*2)))
            for u,v in zip(i[close],j[close]):
                area=polygon(u).intersection(polygon(v)).area
                if area>proto["static_geometry_overlap_area_m2"]:
                    key=tuple(sorted((int(ids[u]),int(ids[v]))))
                    current.add(key)
                    if cm==0 and key!=pair:peak=max(peak,area)
            if k==0:initial=current.copy()
            else:episodes.update(current-prev)
            prev=current
        if cm==0:
            assert not initial and episodes=={tuple(sorted(h)) for h in m["dynamic_overlaps"]}
            assert bool(episodes-{pair})==m["non_target_collision"]
        out[f"init{cm}"]=bool(initial-{pair});out[f"new{cm}"]=bool(episodes-{pair});out[f"any{cm}"]=bool((initial|episodes)-{pair})
    out["peak_area"]=peak
    acc=np.diff(x[:,:,2:4],axis=0)*10
    mask=vis[1:]&vis[:-1];mask[:,[t["j"],-1]]=False
    jerk=np.linalg.norm(np.diff(acc,axis=0)*10,axis=2)[mask[1:]&mask[:-1]]
    out["bg_jerk_p95"]=float(np.percentile(jerk,95)) if len(jerk) else None
    return out
def main():
    cur=read(D/"design.json")
    for family,plan,arms in [('v3',read(P/'e1_v2/plan.json'),['brake','short','long']),('v4',cur,cur["arms"])]:
        rows=[]
        for t in plan["tasks"]:
            for arm in arms:
                root=D if family=="v4" else P/("e1_v2" if arm=="brake" else "e1_v3")
                rows.append(audit(t,arm,root,plan["protocol"]))
            print(family,t["ordinal"],flush=True)
        with (D/(family+"_audit.csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        (D/(family+"_audit.json")).write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=="__main__":main()
