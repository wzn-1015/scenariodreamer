from edge_checks import *
from shapely.geometry import Polygon
from scipy.stats import binomtest
import csv,time
B=P/"e1_v2"
d=read(B/"plan.json")
def audit(t,arm):
    p=t["pool"];sid=p["scenario_id"]
    name=f'{arm}_{sid}_{p["seed"]}_{t["i"]}'
    root=B if arm=="brake" else Q
    log=root/"diag"/(name+".json")
    for _ in range(180):
        if log.exists():break
        time.sleep(2)
    edits=read(log).get("edits",[])
    a=read(root/"trajectories"/"smoke"/(name+".json"));m=a["metrics"]
    z=np.load(root/a["trace_relative"])
    ids=z["decoder_token_ids"];x=z["states"];act=z["action_tokens"]
    classes=np.array(read(P.parent/"candidate_cache"/sid/f'{p["seed"]}.json')["candidates"][t["i"]]["classes"])
    visible=z["visible"]&(classes[ids]==0)
    assert all(i!=t["j"] and act[k-1,i]==new and old!=new for k,i,old,new in edits)
    assert len(set((k,i) for k,i,_,_ in edits))==len(edits)
    pairs=set();peak=0;acc_max=0
    for frame,v in zip(x,visible):
        idx=np.flatnonzero(v)
        speed=np.linalg.norm(frame[idx,2:4],axis=1)
        assert max(speed)<=45
        u,w=np.triu_indices(len(idx),1);u,w=idx[u],idx[w]
        keep=np.linalg.norm(frame[u,:2]-frame[w,:2],axis=1)<=(np.linalg.norm(frame[u,5:7],axis=1)+np.linalg.norm(frame[w,5:7],axis=1))/2
        def box(i):return Polygon(corners(*frame[i,:2],*frame[i,4:7]))
        for i,j in zip(u[keep],w[keep]):
            area=box(i).intersection(box(j)).area
            if area>d["protocol"]["static_geometry_overlap_area_m2"]:
                pairs.add((int(ids[i]),int(ids[j])))
                peak=max(peak,area)
    assert not m["t0_initial_overlaps"] and {tuple(sorted(a)) for a in pairs}=={tuple(sorted(a)) for a in m["dynamic_overlaps"]}
    accel=np.linalg.norm(np.diff(x[:,:,2:4],axis=0),axis=2)/.1
    mask=visible[1:]&visible[:-1]
    acc_max=float(accel[mask].max())
    return dict(ordinal=t["ordinal"],arm=arm,edits=len(edits),steps=a["steps"],peak_area=peak,peak_acc=acc_max,**{k:m[k] for k in ("non_target_collision","kinematics_ok","target_event","target_ttc_s","valid_target","road_off_edge")})
def main():
    arms={}
    for arm in ["brake","long","short"]:
        rows=[audit(t,arm) for t in d["tasks"]]
        arms[arm]=rows
        print(arm,len(rows),sum(x["non_target_collision"] for x in rows),sum(x["target_event"] for x in rows),sum(x["edits"] for x in rows),flush=True)
    with (Q/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
        for values in arms.values():w.writerows(values)
    stats={}
    for arm,rows in arms.items():
        saved=[x["ordinal"] for x,y in zip(arms["brake"],rows) if x["non_target_collision"] and not y["non_target_collision"]]
        new=[x["ordinal"] for x,y in zip(arms["brake"],rows) if y["non_target_collision"] and not x["non_target_collision"]]
        n=len(new)+len(saved)
        stats[arm]=dict(removed=saved,new=new,p=binomtest(len(saved),n).pvalue if n else 1,events=[x["ordinal"] for x in rows if x["target_event"]],non_target=[x["ordinal"] for x in rows if x["non_target_collision"]],kin=sum(x["kinematics_ok"] for x in rows),unknown=sum(x["valid_target"] is None for x in rows),valid=sum(x["valid_target"] is True for x in rows),offedge=sum(x["road_off_edge"] is True for x in rows),peak_area=max(x["peak_area"] for x in rows),edits=sum(x["edits"] for x in rows),steps=sum(x["steps"] for x in rows))
    (Q/"stats.json").write_text(json.dumps(stats,indent=2))
if __name__=="__main__":main()
