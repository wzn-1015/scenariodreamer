from edge_checks import P,read,corners
import math,time,csv,json,hashlib
from shapely.geometry import Polygon
from scipy.stats import binomtest
import numpy as np
D=P/"e1_v5";B=P/"e1_v2";Q=P/"e1_v3"
d=read(B/"plan.json");proto=d["protocol"]
def audit(root,label,t):
    p=t["pool"];i=t["i"];j=t["j"]
    k=f'{p["scenario_id"]}_{p["seed"]}_{i}'
    f=root/"trajectories"/"smoke"/(label+"_"+k+".json")
    for _ in range(300):
        if f.exists() and (label not in ("extend","tilt") or (root/"diag"/(k+".json")).exists()):break
        time.sleep(2)
    a=read(f);m=a["metrics"];file=root/a["trace_relative"]
    assert a["status"]=="completed" and a["initial_errors"]["all_actor_state_bitwise_equal"] and a["target"]==p["candidates"][i]["e1_target"] and hashlib.sha256(file.read_bytes()).hexdigest()==a["trajectory_sha256"]
    with np.load(file) as z:
        x=z["states"];ids=z["decoder_token_ids"];vis=z["visible"];active=z["active"]
    assert ids[-1]==0 and ids[j]==a["target"]["target_token"] and len(x)==a["steps"]+1
    distances=[];areas=[];contacts=[]
    for n in np.flatnonzero(vis[:,j]&vis[:,-1]):
        u,v=[Polygon(corners(*s[:2],*s[4:7])) for s in x[n,[j,-1]]]
        distances.append(u.distance(v));areas.append(u.intersection(v).area)
        if areas[-1]>proto["static_geometry_overlap_area_m2"]:contacts.append(int(n))
    contact=bool(contacts)
    assert not m["t0_initial_overlaps"] and contact==any(set(pair)=={0,ids[j]} for pair in m["dynamic_overlaps"])
    term=a["native_terminal"]
    acc=np.diff(x[:,j,2:4],axis=0)*10
    mask=vis[1:,j]&vis[:-1,j]
    jerk=np.linalg.norm(np.diff(acc,axis=0)*10,axis=1)[mask[1:]&mask[:-1]]
    speed=np.linalg.norm(x[:,j,2:4],axis=1)
    ego_v=np.linalg.norm(x[:,-1,2:4],axis=1)
    decel=-10*np.diff(speed)[mask]
    quality=False
    if contact and m["kinematics_ok"] and not m["non_target_collision"] and m["road_off_edge"]!=True:
        quality=True if all(m["edge_roles"][role]["eligible"]>0 for role in ["target","ego"]) else None
    first=contacts[0] if contact else None
    changed=None
    if label in ("extend","tilt"):
        diag=read(root/"diag"/(k+".json"))
        changed=sum(l["changed"] for l in diag["extra"]) if label=="extend" else len(diag["calls"])
    return dict(ordinal=t["ordinal"],sid=p["scenario_id"],seed=p["seed"],cid=i,method=label,steps=a["steps"],seen=len(distances),active=int(active[:,j].sum()),changed_or_calls=changed,target_hit=contact,first_step=first,peak_area=max(areas),min_distance=min(distances),below1m=min(distances)<1,sim_ego_hit=bool(term.get("collision")),non_target=m["non_target_collision"],ego_other=any(0 in pair and ids[j] not in pair for pair in m["dynamic_overlaps"]),ttc=m["target_ttc_s"],low_ttc=(m["target_ttc_s"] is not None and m["target_ttc_s"]<=1.5),E1=m["target_event"],valid_E1=m["valid_target"],kin=m["kinematics_ok"],road=m["road_off_edge"],joint_contact=quality,jerk_p95=float(np.percentile(jerk,95)) if len(jerk) else None,peak_decel=float(max(decel)) if len(decel) else None,ego_peak_decel=float(max(-10*np.diff(ego_v))),ego_stopped=bool(min(ego_v)<.5),target_stopped=bool(min(speed[vis[:,j]])<.5))
def main():
    rows=[]
    for label,root in [("control",B),("brake",B),("long",Q),("extend",D),("tilt",D/"tilt")]:
        a=[audit(root,label,t) for t in d["tasks"]]
        print(label,len(a),sum(x["target_hit"] for x in a),flush=True)
        (D/(label+"_audit.json")).write_text(json.dumps(a,indent=2,allow_nan=False))
        rows+=a
    with (D/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=="__main__":main()
