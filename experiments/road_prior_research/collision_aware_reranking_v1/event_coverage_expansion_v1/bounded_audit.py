"""Independent geometry/identity audit. Execute during or after full_run."""
from pathlib import Path
import csv,json,hashlib,sys,time
import numpy as np
from shapely.geometry import Polygon
from edge_checks import corners
P=Path(__file__).resolve().parent
F=P/"bounded_eval";SOURCE=P/"fresh_eval"
def load(f):return json.loads(f.read_text(encoding="utf-8-sig"))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(f,obj):f.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item()),encoding="utf8")
def table(f,rows):
    with f.open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
plan=load(F/"protocol.json")
pools={(z["sid"],z["pool"]["seed"]):z["pool"] for z in load(SOURCE/"cohort.json") if "pool" in z}
def key(j):return f'{j["arm"]}_{j["sid"]}_{j["s"]}_{j["i"]}'
def audit(j):
    f=F/"index"/(key(j)+".json")
    rec=load(f);assert rec["job"]==j
    source=Path(rec["source"]);assert sha(source)==rec["sha"]
    a=load(source);m=a["metrics"]
    sid,s,i=j["sid"],j["s"],j["i"]
    assert (a["scenario_id"],a["seed"],a["candidate_id"],a["ordinal"])==(sid,s,i,j["o"])
    trace=source.with_suffix(".npz");assert sha(trace)==a["trajectory_sha256"]
    p=pools[sid,s];cache=SOURCE/"candidate_cache"/sid/f"{s}.json"
    assert sha(cache)==p["pool_sha256"]
    candidate=load(cache)["candidates"][i]
    target=p["candidates"][i]["e1_target"]
    assert (target is None)==(a["target"] is None)
    if target:assert target["decoder_token_id"]==a["target"]["decoder_token_id"]
    row=dict(**j,trace_sha256=a["trajectory_sha256"],steps=a["steps"],wall_s=a["wall_s"],status=a["status"],eval_error=bool(a["evaluation_error"]),eligible=bool(target),static_overlap=bool(candidate["metrics"]["collision_scenario"]),measured=m is not None,confirmed_hit=False,hit_yield=False,event_yield=False,valid_yield=False)
    if not m:return row
    assert a["initial_errors"]["all_actor_state_bitwise_equal"]
    with np.load(trace) as data:
        ids=data["decoder_token_ids"];x=data["states"];vis=data["visible"];active=data["active"]
    assert len(x)==a["steps"]+1 and ids[-1]==0
    classes=np.array(candidate["classes"])[ids]
    show=vis&(classes==0)
    initial=set();ever=set();last=set()
    for k,(frame,v) in enumerate(zip(x,show)):
        idx=np.flatnonzero(v)
        u,w=np.triu_indices(len(idx),1);u,w=idx[u],idx[w]
        radii=np.linalg.norm(frame[:,5:7],axis=1)*.5
        close=np.linalg.norm(frame[u,:2]-frame[w,:2],axis=1)<=radii[u]+radii[w]
        cur=set()
        def poly(b):return Polygon(corners(*frame[b,:2],*frame[b,4:7]))
        for one,two in zip(u[close],w[close]):
            if poly(one).intersection(poly(two)).area>plan["old"]["static_geometry_overlap_area_m2"]:cur.add(tuple(sorted((int(ids[one]),int(ids[two])))))
        if k==0:initial=cur
        else:ever.update(cur-last)
        last=cur
    assert ever=={tuple(sorted(t)) for t in m["dynamic_overlaps"]}
    assert initial=={tuple(sorted(t)) for t in m["t0_initial_overlaps"]}
    row.update(initial_hash=hashlib.sha256(x[0].tobytes()).hexdigest(),t0=bool(initial),dynamic=bool(ever),ego_dynamic=any(0 in p for p in ever),terminal_hit=bool(a["native_terminal"].get("collision")),terminal_offroute=bool(a["native_terminal"].get("off_route")),kin=m["kinematics_ok"],road=m["road_off_edge"],edge_supported=m["road_off_edge"] is not None,edge_frames=m["supported_outer_edge_vehicle_frames"],cross_frames=m["outer_edge_crossing_vehicle_frames"],edge_fraction=m["outer_edge_crossing_vehicle_frames"]/m["supported_outer_edge_vehicle_frames"] if m["supported_outer_edge_vehicle_frames"] else None)
    if target:
        l=target["target"];assert ids[l]==target["decoder_token_id"]
        target_pair=(0,int(ids[l]))
        other=bool(ever-{target_pair});assert other==m["non_target_collision"]
        hit=target_pair in ever
        supported=all(m["edge_roles"][k]["eligible"]>0 for k in ("target","ego"))
        good=hit and not initial and not other and row["kin"] and row["road"] is not True
        clear=[]
        for k in np.flatnonzero(vis[:,l]):
            def box(ix):return Polygon(corners(*x[k,ix,:2],*x[k,ix,4:7]))
            clear.append(box(l).distance(box(-1)))
        speed=np.linalg.norm(x[:,l,2:4],axis=1)
        valid=vis[:,l]
        paired=valid[1:]&valid[:-1]
        jerk=abs(np.diff(speed,n=2)*100)[paired[1:]&paired[:-1]]
        row.update(hit=hit,other=other,hit_yield=hit,confirmed_hit=bool(good and supported),hit_unknown=bool(good and not supported),both_edges=supported,E1=m["target_event"],event_yield=m["target_event"] is True,valid_yield=m["valid_target"] is True,E1_unknown=m["valid_target"] is None,ttc=m["target_ttc_s"],low_ttc=m["target_ttc_s"] is not None and m["target_ttc_s"]<=1.5,min_dist=min(clear,default=None),visible=int(sum(valid)),jerk95=float(np.percentile(jerk,95)) if len(jerk) else None)
    return row
def main():
    out=F/"checks";out.mkdir(exist_ok=True)
    while True:
        count=0
        for j in plan["jobs"]:
            file=out/(key(j)+".json")
            if not file.exists() and (F/"index"/file.name).exists():
                row=audit(j);dump(file,row)
            count+=file.exists()
        if count==len(plan["jobs"]) or "--watch" not in sys.argv:break
        time.sleep(15)
    rows=[load(out/(key(j)+".json")) for j in plan["jobs"] if (out/(key(j)+".json")).exists()]
    print(len(rows),"checked")
    if len(rows)==len(plan["jobs"]):
        hashes={}
        for row in rows:
            if not row["measured"]:continue
            idx=(row["sid"],row["s"],row["i"])
            assert hashes.setdefault(idx,row["initial_hash"])==row["initial_hash"]
        table(F/"all_runs.csv",rows);dump(F/"all_runs.json",rows)
if __name__=="__main__":main()

