from run_e1 import P,c,load,r,np
from pathlib import Path
from road13 import check
import json,csv,time,hashlib
Q=P.parent/"e1_v2"
d=load(Q/"plan.json")
pred=load(Q/"predictions.json")
assert pred["code"]==r.sha(P.parent/"response_model.py")
manifest=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
rows=[]
edge={}
for t in d["tasks"]:
    o=t["ordinal"];p=t["pool"];j=t["j"];i=t["i"]
    key=r.key(p["scenario_id"],p["seed"],i)
    route=c.Route(c.map_input(manifest[o])[0]["route"])
    for arm in ["control","brake"]:
        name=arm+"_"+key
        f=Q/"trajectories"/"smoke"/(name+".json")
        log=Q/"diag"/(name+".json")
        for _ in range(180):
            if log.exists():break
            time.sleep(2)
        diag=load(log)
        a=load(f)
        assert a["status"]=="completed" and not a["evaluation_error"] and a["initial_errors"]["all_actor_state_bitwise_equal"]
        assert a["target"]==p["candidates"][i]["e1_target"]
        m=a["metrics"]
        assert not m["t0_initial_overlaps"] and m["target_event"] is not None
        assert r.sha(f.with_suffix(".npz"))==a["trajectory_sha256"]
        with np.load(f.with_suffix(".npz")) as z:
            x=z["states"]
            assert len(x)==a["steps"]+1 and z["decoder_token_ids"][j]==a["target"]["target_token"]
            if arm=="control":first=x[0].copy()
            else:assert np.array_equal(first,x[0])
            for h in diag["pulse"]:
                if h["available"]:assert z["action_tokens"][h["step"]-1,j]==h["new"]
            ego=x[:,-1];actor=x[:,j]
            gap,_,same,ttc,_=c.projected_claim(ego,actor,z["visible"][:,j],route)
            assert c.finite_min(ttc)==m["target_ttc_s"]
            u=np.linalg.norm(ego[:,2:4],axis=1);v=np.linalg.norm(actor[:,2:4],axis=1)
            brake=[k for k in range(len(x)-3) if same[k:k+4].all() and gap[k]>0 and (v[k]-v[k+3])/(3*.1)>=3]
            concert=any((ttc[k+1:k+11]<=1.5).any() and (np.diff(u[k:k+11])/.1<=-1).any() for k in brake)
            contact=any(set(pair)=={0,a["target"]["target_token"]} for pair in m["dynamic_overlaps"])
            if not contact:assert concert==m["target_event"]
            row=dict(ordinal=o,sid=p["scenario_id"],seed=p["seed"],cid=i,arm=arm,steps=a["steps"],completed_route=a["native_terminal"].get("completed"),changed=sum(h["changed"] for h in diag["pulse"]),repairs=diag["repair"]["replaced"],unsupported=diag["repair"]["no_support"],brake=bool(brake),risk=bool((ttc<=1.5).any()),first_risk=int(np.where(ttc<=1.5)[0][0]) if (ttc<=1.5).any() else None,ttc=m["target_ttc_s"],event=m["target_event"],contact=contact,kin=m["kinematics_ok"],non_target=m["non_target_collision"],road=m["road_off_edge"],valid=m["valid_target"],speed13=None,margin=None,delay_speed_error=None,idm_speed_error=None,delay_margin_error=None,idm_margin_error=None)
            if arm=="brake" and len(x)>13:
                row["speed13"]=float(u[13])
                if same[3:14].all() and (gap[3:14]>0).all():
                    _,_,te=route.project(ego[:,:2])
                    _,_,ta=route.project(actor[:,:2])
                    closing=np.sum(ego[:,2:4]*te-actor[:,2:4]*ta,axis=1)
                    row["margin"]=float(np.min((gap-1.5*np.maximum(0,closing))[3:14]))
                for method,pr in pred["predictions"][str(o)].items():
                    row[method+"_speed_error"]=abs(pr["speed13"]-row["speed13"])
                    if row["margin"] is not None:row[method+"_margin_error"]=abs(pr["min_margin"]-row["margin"])
            if row["event"]:edge[name]=check(f)
            rows.append(row)
            print(o,arm,row["event"],row["valid"],row["kin"],flush=True)
assert len(rows)==34
(Q/"audit.json").write_text(json.dumps(rows,indent=2,allow_nan=False,default=lambda x:x.item()))
(Q/"event_edges.json").write_text(json.dumps(edge,indent=2))
with (Q/"audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
