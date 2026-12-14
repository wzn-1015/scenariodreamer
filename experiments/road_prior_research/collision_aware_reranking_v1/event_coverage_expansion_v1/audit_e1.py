"""Audit all runs by frozen ID, including early terminations."""
from run_e1 import P,c,r,load,np
import csv,json
d=load(P/"design.json")
manifest=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
routes={}
rows=[]
for task in d["tasks"]:
    p=task["pool"]
    sid,s=p["scenario_id"],p["seed"]
    o=task["ordinal"]
    if o not in routes:routes[o]=c.Route(c.map_input(manifest[o])[0]["route"])
    fname=P/"candidate_cache"/sid/f"{s}.json"
    assert r.sha(fname)==p["pool_sha256"]
    for i in task["ids"]:
        key=r.key(sid,s,i)
        t=p["candidates"][i]["e1_target"]
        sel=task["selectors"]
        j=t["target"]
        for mode,base in [("fresh",P),("pulse",P/"paired"),("fixed",P/"feasible")]:
            if mode!="fresh" and i not in (sel["score"],sel["shortest"]):continue
            f=base/"trajectories"/"smoke"/f"{mode}_{key}.json"
            a=load(f)
            assert a["target"]==t and a["initial_errors"]["all_actor_state_bitwise_equal"]
            assert a["status"]=="completed" and not a["evaluation_error"] and not a["failure"]
            trace=f.with_suffix(".npz")
            assert r.sha(trace)==a["trajectory_sha256"]
            m=a["metrics"]
            assert not m["t0_initial_overlaps"] and m["target_event"] is not None
            old=c.sample_paths(sid,s,i)[1] or c.HERE/"trajectories"/"smoke"/f"K16_{key}.json"
            rep=None
            with np.load(trace) as b:
                x=b["states"]
                ids=b["decoder_token_ids"]
                assert ids[j]==t["target_token"] and len(x)==a["steps"]+1
                if mode=="fresh":
                    initial=x[0].copy()
                    if old.exists():
                        assert r.sha(old.with_suffix(".npz"))==load(old)["trajectory_sha256"]
                        with np.load(old.with_suffix(".npz")) as z:
                            rep=all(np.array_equal(b[k],z[k],equal_nan=True) for k in ("states","visible","active","action_tokens","sampled_returns","ego_plans"))
                else:assert np.array_equal(initial,x[0])
                v=np.linalg.norm(x[:,:,2:4],axis=-1)
                visible=b["visible"]
                gap,_,same,ttc,_=c.projected_claim(x[:,-1],x[:,j],visible[:,j],routes[o])
                assert c.finite_min(ttc)==m["target_ttc_s"]
                brake=[k for k in range(len(x)-3) if same[k:k+4].all() and gap[k]>0 and (v[k,j]-v[k+3,j])/(.1*3)>=3]
                vehicles=np.array(load(fname)["candidates"][i]["classes"])[ids]==0
                mask=visible & vehicles
                adj=mask[1:]&mask[:-1]
                acc=np.linalg.norm(np.diff(x[:,:,2:4],axis=0),axis=2)/.1
                yaw=abs(np.angle(np.exp(1j*np.diff(x[:,:,4],axis=0))))/.1
                jump=np.linalg.norm(np.diff(x[:,:,:2],axis=0),axis=2)>np.maximum(v[:-1],v[1:])*.1+.75
                bad=(((acc>12)|(yaw>1.5)|jump)&adj).any(0)|((v>45)&mask).any(0)
                assert bool(bad.any())!=m["kinematics_ok"]
                bg=bad.copy()
                bg[[j,-1]]=False
                changes=0
                if mode!="fresh":
                    h=load(base/"actions"/(key+".json"))
                    for z in h:
                        if z["available"]:
                            k=z["step"]
                            assert b["action_tokens"][k-1,j]==z["new"]
                            assert abs(v[k,j]-z["speed"])<1e-4
                            changes+=int(z["changed"])
                dec=(v[0,j]-v[13,j])/1.3 if len(v)>13 and visible[:14,j].all() else None
                terminal=a["native_terminal"]
                row=dict(mode=mode,ordinal=o,sid=sid,seed=s,cid=i,steps=a["steps"],finish=terminal.get("completed"),collision=terminal.get("collision"),offroute=terminal.get("off_route"),repeat=rep,changes=changes,initial_margin=task["margin"][str(i)],decel13=dec,same13=bool(same[:14].all() and len(x)>=14),brake=bool(brake),ttc=m["target_ttc_s"],risk=bool((ttc<=1.5).any()),brake_risk=any((ttc[k+1:k+11]<=1.5).any() for k in brake),event=m["target_event"],valid=m["valid_target"],kin=m["kinematics_ok"],bad_bg=bool(bg.any()),bad_target=bool(bad[j]),bad_ego=bool(bad[-1]),acc_fail=bool(((acc>12)&adj).any()),non_target=m["non_target_collision"],road=m["road_off_edge"],**{k:i==val for k,val in sel.items()})
                response=np.diff(v[:,-1])/.1<=-1
                risk_steps=np.where(ttc<=1.5)[0]
                row.update(first_risk=int(risk_steps[0]) if len(risk_steps) else None,
                    min_ttc_step=int(ttc.argmin()) if np.isfinite(ttc).any() else None,
                    first_brake=brake[0] if brake else None,last_brake=brake[-1] if brake else None,
                    response=any(response[k:k+10].any() for k in brake),
                    simultaneous=any(response[k:k+10].any() and (ttc[k+1:k+11]<=1.5).any() for k in brake),
                    target_contact=[0,t["target_token"]] in m["dynamic_overlaps"] or [t["target_token"],0] in m["dynamic_overlaps"],
                    risk13=bool((ttc[3:14]<=1.5).any()))
                assert not row["simultaneous"] or row["event"]
                rows.append(row)
assert len(rows)==76
with (P/"audit.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(P/"audit.json").write_text(json.dumps(rows,indent=2,allow_nan=False,default=lambda x:x.item()))
for mode in ["fresh","pulse","fixed"]:
    sub=[x for x in rows if x["mode"]==mode]
    print(mode,len(sub),{k:sum(x[k] is True for x in sub) for k in sub[0] if any(isinstance(x[k],bool) for x in sub)},flush=True)

