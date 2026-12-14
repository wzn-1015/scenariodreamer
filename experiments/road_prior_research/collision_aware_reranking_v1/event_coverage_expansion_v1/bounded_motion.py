from motion_reference import manifest,describe,jensenshannon,gzip,json
from bounded_audit import F,P,load,dump,table,pools,np,key,SOURCE
manifest={z['record_index']:z for z in load(SOURCE/'rows.json')}
legacy_arms=load(SOURCE/"design.json")["arms"]; arms=legacy_arms+["bounded_fixed","bounded_adaptive","mass_gated_adaptive"]; plan=load(SOURCE/"protocol.json")
from pathlib import Path
def pdf(a,idx):
    limit=[10,20][idx]
    counts=np.histogram(a,np.r_[-np.inf,np.linspace(-limit,limit,21),np.inf])[0]
    return counts/counts.sum()
def motion():
    real=[];seen=set()
    for j in plan["jobs"]:
        if j["o"] in seen:continue
        seen.add(j["o"]);o=j["o"]
        with gzip.open(manifest[o]["derived_path"]) as f:s=json.load(f)
        index=s["current_time_index"];ego=s["tracks"][s["sdc_track_index"]]["states"][index]
        for n,tr in enumerate(s["tracks"]):
            if tr["object_type"]!="TYPE_VEHICLE" or n==s["sdc_track_index"]:continue
            x=tr["states"][index:index+21]
            if len(x)!=21 or not all(e.get("valid") for e in x):continue
            if np.hypot(x[0]["center_x"]-ego["center_x"],x[0]["center_y"]-ego["center_y"])>50:continue
            v=np.array([np.hypot(e["velocity_x"],e["velocity_y"]) for e in x])
            real.append((o,n,v,bool(((v[:-3]-v[3:])/.3>=3).any())))
    assert len(seen)==len(pools)
    targets=[]
    for j in plan["jobs"]:
        if j["arm"]!="control":continue
        slot=pools[j["sid"],j["s"]]["candidates"][j["i"]]["e1_target"]["target"]
        vs={}
        for arm in arms:
            rec=load((SOURCE if arm in legacy_arms else (F.parent/"mass_gated_eval" if arm=="mass_gated_adaptive" else F))/"index"/(key(dict(j,arm=arm))+".json"))
            with np.load(Path(rec["source"]).with_suffix(".npz")) as z:
                if len(z["states"])<21 or not z["visible"][:21,slot].all():break
                vs[arm]=np.linalg.norm(z["states"][:21,slot,2:4],axis=1)
        if len(vs)==len(arms):targets.append((j,vs))
    results={}
    for mode in ["same_window","hard_braking"]:
        matches=[];by={k:[] for k in ["WOMD",*arms]}
        for j,vs in targets:
            v0=vs["native"][0]
            fits=[(abs(v[0]-v0),o,n,v) for o,n,v,brake in real if (o==j["o"] if mode=="same_window" else brake)]
            if not fits:continue
            delta,o,n,ref=min(fits)
            if delta>3:continue
            matches.append(dict(id=key(j),o=o,slot=n,difference=delta))
            for label,v in dict(vs,WOMD=ref).items():by[label].append(describe(v))
        output={}
        if matches:
            for k,values in by.items():
                output[k]={}
                for idx,name in enumerate(["acc","jerk"]):
                    a=np.concatenate([x[idx] for x in values]);b=np.concatenate([x[idx] for x in by["WOMD"]])
                    output[k][name]=dict(jsd=float(jensenshannon(pdf(a,idx),pdf(b,idx),base=2)**2),abs_p95=float(np.percentile(abs(a),95)))
        results[mode]=dict(complete=len(targets),available_real=sum(x[3] for x in real) if mode=="hard_braking" else len(real),unique=len(set((x["o"],x["slot"]) for x in matches)),matches=matches,results=output)
        print(mode,len(matches),results[mode]["unique"])
    dump(F/"motion.json",results)
if __name__=="__main__":motion()



