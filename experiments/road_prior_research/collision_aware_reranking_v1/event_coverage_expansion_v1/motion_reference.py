from edge_checks import P,manifest,read,gzip,json,np
from scipy.spatial.distance import jensenshannon
from pathlib import Path
import time
D=P/'e1_v5'; B=P/'e1_v2';Q=P/'e1_v3'
arms={'control':B,'brake':B,'long':Q,'extend':D,'tilt':D/'tilt'}
def describe(v):
    v=np.asarray(v)
    a=(v[5:]-v[:-5])/.5
    jerk=(a[5:]-a[:-5])/.5
    return [a,jerk]
def main():
    by={k:[] for k in ['WOMD',*arms]}; stats=[]
    for t in read(B/'plan.json')['tasks']:
        o=t["ordinal"];j=t["j"];p=t["pool"];i=t["i"]
        key=f'{p["scenario_id"]}_{p["seed"]}_{i}'
        v0=p["candidates"][i]["e1_target"]["initial_target_speed_mps"]
        with gzip.open(manifest[o]["derived_path"]) as f:s=json.load(f)
        index=s["current_time_index"]; ego=s["tracks"][s["sdc_track_index"]]["states"][index]
        real=[]
        for n,tr in enumerate(s["tracks"]):
            if tr["object_type"]!="TYPE_VEHICLE" or n==s["sdc_track_index"]:continue
            x=tr["states"][index:index+21]
            if len(x)!=21 or not all(e.get("valid") for e in x):continue
            if np.hypot(x[0]["center_x"]-ego["center_x"],x[0]["center_y"]-ego["center_y"])>50:continue
            speed=np.array([np.hypot(e["velocity_x"],e["velocity_y"]) for e in x])
            real.append((abs(speed[0]-v0),n,speed))
        if not real:continue
        delta,n,ref=min(real)
        if delta>3:continue
        vs={"WOMD":ref}
        for label,root in arms.items():
            f=root/"trajectories"/"smoke"/(label+"_"+key+".npz")
            for _ in range(200):
                if f.with_suffix(".json").exists():break
                time.sleep(2)
            with np.load(f) as z:
                if len(z["states"])<21 or not z["visible"][:21,j].all():break
                vs[label]=np.linalg.norm(z["states"][:21,j,2:4],axis=1)
        if len(vs)!=6:continue
        stats.append(dict(ordinal=o,real_slot=n,speed_difference=delta))
        for label,v in vs.items():by[label].append(describe(v))
    output={}
    for k,values in by.items():
        output[k]={}
        for idx,limit,name in [(0,10,"acc"),(1,20,"jerk")]:
            def pdf(a):
                hist=np.histogram(a,np.r_[-np.inf,np.linspace(-limit,limit,21),np.inf])[0]
                return hist/hist.sum()
            a=np.concatenate([x[idx] for x in values]);b=np.concatenate([x[idx] for x in by["WOMD"]])
            output[k][name]=dict(jsd_bits=float(jensenshannon(pdf(a),pdf(b),base=2)**2),abs_p95=float(np.percentile(abs(a),95)),median=float(np.median(a)))
    (D/"motion_reference.json").write_text(json.dumps(dict(matches=stats,results=output),indent=2))
    print(len(stats),output)
if __name__=="__main__":main()
