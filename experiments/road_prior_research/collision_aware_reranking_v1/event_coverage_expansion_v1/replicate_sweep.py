"""Exploratory temporal sensitivity: interpolate OBBs only when visible at both ends."""
from edge_checks import P,read,corners
from shapely.geometry import Polygon
import numpy as np,json,time,csv
D=P/"e1_v4"
def scan(root,t,arm):
    p=t["pool"]; sid=p["scenario_id"]
    key=f'{arm}_{sid}_{p["seed"]}_{t["i"]}'
    for _ in range(300):
        if (root/"diag"/(key+".json")).exists():break
        time.sleep(2)
    a=read(root/"trajectories"/"smoke"/(key+".json"))
    with np.load(root/a["trace_relative"]) as z:
        x=z["states"];ids=z["decoder_token_ids"]
        c=read(P.parent/"candidate_cache"/sid/f'{p["seed"]}.json')["candidates"][t["i"]]["classes"]
        vis=z["visible"]&(np.array(c)[ids]==0)
    gap=1e9;sub=1e9;hits=0;orig=0;pair=None
    for k,v in enumerate(vis):
        ii=np.flatnonzero(v);u,w=np.triu_indices(len(ii),1);u,w=ii[u],ii[w]
        ok=~((u==t["j"])&(w==len(ids)-1))
        s=x[k]
        # Triangle inequality bounds the closest possible approach along each linear step.
        r=np.linalg.norm(s[:,5:7],axis=1)*.5
        travel=np.zeros(len(ids))
        if k+1<len(vis):travel=np.linalg.norm(x[k+1,:,:2]-s[:,:2],axis=1)
        near=ok&(np.linalg.norm(s[u,:2]-s[w,:2],axis=1)<=r[u]+r[w]+travel[u]+travel[w]+.5)
        for i,j in zip(u[near],w[near]):
            a0=s[[i,j]]
            def dist(y):
                q,z=[Polygon(corners(*l[:2],*l[4:7])) for l in y]
                g=q.distance(z)
                return g,g==0 and q.intersection(z).area>.0001
            g,h=dist(a0)
            gap=min(gap,g);orig+=int(h)
            if k+1<len(vis) and vis[k+1,i] and vis[k+1,j]:
                delta=x[k+1,[i,j]]-a0
                delta[:,4]=np.angle(np.exp(1j*delta[:,4]))
                for step in range(1,5):
                    g,h=dist(a0+delta*(step/5))
                    if g<sub:sub=g;pair=[int(ids[i]),int(ids[j])]
                    hits+=int(h)
    assert bool(orig)==a["metrics"]["non_target_collision"]
    return dict(o=t["ordinal"],arm=arm,original_pair_frames=orig,interpolated_pair_frames=hits,minimum_capped_m=min(gap,sub,.5),closest_interp_pair=pair)
for name,plan,arms in [('v3',P/'e1_v2/plan.json',['brake','short','long']),('v4',D/'design.json',['brake','single','joint'])]:
    rows=[]
    for t in read(plan)["tasks"]:
        for arm in arms:
            root=D if name=='v4' else P/("e1_v2" if arm=="brake" else "e1_v3")
            rows.append(scan(root,t,arm))
        print(name,t["ordinal"],flush=True)
    (D/(name+"_sweep.json")).write_text(json.dumps(rows,indent=2))
