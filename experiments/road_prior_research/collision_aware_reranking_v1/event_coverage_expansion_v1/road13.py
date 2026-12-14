"""Supplementary XY edge check, not an official WOSAC score."""
from run_e1 import P,c,load,r,np
from map_adapter import original_map,Frame,evaluate,wrapped
from collections import Counter
import json
Q=P.parent/"e1_v2"
manifest=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
def check(f):
    a=load(f)
    geo,src,lanes,frame,_=c.map_input(manifest[a["ordinal"]])
    _,edges=original_map(src)
    lines=[v for v,label in edges.values() if label=="road_edge/TYPE_ROAD_EDGE_BOUNDARY"]
    if lines:
        starts=np.vstack([v[:-1] for v in lines])
        delta=np.vstack([np.diff(v,axis=0) for v in lines])
        good=np.linalg.norm(delta,axis=1)>1e-8
        starts,delta=starts[good],delta[good]
        denom=(delta**2).sum(1)
    assert r.sha(f.with_suffix(".npz"))==a["trajectory_sha256"]
    with np.load(f.with_suffix(".npz")) as b:
        x,vis=b["states"],b["visible"]
    out={}
    for role,j in [("ego",-1),("target",a["target"]["target"])]:
        reasons=Counter();types=Counter();points=[]
        for k in np.flatnonzero(vis[:,j]):
            s=x[k,j]
            actor=dict(id=j,world=frame.inverse(s[:2]).tolist(),yaw=wrapped(s[4]-frame.angle),length=s[5],width=s[6],ego=j==-1)
            row=evaluate([actor],lanes,Frame(frame.inverse(x[k,-1,:2]),frame.angle),32.,None)[0]
            reasons[row["boundary_status"]]+=1
            if row["g2"]:types[str(row["g2"])]+=1
            points.extend(row["corners_world"])
        distances=[];ends=[]
        if lines:
            for z in np.array_split(np.asarray(points),max(1,len(points)//24)):
                u=z[:,None]-starts
                t=np.einsum("nsi,si->ns",u,delta)/denom
                diff=u-np.clip(t,0,1)[:,:,None]*delta
                dist=np.linalg.norm(diff,axis=2)
                ii=np.arange(len(z));m=dist.argmin(1)
                side=delta[m,0]*u[ii,m,1]-delta[m,1]*u[ii,m,0]
                distances.extend((-np.sign(side)*dist[ii,m]).tolist())
                ends.extend(((t[ii,m]<=0)|(t[ii,m]>=1)).tolist())
        out[role]=dict(frames=len(points)//4,reasons=reasons,types=types,edge_count=len(lines),max_signed=max(distances,default=None),endpoint_count=sum(ends),positive=sum(v>0 for v in distances),min_abs=min(map(abs,distances),default=None))
    return out
if __name__=="__main__":
    res={}
    for f in sorted((P/"feasible/trajectories/smoke").glob("*.json")):
        if load(f)["metrics"]["target_event"]:
            res[f.stem]=check(f)
            print(f.stem,res[f.stem],flush=True)
    assert len(res)==4
    (Q/"road13.json").write_text(json.dumps(res,indent=2))
