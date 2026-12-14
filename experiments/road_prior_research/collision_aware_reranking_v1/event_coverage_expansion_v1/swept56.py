from edge_checks import *
from shapely.geometry import Polygon
def scan(f):
    z=np.load(f)
    a,b=[z["decoder_token_ids"].tolist().index(k) for k in [16,19]]
    x=z["states"][:,[a,b]]
    vis=z["visible"][:,[a,b]].all(axis=1)
    rows=[]
    for k in range(len(x)-1):
        if not vis[k:k+2].all():continue
        for l in range(20):
            v=x[k]+(x[k+1]-x[k])*l/20
            v[:,4]=x[k,:,4]+np.angle(np.exp(1j*(x[k+1,:,4]-x[k,:,4])))*l/20
            u,w=[Polygon(corners(*i[:2],*i[4:7])) for i in v]
            rows.append((k*20+l,u.intersection(w).area,u.distance(w)))
    n=len(rows)//20
    for k in np.flatnonzero(vis):
        u,w=[Polygon(corners(*i[:2],*i[4:7])) for i in x[k]]
        if not any(idx==20*k for idx,_,_ in rows):rows.append((20*k,u.intersection(w).area,u.distance(w)))
    return dict(visible_intervals=n,peak=max(y for k,y,d in rows),min_clearance=min(d for k,y,d in rows),hit_frames=[int(k//20) for k,y,d in rows if k%20==0 and y>.0001],interp_hits=sum(y>.0001 for k,y,d in rows if k%20))
out={}
for name,path in [('brake',P/'e1_v2'),('long',Q),('short',Q),('joint_long',Q/'joint'),('joint_short',Q/'joint')]:
    f=next((path/'trajectories/smoke').glob(name.split('_')[-1]+'_a66cf*.npz'))
    out[name]=scan(f)
print(out)
(Q/'swept56.json').write_text(json.dumps(out,indent=2))

