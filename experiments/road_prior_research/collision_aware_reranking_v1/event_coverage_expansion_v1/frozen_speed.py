from guard_e1 import c,B,Q,load,np
from edge_checks import P,corners
from shapely.geometry import Polygon
import json
D=P/"e1_v5"
data=[]
rec=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
for t in load(B/"plan.json")["tasks"]:
    o=t["ordinal"];p=t["pool"];j=t["j"]
    route=c.Route(c.map_input(rec[o])[0]["route"])
    for name,root in [("control",B),("tilt",D/"tilt"),("long",Q),("extend",D)]:
        f=root/"trajectories"/"smoke"/f'{name}_{p["scenario_id"]}_{p["seed"]}_{t["i"]}.npz'
        with np.load(f) as z:
            x=z["states"];seen=z["visible"][:,j]
        ego=x[0,-1];v=np.linalg.norm(ego[2:4])
        start=route.project(ego[None,:2])[0][0]
        def pos(s):
            i=max(0,np.searchsorted(route.cumulative,s,side='right')-1)
            tau=route.tangent[i]
            return route.start[i]+tau*(s-route.cumulative[i]),np.arctan2(tau[1],tau[0])
        init,theta=pos(start)
        offset=ego[:2]-init
        hit=None;cover=0
        for k in range(min(41,len(x))):
            s=start+v*k*.1
            if not seen[k] or s>route.cumulative[-1]+route.length[-1]:break
            r,phi=pos(s);ang=phi-theta
            co,si=np.cos(ang),np.sin(ang)
            r+=np.array([[co,-si],[si,co]])@offset
            a=x[k,j]
            area=Polygon(corners(*r,ego[4]+ang,*ego[5:7])).intersection(Polygon(corners(*a[:2],*a[4:7]))).area
            cover=k
            if area>.0001:
                hit=k
                break
        data.append(dict(ordinal=o,arm=name,hit=hit,observed_until=cover,complete=hit is not None or cover==40))
for m in ["control","tilt","long","extend"]:
    a=[x for x in data if x['arm']==m]
    print(m,sum(x["hit"]!=None for x in a),sum(x["complete"] for x in a),flush=True)
(D/"frozen_speed.json").write_text(json.dumps(data,indent=2))
