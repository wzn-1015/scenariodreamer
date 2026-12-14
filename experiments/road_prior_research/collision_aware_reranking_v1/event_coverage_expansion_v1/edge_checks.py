"""Supplementary edge diagnostics, never modify v2 classifications."""
from pathlib import Path
import gzip,json,math
import numpy as np
P=Path(__file__).resolve().parent
Q=P/'e1_v3'
def read(f):return json.loads(f.read_text(encoding="utf8"))
manifest=read(P/'../../motion_data_acquisition/RECORD_MANIFEST.json')['records']
def corners(x,y,yaw,l,w):
    a,b=np.cos(yaw),np.sin(yaw)
    return np.array([[l,w],[l,-w],[-l,-w],[-l,w]])@np.array([[a,b],[-b,a]])/2+[x,y]
def lines(scene):
    edges=[]
    for f in scene["map_features"]:
        e=f.get("road_edge",{})
        if e.get("type")!="TYPE_ROAD_EDGE_BOUNDARY":continue
        v=np.array([[p["x"],p["y"],p.get("z",np.nan)] for p in e["polyline"]])
        if len(v)>1 and np.isfinite(v).all():edges.append(v)
    a=np.vstack([e[:-1] for e in edges]);d=np.vstack([np.diff(e,axis=0) for e in edges])
    ok=np.linalg.norm(d[:,:2],axis=1)>1e-7
    return a[ok],d[ok]
def signed(points,a,d,scale):
    # Closest projected segment with optional vertical weighting.
    out=[]
    D=d*scale
    norm=(D*D).sum(1)
    for z in np.array_split(points,max(1,len(points)//24)):
        U=(z[:,None]-a)*scale
        t=np.einsum('ijk,jk->ij',U,D)/norm
        diff=U-np.clip(t,0,1)[:,:,None]*D
        dist=np.linalg.norm(diff,axis=2)
        ix=dist.argmin(1);ii=np.arange(len(z));tt=t[ii,ix]
        side=D[ix,0]*U[ii,ix,1]-D[ix,1]*U[ii,ix,0]
        val=-np.sign(side)*np.linalg.norm(diff[ii,ix,:2],axis=1)
        # Flag all endpoint projections, including adjacent polyline joins.
        out.extend(zip(val.tolist(),((tt<=0)|(tt>=1)).tolist(),ix.tolist()))
    return out
def test():
    a=np.array([[0.,0.,0.],[10.,2.,8.]])
    d=np.array([[10.,0.,0.],[-10.,0.,0.]])
    for off in [2.,1.,0.,-1.,-2.]:
        box=corners(5,off,0,4,2)
        z=np.column_stack([box,np.zeros(4)])
        assert abs(max(x[0] for x in signed(z,a,d,[1,1,3]))-(1-off))<1e-8
    assert signed(np.array([[5,3,0]]),a,d,[1,1,3])[0][2]==0
    assert signed(np.array([[5,3,0]]),a,d,[1,1,0])[0][2]==1
    assert signed(np.array([[11,1,0]]),a,d,[1,1,3])[0][1]
def main():
    test()
    result={}
    for ordinal in sorted([13]+[t['ordinal'] for t in read(P/'e1_v2/plan.json')['tasks']]):
        with gzip.open(manifest[ordinal]['derived_path']) as f:scene=json.load(f)
        a,d=lines(scene)
        real=[];sample=[]
        for s in scene['tracks'][scene['sdc_track_index']]['states']:
            if not s.get("valid"):continue
            xy=corners(s["center_x"],s["center_y"],s["heading"],s["length"],s["width"])
            real.extend(np.column_stack((xy,np.full(4,s["center_z"]-s["height"]/2))))
            sample.append([s["center_x"],s["center_y"],s["center_z"]-s["height"]/2])
        two=signed(np.array(real),a,d,[1,1,0]);three=signed(np.array(real),a,d,[1,1,3])
        # one local synthetic lateral test per map, using a recorded vehicle footprint
        j=signed(np.array(sample[:1]),a,d,[1,1,3])[0][2]
        tangent=d[j,:2]/np.linalg.norm(d[j,:2])
        normal=tangent[::-1]*[-1,1]
        mid=a[j]+.5*d[j]
        def shifted(offset):
            box=corners(*(mid[:2]+normal*offset),math.atan2(tangent[1],tangent[0]),s["length"],s["width"])
            return max(x[0] for x in signed(np.column_stack([box,np.full(4,mid[2])]),a,d,[1,1,3]))
        result[ordinal]=dict(frames=len(sample),positive2d=sum(x[0]>0 for x in two),positive3d=sum(x[0]>0 for x in three),endpoints=sum(x[1] for x in three),different_sign=sum((x[0]>0)!=(y[0]>0) for x,y in zip(two,three)),different_segment=sum(x[2]!=y[2] for x,y in zip(two,three)),inward=shifted(s["width"]/2+.5),outward=shifted(s["width"]/2-.5))
    (Q/'edge_tests.json').write_text(json.dumps(result,indent=2))
    for k in ['frames','positive2d','positive3d','endpoints','different_sign','different_segment']:print(k,sum(x[k] for x in result.values()))
    print("synthetic",sum(x["inward"]<0 and x["outward"]>0 for x in result.values()),len(result))
if __name__=="__main__":main()
