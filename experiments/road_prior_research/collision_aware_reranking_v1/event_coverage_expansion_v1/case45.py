from edge_checks import *
from shapely.geometry import Polygon
import pickle
D=P/"e1_v4"
V=np.array(pickle.loads((P.parents[3]/"metadata/k_disks_vocab_384_10Hz_seed42.pkl").read_bytes())["V"])
def inspect(f):
    a=read(f)
    z=np.load(f.with_suffix(".npz"))
    x=z["states"];ids=z["decoder_token_ids"].tolist()
    u,v=map(ids.index,[4,6])
    assert v==a["target"]["target"]
    def box(s):return Polygon(corners(*s[:2],*s[4:7]))
    for k in range(1,len(x)):
        if not z["visible"][k,[u,v]].all():continue
        target=box(x[k,v])
        area=target.intersection(box(x[k,u])).area
        if area<=.0001:continue
        s=x[k-1,u];c,b=np.cos(s[4]),np.sin(s[4])
        delta=V[:,:2]@np.array([[c,b],[-b,c]])
        nexts=np.tile(s,(len(V),1))
        nexts[:,:2]+=delta;nexts[:,2:4]=delta/.1;nexts[:,4]+=V[:,2]
        actual=int(z["action_tokens"][k-1,u])
        assert np.allclose(nexts[actual,:4],x[k,u,:4],atol=1e-5,rtol=0)
        allowed=(np.linalg.norm(nexts[:,2:4],axis=1)<=45)&(np.linalg.norm(nexts[:,2:4]-s[2:4],axis=1)<=1.2)&(abs(np.angle(np.exp(1j*V[:,2])))<=.15)
        areas=[box(q).intersection(target).area for q in nexts[allowed]]
        return dict(frame=k,area=area,feasible=len(areas),separated=sum(t<=.0001 for t in areas),best=min(areas,default=None))
out={}
for f in (D/"trajectories/smoke").glob("*.json"):
    a=read(f)
    if a["ordinal"]==45:out[a["label"]]=inspect(f)
print(out)
(D/"case45.json").write_text(json.dumps(out,indent=2))
