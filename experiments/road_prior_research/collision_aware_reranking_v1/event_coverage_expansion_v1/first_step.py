from guard_e1 import Q,B,np,forward_k_disks,sep,load,Path
from edge_checks import corners
from shapely.geometry import Polygon
import pickle,json
V=pickle.loads((Q.parents[4]/"metadata/k_disks_vocab_384_10Hz_seed42.pkl").read_bytes())["V"]
V=np.asarray(V)
t=next(x for x in load(B/"plan.json")["tasks"] if x["ordinal"]==56)
f=next((B/"trajectories/smoke").glob("brake_"+t["pool"]["scenario_id"]+"*.npz"))
z=np.load(f)
def candidates(tok):
    j=z["decoder_token_ids"].tolist().index(tok)
    s=z["states"][0,j]
    a=forward_k_disks(np.repeat(s[None],len(V),axis=0),np.arange(len(V)),V,.1,np.ones(len(V)))
    assert np.allclose(a[int(z["action_tokens"][0,j])][:7],z["states"][1,j,:7],rtol=0,atol=1e-6)
    ok=(np.linalg.norm(a[:,2:4]-s[2:4],axis=1)<=1.2)&(abs(np.angle(np.exp(1j*(a[:,4]-s[4]))))<=.15)&(np.linalg.norm(a[:,2:4],axis=1)<=45)
    return a[ok]
def box(s):return Polygon(corners(*s[:2],*s[4:7]))
a,b=candidates(16),candidates(19)
areas=np.array([[box(s).intersection(box(q)).area for q in b]for s in a])
result=dict(n1=len(a),n2=len(b),pairs=areas.size,nonoverlap=int((areas<=.0001).sum()),minimum=float(areas.min()),maximum=float(areas.max()))
print(result)
(Q/"first_step.json").write_text(json.dumps(result,indent=2))

