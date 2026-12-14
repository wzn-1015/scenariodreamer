from edge_checks import *
from shapely.geometry import Polygon
def inspect(o,arm):
    t=next(x for x in read(P/"e1_v2/plan.json")["tasks"] if x["ordinal"]==o)
    root=P/"e1_v2" if arm=="brake" else Q
    f=next((root/"trajectories/smoke").glob(arm+"_"+t["pool"]["scenario_id"]+"*.json"))
    a=read(f);z=np.load(f.with_suffix(".npz"));ids=z["decoder_token_ids"].tolist()
    result=[]
    for pair in a["metrics"]["dynamic_overlaps"]:
        i,j=map(ids.index,pair)
        frames=[]
        for k,(x,vis) in enumerate(zip(z["states"],z["visible"])):
            if not(vis[i] and vis[j]):continue
            box=lambda b:Polygon(corners(*x[b,:2],*x[b,4:7]))
            area=box(i).intersection(box(j)).area
            if area>.0001:frames.append((k,round(area,5)))
        result.append(dict(pair=pair,frames=frames))
    return result
if __name__=="__main__":
    for arm in ("brake","long"):
        for o in [0,10,19,45,56,111]:
            d=inspect(o,arm)
            if d:print(o,arm,[(x["pair"],len(x["frames"]),x["frames"][0],max(v for k,v in x["frames"])) for x in d])
