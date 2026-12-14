from edge_checks import *
from scipy.spatial import cKDTree
import sys;sys.path.insert(0,str(P.parent.parent/'same_map_pipeline_v1'))
from map_adapter import original_map,Frame,evaluate,wrapped
def trace_test(o):
    base=P/"e1_v2"
    t=next(t for t in read(base/"plan.json")["tasks"] if t["ordinal"]==o)
    sid=t["pool"]["scenario_id"]
    with gzip.open(manifest[o]["derived_path"]) as f:scene=json.load(f)
    sdc=np.array([[s["center_x"],s["center_y"],s["center_z"]-s["height"]/2] for s in scene["tracks"][scene["sdc_track_index"]]["states"] if s.get("valid")])
    tree=cKDTree(sdc[:,:2])
    lanes,_=original_map(scene);a,d=lines(scene)
    meta=read(next((base/"trajectories/smoke").glob("brake_"+sid+"*.json")))
    b=np.load(base/meta["trace_relative"])
    frame=Frame(b["world_origin"],float(b["world_angle"]))
    x=b["states"];seen=b["visible"]
    classes=read(P.parent/"candidate_cache"/sid/(str(t["pool"]["seed"])+".json"))["candidates"][t["i"]]["classes"]
    points=[];ids=[];cross=[]
    for k,actors in enumerate(x):
        obs=[]
        for j,s in enumerate(actors):
            if not seen[k,j] or classes[int(b["decoder_token_ids"][j])]!=0:continue
            pos=frame.inverse(s[:2]);yaw=wrapped(s[4]-frame.angle)
            box=corners(*pos,yaw,*s[5:7])
            obs.append(dict(id=j,world=pos.tolist(),yaw=yaw,length=s[5],width=s[6],ego=j==len(actors)-1))
            if j in (len(actors)-1,t["j"]):
                points.extend(box);ids.extend([(k,j)]*4)
        for row in evaluate(obs,lanes,Frame(frame.inverse(actors[-1,:2]),frame.angle),32.,None):
            if not row["g1"]:continue
            for side in ["left","right"]:
                if row["g2"][side+"_type"]=="road_edge/TYPE_ROAD_EDGE_BOUNDARY" and row["g1"][side+"_clearance_m"]<0:
                    cross.append([k,row["id"],row["g1"][side+"_clearance_m"]])
    assert bool(cross)==bool(meta["metrics"]["road_off_edge"])
    distance,ix=tree.query(points)
    pts=np.column_stack([points,sdc[ix,2]])
    xy=signed(pts,a,d,[1,1,0])
    hit=[l for l,h in enumerate(xy) if h[0]>0]
    tests={}
    for dz in [-1,0,1]:
        out=signed(pts+[0,0,dz],a,d,[1,1,3])
        tests[str(dz)]=dict(positive=sum(t[0]>0 for t in out),max_signed=max(t[0] for t in out))
    return dict(role_slots=[len(actors)-1,t["j"]],outer_cross=cross,role_points=len(ids),positive2d=len(hit),positive2d_ids=[ids[l] for l in hit],height_proxy_max_xy=float(distance.max()),positive2d_height_proxy_xy=[distance[l] for l in hit],height_sensitivity=tests)
if __name__=="__main__":
    results={o:trace_test(o) for o in [10,53,14,33,77,104]}
    (Q/"edge_roles.json").write_text(json.dumps(results,indent=2))

