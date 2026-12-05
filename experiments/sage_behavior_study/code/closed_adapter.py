"""SE(2) crop/encode/residual transfer for existing 200 m Dreamer environments.

This adapts *initial scene editing* to the existing simulator. It does not
optimize trajectories or imply a closed-loop adversarial reward guarantee.
"""
import copy
import numpy as np
import torch
from study_common import *
from study_methods import collision_pairs
from utils.lane_graph_helpers import resample_polyline


def crop_environment(scene,model,cfg):
    agents=scene['agents'][:,0];ego=len(agents)-1;center=agents[ego,:2].copy();yaw=float(agents[ego,4])
    theta=np.pi/2-yaw;rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    xy=(agents[:,:2]-center)@rot.T
    categories=np.asarray(scene['agent_types']).argmax(1)
    allowed=(agents[:,7]>0)&(categories>=1)&(categories<=3)&(np.abs(xy)<32).all(1)
    candidates=np.flatnonzero(allowed&(categories==1)&(np.arange(len(agents))!=ego))
    if not len(candidates):return None,'no_vehicle_target_in_64m_fov'
    target=int(candidates[np.argmin(np.linalg.norm(xy[candidates],axis=1))])
    remaining=np.flatnonzero(allowed&(np.arange(len(agents))!=ego)&(np.arange(len(agents))!=target))
    remaining=remaining[np.argsort(np.linalg.norm(xy[remaining],axis=1))][:28]
    mapping=np.r_[ego,target,remaining].astype(int)
    heading=agents[mapping,4]+theta
    states=np.c_[xy[mapping],np.linalg.norm(agents[mapping,2:4],axis=1),np.cos(heading),np.sin(heading),agents[mapping,5:7]]
    local_lanes=(scene['lanes']-center)@rot.T
    lane_ids=[];lines=[]
    for i,line in enumerate(local_lanes):
        mask=(np.abs(line)<32).all(1)
        if mask.sum()>=2:lane_ids.append(i);lines.append(resample_polyline(line[mask],20))
    if not lines:return None,'no_lane_in_fov'
    order=np.argsort([np.linalg.norm(line,axis=1).min() for line in lines])[:100]
    lane_ids=np.asarray(lane_ids)[order];lanes=np.asarray(lines)[order]
    edges=get_edge_index_complete_graph(len(lanes)).numpy();labels=[];G=scene['lane_graph']
    for src,dst in edges.T:
        a,b=int(lane_ids[src]),int(lane_ids[dst])
        # Official metric converter interprets class 1 as src predecessor
        # of dst, i.e. a directed successor edge src -> dst.
        label=5 if a==b else 1 if G.has_edge(a,b) else 2 if G.has_edge(b,a) else 0
        labels.append(label)
    conn=np.eye(6)[labels];classes=categories[mapping]-1
    data=graph(len(states),len(lanes),1,states,np.eye(3)[classes],lanes,conn,cfg.ae.dataset)
    with torch.no_grad():za,zl,_,_=model.forward_encoder(data,return_stats=True)
    base={'states':states.astype(np.float32),'lanes':lanes.astype(np.float32),'classes':classes}
    payload={'za':za.cpu().numpy(),'zl':zl.cpu().numpy(),'base':base,'conn':conn,'map_id':1,
             'mapping':mapping,'center':center,'rot':rot,'theta':theta}
    return payload,None


def apply_residual(scene,edited,payload):
    """Keep map, ego, route and actor existence exact. Transfer selected crop edits.

    Speed/heading deltas rotate and rescale the ORIGINAL velocity, preserving
    its heading offset instead of spuriously aligning all velocities to yaw.
    """
    result=copy.deepcopy(scene);old=payload['base']['states'];new=edited['states']
    mapping=payload['mapping'];rot=payload['rot'];center=payload['center']
    for local_idx,global_idx in enumerate(mapping):
        if local_idx==0:continue # identical ego/route initial condition for every arm
        current=result['agents'][global_idx,0];original=scene['agents'][global_idx,0]
        current[:2]=new[local_idx,:2]@rot+center
        angle=float(np.arctan2(new[local_idx,4],new[local_idx,3])-np.arctan2(old[local_idx,4],old[local_idx,3]))
        angle=np.arctan2(np.sin(angle),np.cos(angle))
        current[4]=original[4]+angle
        speed0=np.linalg.norm(original[2:4]);speed1=max(0.,float(new[local_idx,2]))
        r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        current[2:4]=(original[2:4]@r.T)*(speed1/max(speed0,1e-8)) if speed0>1e-8 else speed1*np.array([np.cos(current[4]),np.sin(current[4])])
        current[5:7]=new[local_idx,5:7]
    return result


def global_scene_arrays(scene):
    a=scene['agents'][:,0];types=scene['agent_types'].argmax(1)
    states=np.c_[a[:,:2],np.linalg.norm(a[:,2:4],axis=1),np.cos(a[:,4]),np.sin(a[:,4]),a[:,5:7]]
    # Unsupported original classes are not vehicles in collision diagnostics.
    classes=np.where(types==1,0,1)
    return {'states':states,'classes':classes,'lanes':scene['lanes']}
