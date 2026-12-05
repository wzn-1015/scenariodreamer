"""Frozen, auditable constraints and inference-time editing baselines."""
import copy
import numpy as np
import torch
from shapely.geometry import Polygon

LIMITS={'lane_increase_m':.2,'lane_absolute_m':1.5,'dimension_relative':.05,
        'heading_rad':np.deg2rad(5.),'collateral_xy_m':.1,'anchor_xy_m':.01,
        'speed_change_mps':1.,'lane_drift_m':.02}


def footprint(s):
    x,y,_,c,si,length,width=s
    rot=np.array([[c,-si],[si,c]])/max(np.hypot(c,si),1e-8)
    if length<=0 or width<=0:return Polygon()
    return Polygon(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[length/2,width/2] @ rot.T+[x,y])


def lane_distance(points,lanes):
    points=np.asarray(points);segments=np.asarray(lanes)
    start=segments[:,:-1].reshape(-1,2);end=segments[:,1:].reshape(-1,2);d=end-start
    delta=points[:,None,:]-start[None]
    t=np.clip((delta*d).sum(-1)/np.maximum((d*d).sum(-1),1e-12),0,1)
    return np.linalg.norm(delta-t[:,:,None]*d,axis=-1).min(axis=1)


def collision_pairs(scene):
    idx=np.flatnonzero(scene['classes']==0);boxes={int(i):footprint(scene['states'][i]) for i in idx}
    return {(int(i),int(j)) for p,i in enumerate(idx) for j in idx[p+1:]
            if boxes[int(i)].intersection(boxes[int(j)]).area>1e-8}


def feasibility(candidate,base,target,anchor=0,limits=None):
    c={**LIMITS,**(limits or {})};s=candidate['states'];b=base['states'];violations=[]
    if s.shape!=b.shape or not np.isfinite(s).all():return {'feasible':False,'violations':['nonfinite_or_shape']}
    if not np.array_equal(candidate['classes'],base['classes']):violations.append('classes')
    vehicle=base['classes']==0
    shape=np.max(np.abs(s[:,5:7]-b[:,5:7])/np.maximum(np.abs(b[:,5:7]),.1))
    if shape>c['dimension_relative']+1e-6 or np.any(s[:,5:7]<=0):violations.append('shape')
    angle=np.arctan2(s[:,4],s[:,3])-np.arctan2(b[:,4],b[:,3])
    heading=np.max(np.abs(np.arctan2(np.sin(angle),np.cos(angle))))
    if heading>c['heading_rad']+1e-6:violations.append('heading')
    distances=lane_distance(s[:,:2],base['lanes']);original=lane_distance(b[:,:2],base['lanes'])
    if np.any(distances[vehicle]>np.maximum(c['lane_absolute_m'],original[vehicle]+c['lane_increase_m'])+1e-6):violations.append('lane')
    other=np.arange(len(b))!=target
    collateral=np.linalg.norm(s[other,:2]-b[other,:2],axis=1).max() if other.any() else 0.
    if collateral>c['collateral_xy_m']+1e-6:violations.append('collateral')
    if np.linalg.norm(s[anchor,:2]-b[anchor,:2])>c['anchor_xy_m']+1e-6:violations.append('anchor')
    if np.max(np.abs(s[:,2]-b[:,2]))>c['speed_change_mps']+1e-6:violations.append('speed')
    lane_drift=float(np.linalg.norm(candidate['lanes']-base['lanes'],axis=-1).max())
    if lane_drift>c['lane_drift_m']+1e-6:violations.append('map')
    new_pairs=collision_pairs(candidate)-collision_pairs(base)
    if new_pairs:violations.append('collision')
    return {'feasible':not violations,'violations':violations,'max_dimension_fraction':float(shape),
            'max_heading_change_rad':float(heading),'collateral_max_m':float(collateral),
            'target_lane_distance_m':float(distances[target]),'new_collision_pairs':len(new_pairs)}


def geometric_candidate(base,target,desired,intensity):
    result={k:v.copy() for k,v in base.items()}
    result['states'][target,:2]=base['states'][target,:2]+intensity*(desired-base['states'][target,:2])
    return result


def repair_candidate(candidate,base,target,anchor=0,limits=None):
    """Common output-space feasibility backtracking, also used by geometric control.

    Rejected edits count as failures to attain the requested intensity, never
    disappear from the denominator. No source scene is removed.
    """
    for scale in (1.,.5,.25,.125,.0625,.03125,.015625):
        trial={'states':base['states']+scale*(candidate['states']-base['states']),
               'lanes':base['lanes']+scale*(candidate['lanes']-base['lanes']),
               'classes':candidate['classes'].copy()}
        if feasibility(trial,base,target,anchor,limits)['feasible']:return trial,scale
    return {k:v.copy() for k,v in base.items()},0.


def torch_lane_distance(points,lanes):
    start=lanes[:,:-1].reshape(-1,2);delta=lanes[:,1:].reshape(-1,2)-start
    offset=points[:,None,:]-start[None]
    t=((offset*delta).sum(-1)/delta.square().sum(-1).clamp_min(1e-8)).clamp(0,1)
    return (offset-t[:,:,None]*delta).square().sum(-1).clamp_min(1e-12).sqrt().min(1).values


def optimize_latent(base_latent,decode,target,desired,anchor=0,weight=1.,steps=50,
                    budget=.35,learning_rate=.04,ablation=None):
    """No weight training. Return best endpoint under a fixed objective."""
    z=base_latent.detach()
    with torch.no_grad():b,l=decode(z);b=b.detach();l=l.detach()
    delta=torch.zeros_like(z[target],requires_grad=True)
    opt=torch.optim.Adam([delta],lr=learning_rate)
    other=torch.arange(len(z),device=z.device)!=target
    original_lane=torch_lane_distance(b[:,:2],l)
    best_delta=delta.detach().clone();best=float('inf')
    for _ in range(steps):
        opt.zero_grad();changed=z.clone();changed[target]=z[target]+delta
        s,lanes=decode(changed)
        loss=(s[target,:2]-desired).square().mean()+.02*delta.square().mean()
        loss+=2*(s[anchor,:2]-b[anchor,:2]).square().mean()+.5*(s[other,:2]-b[other,:2]).square().mean()
        if weight:
            if ablation!='no_shape':
                size=((s[:,5:7]-b[:,5:7])/(b[:,5:7].abs().clamp_min(.1)*.05)).square().mean()
                heading=(s[:,3:5]-b[:,3:5]).square().mean()/.087**2
                speed=(s[:,2]-b[:,2]).square().mean()
                loss+=weight*(size+heading+speed)
            if ablation!='no_lane':
                dist=torch_lane_distance(s[:,:2],l)
                exceed=torch.relu(dist-torch.maximum(original_lane+.2,torch.full_like(dist,1.5)))
                loss+=weight*10*exceed.square().mean()
            loss+=weight*(lanes-l).square().mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite steering objective')
        if float(loss)<best:best=float(loss);best_delta=delta.detach().clone()
        loss.backward();opt.step()
        with torch.no_grad():
            delta*=torch.clamp(torch.as_tensor(budget,device=delta.device)/delta.square().mean().sqrt().clamp_min(1e-12),max=1.)
    endpoint=z.clone();endpoint[target]+=best_delta
    return endpoint.detach()
