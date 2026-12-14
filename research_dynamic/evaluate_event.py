"""Trajectory-only acceptance. Missing road boundaries are tracked separately."""
import numpy as np

from prepare_cohort import Route


def heading(states):
    return np.stack((np.cos(states[...,4]), np.sin(states[...,4])), axis=-1)


def pairs_at_frame(states, mask):
    ids = np.flatnonzero(mask & np.isfinite(states).all(axis=1) & (states[:,5:7] > 0).all(axis=1))
    ia, ib = np.triu_indices(len(ids),1)
    a, b = states[ids[ia]], states[ids[ib]]
    delta = b[:,:2] - a[:,:2]
    near = np.sum(delta**2,axis=1) <= (np.linalg.norm(a[:,5:7],axis=1)/2+np.linalg.norm(b[:,5:7],axis=1)/2)**2
    a,b,delta,ia,ib = (x[near] for x in (a,b,delta,ia,ib))
    u,v = heading(a),heading(b)
    u_side,v_side = u[:,::-1]*[-1,1],v[:,::-1]*[-1,1]
    axes = np.stack((u,u_side,v,v_side),axis=1)
    def radius(front,side,state):
        return (np.abs(np.einsum("nki,ni->nk",axes,front))*state[:,5,None]
                +np.abs(np.einsum("nki,ni->nk",axes,side))*state[:,6,None])/2
    overlap = np.all(np.abs(np.einsum("nki,ni->nk",axes,delta)) <= radius(u,u_side,a)+radius(v,v_side,b),axis=1)
    return [(int(i),int(j)) for i,j in zip(ids[ia[overlap]],ids[ib[overlap]])]


def run_start(mask, n):
    if len(mask) < n:
        return []
    return np.flatnonzero(np.convolve(mask.astype(int),np.ones(n,dtype=int),mode="valid")==n).tolist()


def projected_claim(ego, actor, shown, route):
    se,de,te = route.project(ego[:,:2])
    sa,da,ta = route.project(actor[:,:2])
    gap = sa-se-(ego[:,5]+actor[:,5])/2
    closing = np.sum(ego[:,2:4]*te-actor[:,2:4]*ta,axis=1)
    same = shown & (de<=1.75) & (da<=1.75)
    same &= (np.sum(heading(actor)*ta,axis=1)>=0.85) & (np.sum(heading(ego)*te,axis=1)>=0.85)
    ttc = np.full(len(ego), np.inf)
    approaching = same & (gap>0) & (closing>0.05)
    ttc[approaching] = gap[approaching]/closing[approaching]
    drac = np.square(closing[approaching])/(2*gap[approaching])
    return gap, da, same, ttc, drac


def finite_min(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    return float(valid.min()) if len(valid) else None


def pet_at_point(ego, actor, shown, point, dt):
    def occupancy(states, present):
        q = np.asarray(point) - states[:,:2]
        h = heading(states)
        perp = h[:,::-1]*[-1,1]
        return np.flatnonzero(present & (np.abs(np.sum(q*h,axis=1))<=states[:,5]/2)
                             & (np.abs(np.sum(q*perp,axis=1))<=states[:,6]/2))
    a,b = occupancy(ego,np.ones(len(ego),bool)),occupancy(actor,shown)
    if not len(a) or not len(b) or (np.diff(a)>1).any() or (np.diff(b)>1).any():
        return None,None
    pet = max(0, int(max(a[0],b[0])-min(a[-1],b[-1])-1))*dt
    order = "ego_first" if a[0]<b[0] else "target_first" if b[0]<a[0] else "same_sample"
    return float(pet),order


def evaluate(case, data, frames, visibility, terminal, cfg):
    dt = cfg["pilot"]["dt_s"]
    q = cfg["thresholds"]
    j = case["target_index"]
    ego,actor = frames[:,-1],frames[:,j]
    shown = visibility[:,j]
    actual_pairs = [pairs_at_frame(s,m) for s,m in zip(frames,visibility)]
    key = (j,frames.shape[1]-1)
    pair_hit = np.array([key in p for p in actual_pairs])
    non_target_pairs = sorted({p for pairs in actual_pairs for p in pairs if p!=key})
    event_success = False
    detail = {}
    route = Route(data["route"])
    gap, lateral, same, ttc, drac = projected_claim(ego,actor,shown,route)
    speed = np.linalg.norm(frames[:,:,2:4],axis=2)
    vdiff = np.diff(speed,axis=0)/dt
    yaw = np.abs(np.angle(np.exp(1j*np.diff(frames[:,:,4],axis=0))))/dt
    accel = np.linalg.norm(np.diff(frames[:,:,2:4],axis=0),axis=2)/dt
    active_pair = visibility[:-1]&visibility[1:]
    jump = np.linalg.norm(np.diff(frames[:,:,:2],axis=0),axis=2)
    kinematics_ok = (np.isfinite(frames[visibility]).all() and
                     not np.any((speed>q["max_kinematic_speed_mps"])&visibility) and
                     not np.any((accel>q["max_kinematic_accel_mps2"])&active_pair) and
                     not np.any((yaw>q["max_kinematic_yaw_rad_s"])&active_pair) and
                     not np.any((jump>np.maximum(speed[:-1],speed[1:])*dt+q["teleport_slack_m"])&active_pair))
    pet,order = None,None
    if case["event"]=="E1":
        n = q["brake_window_steps"]
        positions = [k for k in range(len(ego)-n) if same[k:k+n+1].all() and gap[k]>0
                     and (speed[k,j]-speed[k+n,j])/(dt*n)>=q["braking_mps2"]]
        for k in positions:
            e = min(len(ego),k+11)
            hit = pair_hit[k+1:e].any()
            response = bool((vdiff[k:e-1,-1]<=-q["response_mps2"]).any())
            if (finite_min(ttc[k+1:e]) is not None and np.min(ttc[k+1:e])<=q["ttc_s"] or hit) and (response or hit):
                event_success = True
        detail["brake_onset_frame_count"] = len(positions)
    elif case["event"]=="E2":
        centered = same & (gap>0) & (lateral<=q["cut_in_into_route_offset_m"])
        entries = [k for k in run_start(centered,q["cut_in_sustain_steps"]) if k>0 and not centered[k-1]]
        e = round(q["cut_in_junction_window_s"]/dt)
        event_success = any((ttc[max(0,k-e):k+e+1]<=q["ttc_s"]).any() or pair_hit[max(0,k-e):k+e+1].any() for k in entries)
        k = entries[0] if entries else None
        detail.update(entry_frame=k, entry_gap_m=None if k is None else float(gap[k]),
                      ego_min_accel_after_entry=None if k is None or k>=len(vdiff) else float(np.min(vdiff[k:k+e,-1])))
    else:
        pet,order = pet_at_point(ego,actor,shown,case["case"]["crossing_xy"],dt)
        event_success = pet is not None and pet<=q["pet_s"]
        detail["crossing_order"] = order
    segments = [np.asarray(lane)[:,:2] for lane in data["lanes"] if len(lane)>1]
    road = [Route(points) for points in segments if np.any(np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-8)]
    if road:
        min_distance = np.min([lane.project(actor[:,:2])[1] for lane in road],axis=0)
        road_valid = not terminal.get("off_route",False) and not run_start(shown & (min_distance>q["road_center_corridor_m"]),q["road_grace_steps"])
        road_valid = bool(road_valid)
    else:
        min_distance,road_valid = [],None
    labels = []
    if not event_success:
        labels.append("event_not_observed")
    if not kinematics_ok:
        labels.append("kinematic_or_background_discontinuity")
    if non_target_pairs:
        labels.append("non_target_contact")
    if not road_valid:
        labels.append("road_proxy_failed_or_unavailable")
    if pair_hit[0]:
        labels.append("initial_target_overlap")
    if not shown.any():
        labels.append("target_never_observed")
    return {"target_event_success":bool(event_success), "joint_proxy_success":not labels,
            "road_valid_proxy":road_valid,"true_offroad":None,"background_kinematic_valid":bool(kinematics_ok),
            "non_target_collisions":non_target_pairs,"target_collision":bool(pair_hit.any()),
            "initial_target_overlap":bool(pair_hit[0]),"ttc_s":finite_min(ttc) if case["event"]!="E3" else None,
            "pet_s":pet,"drac_max_mps2":float(drac.max()) if len(drac) and case["event"]!="E3" else None,
            "min_positive_net_gap_m":finite_min(gap[same&(gap>0)]) if case["event"]!="E3" else None,
            "target_centerline_distance_p95_m":float(np.percentile(min_distance[shown],95)) if len(min_distance) and shown.any() else None,
            "target_coverage_fraction":float(shown.mean()),"failure_categories":labels,"event_details":detail,
            "proxy_only":True}

