"""Freeze target roles from initial geometry and audit nested candidate pools."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
import sys

import numpy as np
from shapely.geometry import LineString, Point

from generate_k16 import HERE, OLD, VALIDATION, ROOT, ACQUISITION, load, save
from prepare import map_input, snapshot_input, choose_target
from rerank import get_metrics, pick, occupancy_diversity
from map_adapter import wrapped
from run import Route
from utils.geometry import normalize_agents

EVENTS=("E1","E2","E3")
NAMES={"M0":"C0","M1":"C1","M2":"D","M3":"C3","M4":"B","M5":"C4"}


def length_before(lane, index):
    return lane.stations[max(0,min(int(index),len(lane.stations)-1))]


def map_context(geo, lanes, frame, info):
    route_ids=info["original_route_lane_ids"]
    path=LineString(geo["route"])
    crosses={}
    for lid,lane in lanes.items():
        if lid in route_ids:
            continue
        geometry=LineString(frame.forward(lane.points))
        if not path.crosses(geometry):
            continue
        inter=path.intersection(geometry)
        if inter.geom_type!="Point":
            continue
        v=np.array(inter.coords[0])
        ps=path.project(inter); ls=geometry.project(inter)
        if not (0<ps<path.length and 0<ls<geometry.length):
            continue
        crosses[lid]=(v,ps,ls,geometry)
    return path,crosses


def relation(a, b, original, actor_station):
    for side in ("left_neighbors","right_neighbors"):
        for ref in original[a].data.get(side,[]):
            if ref.get("feature_id")==b and (
                length_before(original[a],ref.get("self_start_index",0)) <= actor_station <=
                length_before(original[a],ref.get("self_end_index",len(original[a].stations)-1))):
                return side
    return None


def qualify(c, geo, lanes, frame, scene, maps):
    sim,_,ids=snapshot_input(c,geo,frame)
    rows={r["id"]:r for r in c["metrics"]["rows"]}
    states=sim["agents"][:,0]; ego=states[-1]
    native_xy=normalize_agents(states[:,None,:5].copy(),{"center":ego[:2],"yaw":ego[4]})[:,0,:2]
    native_fov=np.max(np.abs(native_xy),axis=1)<40
    route_ids=scene["original_route_lane_ids"]
    route=Route(geo["route"])
    rp,es,et=route.project(ego[:2])
    heading=float(ego[4]); v=float(np.linalg.norm(ego[2:4]))
    tok0=rows.get(0,{})
    ego_lane=tok0.get("lane_id")
    e1=choose_target(sim)
    output={"E1":{"status":"ineligible","reason":"archived route-headway rule did not assign target"},
            "E2":{"status":"unsupported","reason":"no unambiguous adjacent lane and directed merge witness"},
            "E3":{"status":"unsupported","reason":"no unambiguous forward proper centerline crossing"}}
    if e1:
        j=e1["target"]; token=ids[j]; target=states[j]
        output["E1"]={"status":"eligible","role":["same_route_nearest_lead",route_ids[0]],
                      **e1,"target_token":token,"ego_lane":ego_lane,"actor_lane":rows[token]["lane_id"],
                      "initial_target_speed_mps":float(np.linalg.norm(target[2:4])),
                      "relative_speed_mps":float(np.linalg.norm(target[2:4])-v),
                      "initial_object_present":bool(target[7]==1),"initially_in_native_fov":bool(native_fov[j])}
    p,crosses=maps
    possible2=[]; possible3=[]
    for j, z in enumerate(states[:-1]):
        token=ids[j]; r=rows.get(token)
        if not r or r["lane_id"] is None:
            continue
        lid=r["lane_id"]; local=lanes[lid]; speed=float(np.linalg.norm(z[2:4]))
        da=abs(wrapped(z[4]-heading))
        station, lat, direction=route.project(z[:2])
        longgap=float(station[0]-rp[0]); approach=local.project(r["world"])
        station_actor=float(approach[0])
        neighbor=relation(lid,ego_lane,lanes,station_actor) if ego_lane in lanes and lid!=ego_lane else None
        successor_ids=set(local.data.get("exit_lanes",[])) & set(route_ids)
        if neighbor and len(successor_ids)==1:
            output["E2"]={"status":"ineligible","reason":"documented aligned merge exists, initial position/speed screen fails"}
            next_lane=next(iter(successor_ids))
            if 2.5<=lat[0]<=5.8 and abs(longgap)<=30 and da<=np.pi/6 and min(speed,v)>=2:
                possible2.append((abs(longgap), token, {"status":"eligible","target":j,"target_token":token,
                        "role":["adjacent_merge",lid,next_lane,neighbor], "actor_lane":lid,"ego_lane":ego_lane,
                        "neighbor_direction":neighbor,"merge_successor":next_lane,"initial_target_offset_m":float(lat[0]),
                        "initial_longitudinal_center_gap_m":longgap,"initial_speeds_mps":[v,speed],
                        "initial_heading_delta_rad":da,"relative_speed_mps":speed-v,
                        "initial_object_present":bool(z[7]==1),"initially_in_native_fov":bool(native_fov[j])}))
        if lid in crosses and ego_lane in route_ids:
            output["E3"]={"status":"ineligible","reason":"documented crossing exists, initial heading/distance/ETA screen fails"}
            cross_x,es0,as0,aline=crosses[lid]
            da_x=as0-aline.project(Point(z[:2])); de=es0-p.project(Point(ego[:2]))
            if min(v,speed)>=2 and da>=np.pi/6 and 0<min(de,da_x) and max(de,da_x)<=30:
                eta=[de/v,da_x/speed]
                if max(eta)<=6 and abs(eta[0]-eta[1])<=3:
                    possible3.append((abs(eta[0]-eta[1]),token,{"status":"eligible","target":j,"target_token":token,
                             "role":["proper_crossing",lid,*np.round(cross_x,4).tolist()],"actor_lane":lid,"ego_lane":ego_lane,
                             "crossing_xy":cross_x.tolist(),"along_distances_m":[de,da_x],"initial_eta_s":eta,
                             "initial_speeds_mps":[v,speed],"heading_delta_rad":da,
                             "initial_object_present":bool(z[7]==1),"initially_in_native_fov":bool(native_fov[j])}))
    for kind, found in (("E2",possible2),("E3",possible3)):
        if found:
            output[kind]=min(found,key=lambda x:x[:2])[2]
    return output


def is_valid(v):
    return v["status"]=="eligible"


def pool_metrics(cases, assigned, indices, boundary_ok):
    a,b=indices["M2"],indices["M5"]
    comparisons={}
    for e in EVENTS:
        left,right=assigned[a][e],assigned[b][e]
        comparisons[e]={"both":is_valid(left) and is_valid(right),"both_distinct":a!=b and is_valid(left) and is_valid(right),
                         "roles_match":a!=b and is_valid(left) and is_valid(right) and left["role"]==right["role"]}
    danger=any(c["danger"] for c in cases)
    return {"eligibility_by_event":{e:sum(is_valid(x[e]) for x in assigned) for e in EVENTS},
            "any_eligible":sum(any(is_valid(q[e]) for e in EVENTS) for q in assigned),
            "indices":indices,"disagreement":a!=b,"boundary_comparable":boundary_ok,
            "selected_event_sets_differ":{e for e in EVENTS if is_valid(assigned[a][e])}!={e for e in EVENTS if is_valid(assigned[b][e])},
            "comparisons":comparisons,"danger_pool_support":danger,
            "danger_selected":{m:cases[i]["danger"] if danger else None for m,i in indices.items()},
            "candidate_diversity":occupancy_diversity(cases),
            "selected_metrics":{m:{k:cases[i][k] for k in ("collision","total_area","gap","crossing","left","right","boundary_support")}
                               for m,i in indices.items()}}


def compute(expanded):
    spec=load(HERE/"EXPERIMENT_PROTOCOL.json")
    admission=load(VALIDATION/"logs"/"history_and_admission.json")
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    rows={r["scenario_id"]:r for r in admission["scenes"]}
    bysid={}
    for p in admission["selected_pools"]:
        bysid.setdefault(p["scenario_id"],[]).append(p)
    results=[]
    selected=spec["windows"] if expanded else bysid
    for sid in selected:
        row=rows[sid]
        ordinal=row["ordinal"]
        geo,_,lanes,frame,meta=map_input(manifest[ordinal])
        ctx=map_context(geo,lanes,frame,meta)
        for p in bysid[sid]:
            seed=p["seed"]
            entry=OLD/"candidate_cache"/sid/f"{seed}.json"
            assert sha256(entry.read_bytes()).hexdigest()==p["pool_sha256"]
            old=load(entry)["candidates"]
            new=load(HERE/"candidate_cache"/sid/f"{seed}.json")["additions"] if expanded else []
            candidates=old+new
            values=[]
            for c in candidates:
                q=qualify(c,geo,lanes,frame,meta,ctx)
                if c["index"]<4:
                    e=p["candidates"][c["index"]]["e1_target"]
                    assert (e is not None)==is_valid(q["E1"])
                    assert e is None or e["decoder_token_id"]==q["E1"]["target_token"]
                values.append(q)
            scores=[get_metrics(c["metrics"]) for c in candidates]
            comparison={}
            for k in ([4,16] if expanded else [4]):
                choices,bok=pick(sid,seed,scores[:k],.25)
                indices={m:choices[n] for m,n in NAMES.items()}
                if k==4:
                    assert all(indices[m]==p["methods"][m]["chosen_id"] for m in NAMES)
                comparison[str(k)]=pool_metrics(scores[:k],values[:k],indices,bok)
            results.append({"scenario_id":sid,"ordinal":ordinal,"seed":seed,"partition":p["partition"],
                            "map_geometry_hash":manifest[ordinal]["map_geometry_sha256"],"route_lane_ids":meta["original_route_lane_ids"],
                            "candidates":values,"sizes":comparison})
        print("EVENT_AUDIT",ordinal,flush=True)
    save(HERE/("logs/k16_eligibility.json" if expanded else "event_eligibility.json"),results)


if __name__=="__main__":
    compute(sys.argv[1]=="expanded")
