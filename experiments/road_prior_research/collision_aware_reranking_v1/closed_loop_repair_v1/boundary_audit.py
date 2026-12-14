"""Audit raw outer-edge support and measure split-footprint area offline."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import split, unary_union

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"closed_loop_validation_v1"
sys.path.insert(0,str(OLD))
from prepare import ACQUISITION, ARCHIVE, load, map_input, save
from map_adapter import Frame, boundary_hit, evaluate, wrapped

OUTER="road_edge/TYPE_ROAD_EDGE_BOUNDARY"


def signed_margin(lane, xy, side, edge):
    _,d,_,_,strike,origin,tan=lane.project(xy)
    if abs(strike)>1e-6:
        return None
    norm=np.array([-tan[1],tan[0]])
    intersection=boundary_hit(origin,norm,edge)
    if intersection is None:
        return None
    return float((1 if side=="left" else -1)*((intersection-origin)@norm - d))


def outside_polygon(lane, row, edge_sides):
    """Split against actual mapped edge curves, preserving local support NA."""
    box=Polygon(row["corners_world"])
    pieces_outside=[]
    centers={}
    for side in edge_sides:
        edgeid=row["g1"][f"{side}_boundary_id"]
        curve=next(x[-1] for x in lane.spans[side] if x[2]==edgeid)
        centers[side]=signed_margin(lane,row["world"],side,curve)
        pieces=list(split(box,curve).geoms)
        if not pieces or abs(sum(x.area for x in pieces)-box.area)>1e-6 or centers[side] is None:
            return None, centers
        for g in pieces:
            p=np.asarray(g.representative_point().coords[0])
            d=signed_margin(lane,p,side,curve)
            if d is None:
                return None,centers
            if d < -1e-8:
                pieces_outside.append(g)
    return float(unary_union(pieces_outside).area) if pieces_outside else 0.,centers


def vehicle_frames(npz,candidate):
    ids=npz["decoder_token_ids"]
    valid=np.asarray(candidate["classes"])[ids]==0
    return int((npz["visible"]&valid).sum())


def records(kind, locate, manifest):
    cache={}
    data=[]
    for p in sorted(locate.glob("*.json")):
        r=load(p)
        if r["status"]!="completed" or r["metrics"] is None:
            continue
        k,seed,sid,ordinal=(r[q] for q in ("candidate_id","seed","scenario_id","ordinal"))
        raw=load(ARCHIVE/"candidate_cache"/sid/f"{seed}.json")["candidates"][k]
        m=r["metrics"]
        with np.load(p.with_suffix(".npz")) as z:
            total=vehicle_frames(z,raw)
            detected=m["outer_edge_crossing_vehicle_frames"]
            eligible=m["supported_outer_edge_vehicle_frames"]
            base={"ordinal":ordinal,"scenario_id":sid,"seed":seed,"candidate_id":k,
                  "trace":p.with_suffix(".npz").name,"ego_id":int(z["decoder_token_ids"][-1]),
                  "vehicle_frames":total,"supported_vehicle_frames":eligible,"crossings":detected,
                  "native_off_route":r["native_terminal"]["off_route"],
                  "supported_domain_result":"violation" if detected else "compliant_on_supported_frames" if eligible else "unknown",
                  "full_trajectory_class":"violation" if detected else "compliant" if total and eligible==total else "unknown"}
            if kind=="historical" or detected:
                if ordinal not in cache:
                    _,_,lanes,frame,_=map_input(manifest[ordinal])
                    cache[ordinal]=lanes,frame
                lanes,frame=cache[ordinal]
                tags=Counter()
                instances=[]
                ids=z["decoder_token_ids"]
                vehicle=np.asarray(raw["classes"])[ids]==0
                for t,(states,visible) in enumerate(zip(z["states"],z["visible"])):
                    ego=states[-1]
                    crop=Frame(frame.inverse(ego[:2]),frame.angle)
                    actors=[{"id":int(ids[i]),"world":frame.inverse(row[:2]).tolist(),"yaw":wrapped(row[4]-frame.angle),
                             "speed":float(np.linalg.norm(row[2:4])),"type":1,"length":float(row[5]),"width":float(row[6]),"ego":i==len(ids)-1}
                            for i,row in enumerate(states) if vehicle[i] and visible[i]]
                    for item in evaluate(actors,lanes,crop,32.,None):
                        if not item["g1"]:
                            tags[item["boundary_status"]]+=1
                            continue
                        sides=[side for side in ("left","right") if item["g2"][f"{side}_type"]==OUTER]
                        if not sides:
                            tags["lane_supported_no_outer_edge"]+=1
                            continue
                        tags["outer_edge_supported"]+=1
                        if all(item["g1"][f"{side}_clearance_m"]>=0 for side in sides):
                            continue
                        area,center=outside_polygon(lanes[item["lane_id"]],item,sides)
                        instances.append({"step":t,"decoder_token_id":item["id"],"ego":item["ego"],
                                          "lane_id":item["lane_id"],"outer_sides":sides,"signed_center_margin_m":center,
                                          "center_inside_measured_edge":all(v is not None and v>0 for v in center.values()),
                                          "partial_footprint_outside_m2":area,
                                          "box_area_m2":item["length"]*item["width"]})
                assert tags["outer_edge_supported"]==eligible and len(instances)==detected, (p,tags,eligible,detected)
                base.update(reasons=dict(tags),crossing_frames=instances)
            data.append(base)
    return data


def aggregate(rows):
    return {"completed_trajectories":len(rows),"trajectory_support":sum(r["supported_vehicle_frames"]>0 for r in rows),
            "trajectory_conservative_labels":dict(Counter(r["full_trajectory_class"] for r in rows)),
            "vehicle_frames":sum(r["vehicle_frames"] for r in rows),
            "supported_vehicle_frames":sum(r["supported_vehicle_frames"] for r in rows),
            "violation_frames":sum(r["crossings"] for r in rows),
            "old_style_observed_domain_labels":dict(Counter(r["supported_domain_result"] for r in rows))}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["historical","repaired"])
    phase=p.parse_args().phase
    source=OLD if phase=="historical" else HERE
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    rows=records(phase,source/"trajectories"/"smoke",manifest)
    save(HERE/"logs"/f"road_boundary_{phase}.json",{"cohort":phase,"summary":aggregate(rows),"records":rows,
          "area_scope":"Local original mapped road edge only; within-footprint polygon split; missing support stays null"})
