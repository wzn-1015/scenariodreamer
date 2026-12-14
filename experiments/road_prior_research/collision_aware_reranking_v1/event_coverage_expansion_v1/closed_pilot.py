"""Replay the frozen selector union once per candidate, with role-aware outcomes."""

from collections import defaultdict, Counter
from pathlib import Path
import json
import math
import sys

import numpy as np

from generate_k16 import HERE, OLD, VALIDATION, REPAIR, ROOT, ACQUISITION, load, save, sha256, torch
from static_analysis import EVENTS, METHODS, differences
from prepare import map_input
sys.path.insert(0,str(REPAIR))
import run_repair as repaired
from evaluate_event import projected_claim, run_start, pet_at_point, finite_min, Route
from map_adapter import Frame, evaluate as evaluate_lanes, wrapped


def sample_paths(sid,seed,cid):
    raw=OLD/"candidate_cache"/sid/f"{seed}.json"
    if cid<4:
        native=REPAIR/"trajectories"/"smoke"/f"repair_{sid}_{seed}_{cid}.json"
        return raw,native
    return HERE/"candidate_cache"/sid/f"{seed}.json",None


def pairs(data):
    return {tuple(sorted(p)) for p in data}


def edge_supported(states, visible, j, frame, lanes):
    measured=set()
    for batch, visible_at_t in zip(states,visible):
        crop=Frame(frame.inverse(batch[-1,:2]), frame.angle)
        actors=[{"id":i,"type":1,"world":frame.inverse(batch[i,:2]).tolist(),
                 "yaw":wrapped(batch[i,4]-frame.angle),"length":float(batch[i,5]),
                 "width":float(batch[i,6]),"ego":i==len(batch)-1}
                for i in (j,len(batch)-1) if visible_at_t[i] and i not in measured]
        for row in evaluate_lanes(actors,lanes,crop,32.,None):
            if row["g1"] and "road_edge/TYPE_ROAD_EDGE_BOUNDARY" in row["g2"].values():
                measured.add(row["id"])
        if len(measured)==2:
            return True
    return False


def evaluate(frozen, run, trace, candidate, geo, lanes, frame, proto):
    metrics=run.get("metrics")
    if metrics is None:
        return {"run_failed":True,"events":{e:{"occurred":None,"valid":None} for e in EVENTS}}
    with np.load(trace) as a:
        states=a["states"]; visible=a["visible"]; ids=a["decoder_token_ids"]
        active=a["active"]
    route=Route(geo["route"]); ego=states[:,-1]; dt=proto["dt_s"]; h=proto["thresholds"]
    hit=pairs(metrics["dynamic_overlaps"]); initial=pairs(metrics["t0_initial_overlaps"])
    nominated={tuple(sorted((0,v["target_token"]))) for v in frozen.values() if v["status"]=="eligible"}
    non_target=bool(hit-nominated) if nominated else None
    event={}
    generic_ttc=[]; generic_drac=[]
    tracked={t["target_token"] for t in frozen.values() if t["status"]=="eligible"}
    for j, tok in enumerate(ids[:-1]):
        if tok in tracked or candidate["classes"][int(tok)]!=0:
            continue
        _gap,_lat,_same,ttc,drac=projected_claim(ego,states[:,j],visible[:,j],route)
        generic_ttc.extend(ttc[np.isfinite(ttc)].tolist())
        generic_drac.extend(drac.tolist())
    for e,target in frozen.items():
        if target["status"]!="eligible":
            event[e]={"occurred":None,"valid":None,"reason":target["status"]}
            continue
        j=target["target"]; tok=target["target_token"]
        assert ids[j]==tok
        self_pair=tuple(sorted((0,tok)))
        actor=states[:,j]; seen=visible[:,j]
        ttc=pet=drac=None
        if e=="E1":
            occurred=metrics["target_event"]
            ttc=metrics["target_ttc_s"]; drac=metrics["target_drac_max_mps2"]
        elif e=="E2":
            gap,lateral,same,ts,ds=projected_claim(ego,actor,seen,route)
            centered=same & (gap>0) & (lateral<=h["cut_in_into_route_offset_m"])
            enters=[k for k in run_start(centered,h["cut_in_sustain_steps"]) if k>0 and not centered[k-1]]
            radius=round(h["cut_in_junction_window_s"]/dt)
            # For the contact branch enforce exact step adjacency, not a hit anywhere in the trace.
            within=lambda k:range(max(1,k-radius),min(len(states),k+radius+1))
            from evaluate_event import pairs_at_frame
            pair_slot=(j,len(ids)-1)
            def new_contact(frame):
                a1=set(pairs_at_frame(states[frame],visible[frame]))
                a0=set(pairs_at_frame(states[frame-1],visible[frame-1]))
                return pair_slot in a1-a0
            occurred=any(any(ts[k2]<=h["ttc_s"] or new_contact(k2) for k2 in within(k)) for k in enters)
            ttc=finite_min(ts); drac=float(max(ds)) if len(ds) else None
        else:
            pet,_=pet_at_point(ego,actor,seen,target["crossing_xy"],dt)
            occurred=bool(pet is not None and pet<=h["pet_s"])
        valid=None
        if occurred is False or bool(hit-{self_pair}) or initial or metrics["road_off_edge"] is True or not metrics["kinematics_ok"]:
            valid=False
        elif occurred and e=="E1":
            valid=metrics["valid_target"]
        elif occurred and edge_supported(states,visible,j,frame,lanes):
            valid=True
        event[e]={"occurred":occurred,"valid":valid,"target_token":tok,"role":target["role"],"target_collision":self_pair in hit,
                  "non_target_collision":bool(hit-{self_pair}),"target_visible_frames":int(seen.sum()),"target_active_frames":int(active[:,j].sum()),
                  "ttc_s":ttc,"pet_s":pet,"drac_mps2":drac}
    return {"run_failed":False,"events":event,"non_target_collision":non_target,
            "non_target_ttc_s":min(generic_ttc,default=None),"non_target_pet_s":None,
            "non_target_drac_mps2":max(generic_drac,default=None),
            "all_dynamic_collision":metrics["any_dynamic_collision"],"initial_overlap":bool(initial),
            "road_off_edge":metrics["road_off_edge"],"road_supported_frames":metrics["supported_outer_edge_vehicle_frames"],
            "road_crossing_frames":metrics["outer_edge_crossing_vehicle_frames"],"kinematics_ok":metrics["kinematics_ok"],
            "dynamics":{k:{"count":len(v),"median":float(np.median(v)) if v else None,
                           "p05_p95":np.quantile(v,[.05,.95]).tolist() if v else None} for k,v in metrics["dynamics"].items()}}


def main():
    schedule=load(HERE/"logs"/"rollout_schedule.json")
    if not schedule["passed"]:
        save(HERE/"logs"/"closed_loop_summary.json",{"status":"not_authorized_by_pre_frozen_gate","executed_new":0,"evaluated_union":0})
        return
    read_proto=load(VALIDATION/"EXPERIMENT_PROTOCOL.json")
    assert len(schedule["trials"])<=144
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    repaired.HERE=HERE
    inputs=HERE/"logs"/"selected_inputs"
    inputs.mkdir(parents=True,exist_ok=True)
    repaired.ARCHIVE=inputs
    env,planner=repaired.runtime()
    old_run=REPAIR/"logs"/"runtime.json"
    assert load(HERE/"logs"/"runtime.json")["ctrl_sim_checkpoint_sha256"]==load(old_run)["ctrl_sim_checkpoint_sha256"]
    done=[]
    maps={}
    groups=defaultdict(list)
    for r in schedule["trials"]:
        groups[r["scenario_id"],r["seed"]].append(r)
    for (sid,seed), trials in groups.items():
        ordinal=trials[0]["ordinal"]
        if ordinal not in maps:
            geo,_src,lanes,frame,_=map_input(manifest[ordinal])
            maps[ordinal]=geo,lanes,frame
        geo,lanes,frame=maps[ordinal]
        archived=load(OLD/"candidate_cache"/sid/f"{seed}.json")["candidates"]
        extra=load(HERE/"candidate_cache"/sid/f"{seed}.json")["additions"]
        selected=[None]*16
        for t in trials:
            selected[t["candidate_id"]]=(archived+extra)[t["candidate_id"]]
        input_path=inputs/"candidate_cache"/sid/f"{seed}.json"
        if not input_path.exists():
            save(input_path,{"candidates":selected})
        pool={"scenario_id":sid,"seed":seed,"pool_sha256":sha256(input_path.read_bytes()).hexdigest(),
              "candidates":[{"e1_target":None} for _ in range(16)]}
        for t in trials:
            cid=t["candidate_id"]; events=t["frozen_targets"]
            source,native=sample_paths(sid,seed,cid)
            target=events["E1"]
            pool["candidates"][cid]["e1_target"]={**target,"decoder_token_id":target["target_token"]} if target["status"]=="eligible" else None
            if native:
                r=load(native)
                trace=native.with_suffix(".npz")
                assert sha256(trace.read_bytes()).hexdigest()==r["trajectory_sha256"]
            else:
                with torch.no_grad():
                    r=repaired.execute(env,planner,{"ordinal":ordinal},pool,cid,geo,lanes,frame,"smoke","K16",read_proto)
                trace=HERE/r["trace_relative"]
            outcome=evaluate(events,r,trace,selected[cid],geo,lanes,frame,read_proto)
            stamp={**t,"source_trace":str(trace),"trajectory_sha256":r["trajectory_sha256"],"steps":r["steps"],"failure":r["failure"],
                   "candidate_cache_sha256":sha256(source.read_bytes()).hexdigest(),"status":r["status"],"outcome":outcome}
            out=HERE/"logs"/"rollout_observations"/f"{sid}_{seed}_{cid}.json"
            if not out.exists():
                save(out,stamp)
            if outcome.get("run_failed") or outcome.get("non_target_collision") or outcome.get("road_off_edge") is True:
                f=HERE/"failure_cases"/f"{sid}_{seed}_{cid}.json"
                if not f.exists():
                    save(f,stamp)
            done.append(stamp)
            print("CLOSED_PILOT",len(done),ordinal,seed,cid,"reuse" if native else "new",r["steps"],r["status"],flush=True)
    save(HERE/"logs"/"closed_loop_summary.json",{"status":"executed_pilot","evaluated_union":len(done),
                    "executed_new":sum(not t["old_repaired_trajectory_reuse"] for t in done),
                    "reused_repaired":sum(t["old_repaired_trajectory_reuse"] for t in done)})


if __name__=="__main__":
    main()
