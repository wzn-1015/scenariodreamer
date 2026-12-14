"""Run archived snapshots through the unchanged native reactive simulator."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from shapely.geometry import Polygon

from prepare import (ACQUISITION, ARCHIVE, DT, HERE, ROOT, STEPS, load, map_input, save, sha, snapshot_input)
from map_adapter import Frame, evaluate as lane_evaluate, footprint, wrapped
sys.path[:0] = [str(ROOT / "experiments" / "merge_event_control"), str(ROOT / "research_dynamic")]
from rollout import VectorizedIDM, reproduce, stable_seed
from evaluate_event import pairs_at_frame, projected_claim, finite_min, Route
from simulator import Simulator


def plain(data):
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in data.items()}


def kinematic_error(old, new, threshold):
    speed0 = np.linalg.norm(old[2:4])
    speed1 = np.linalg.norm(new[2:4])
    displacement = float(np.linalg.norm(new[:2] - old[:2]))
    budget = float(max(speed0, speed1) * DT + threshold["teleport_slack_m"])
    if displacement > budget:
        return {"kind": "ego_position_discontinuity", "displacement_m": displacement, "observed_speed_budget_m": budget,
                "start_xy": old[:2].tolist(), "end_xy": new[:2].tolist(),
                "start_speed_mps": float(speed0), "end_speed_mps": float(speed1)}
    return None


def transition_metrics(states, visible, active, scenario, initial, geo, original_lanes, frame, target, token_ids, proto):
    t = len(states)
    vehicles = np.r_[scenario["agent_types"][:, 1] == 1, True]
    all_hits = []
    for actors, shown in zip(states, visible):
        hits = []
        for i, j in pairs_at_frame(actors, shown & vehicles):
            boxes = []
            for row in actors[[i, j]]:
                boxes.append(Polygon(footprint({"world": row[:2], "yaw": row[4], "length": row[5], "width": row[6]})))
            area = boxes[0].intersection(boxes[1]).area
            if area > proto["static_geometry_overlap_area_m2"]:
                hits.append((i, j))
        all_hits.append(set(hits))
    initial_hits = all_hits[0]
    # Deduplicate a sustained event. An initial overlap counts as dynamic only
    # after the pair has separated and then newly overlapped.
    transitions = set()
    for p, cur in zip(all_hits, all_hits[1:]):
        transitions.update(cur - p)
    events = set(transitions)
    tgt_index = None if not target else target["target"]
    tgt_pair = None if tgt_index is None else (tgt_index, len(token_ids)-1)
    non_target = None if tgt_pair is None else bool(events - {tgt_pair})
    speed = np.linalg.norm(states[:,:,2:4], axis=2)
    accel = np.diff(speed, axis=0) / DT
    yaw_rate = np.angle(np.exp(1j*np.diff(states[:,:,4], axis=0))) / DT
    accvec = np.linalg.norm(np.diff(states[:,:,2:4],axis=0),axis=2) / DT
    vd = visible & vehicles
    adjacent = vd[:-1] & vd[1:]
    dist = np.linalg.norm(np.diff(states[:,:,:2], axis=0), axis=2)
    q = proto["thresholds"]
    kin_ok = bool(not ((speed > q["max_kinematic_speed_mps"]) & vd).any() and
                  not (((accvec > q["max_kinematic_accel_mps2"]) |
                        (np.abs(yaw_rate) > q["max_kinematic_yaw_rad_s"]) |
                        (dist > np.maximum(speed[:-1], speed[1:])*DT + q["teleport_slack_m"])) & adjacent).any())
    target_event = target_ttc = target_drac = None
    generic_ttc, generic_drac = [], []
    route = Route(geo["route"])
    for index in np.flatnonzero(vehicles[:-1]):
        gap, lateral, same, ttc, drac = projected_claim(states[:,-1], states[:,index], visible[:,index], route)
        generic_ttc += ttc[np.isfinite(ttc)].tolist()
        generic_drac += drac.tolist()
        if index != tgt_index:
            continue
        target_ttc = finite_min(ttc)
        target_drac = float(drac.max()) if len(drac) else None
        n = q["brake_window_steps"]
        target_event = False
        for k in range(t - n):
            if not (same[k:k+n+1].all() and gap[k] > 0
                    and (speed[k,index] - speed[k+n,index]) / (DT*n) >= q["braking_mps2"]):
                continue
            end = min(t, k+11)
            contact = any(tgt_pair in (now-prev) for prev, now in zip(all_hits[k:end-1], all_hits[k+1:end]))
            response = bool((accel[k:end-1,-1] <= -q["response_mps2"]).any())
            target_event |= bool(((ttc[k+1:end] <= q["ttc_s"]).any() or contact) and (response or contact))
    supported, road_cross, any_lane_cross = 0, 0, 0
    offsets, distances, nnd = [], [], []
    roles = {"ego": {"eligible": 0, "offroad": 0}, "target": {"eligible": 0, "offroad": 0}}
    for actors, shown in zip(states, vd):
        obs = [{"id": i, "world": frame.inverse(row[:2]).tolist(), "yaw": wrapped(row[4]-frame.angle),
                "speed": float(np.linalg.norm(row[2:4])), "type": 1, "length": float(row[5]),
                "width": float(row[6]), "ego": i==len(token_ids)-1}
               for i,row in enumerate(actors) if shown[i]]
        obs_frame = Frame(frame.inverse(actors[-1,:2]), frame.angle)
        for r in lane_evaluate(obs, original_lanes, obs_frame, 32., None):
            if r["g0"] is not None:
                offsets.append(r["g0"]["d_m"])
                distances.append(r["g0"]["centerline_distance_m"])
            if r["nearest_neighbor_m"] is not None:
                nnd.append(r["nearest_neighbor_m"])
            b, labels = r["g1"], r["g2"]
            if b is None:
                continue
            any_lane_cross += min(b["left_clearance_m"], b["right_clearance_m"]) < 0
            edges = [side for side in ("left", "right") if labels[f"{side}_type"] == "road_edge/TYPE_ROAD_EDGE_BOUNDARY"]
            if not edges:
                continue
            supported += 1
            crossed = any(b[f"{side}_clearance_m"] < 0 for side in edges)
            road_cross += crossed
            role = "ego" if r["ego"] else "target" if r["id"] == tgt_index else None
            if role:
                roles[role]["eligible"] += 1
                roles[role]["offroad"] += int(crossed)
    truth_road = None if not supported else bool(road_cross)
    valid = None
    if target_event is not None:
        if not target_event or not kin_ok or bool(non_target) or bool(initial_hits) or bool(truth_road):
            valid = False
        elif not roles["ego"]["eligible"] or not roles["target"]["eligible"]:
            valid = None
        else:
            valid = True
    dynamics = {"speed": speed[vd].tolist(), "acceleration": accel[adjacent].tolist(),
                "jerk": (np.diff(accel, axis=0)/DT)[adjacent[:-1] & adjacent[1:]].tolist(),
                "yaw_rate": yaw_rate[adjacent].tolist(), "lateral_offset": offsets, "centerline_distance": distances,
                "nearest_neighbor": nnd, "vehicle_counts": vd.sum(1).tolist()}
    return {
        "t0_initial_overlaps": [[token_ids[i], token_ids[j]] for i,j in sorted(initial_hits)],
        "dynamic_overlaps": [[token_ids[i], token_ids[j]] for i,j in sorted(events)],
        "any_dynamic_collision": bool(events), "non_target_collision": non_target,
        "target_event": target_event,"valid_target": valid,"same_route_min_ttc_s": min(generic_ttc, default=None),
        "same_route_max_drac_mps2": max(generic_drac, default=None), "target_ttc_s":target_ttc,
        "target_drac_max_mps2":target_drac,"target_pet_s":None,"road_off_edge":truth_road,
        "supported_outer_edge_vehicle_frames":supported,"outer_edge_crossing_vehicle_frames":road_cross,
        "assigned_lane_crossing_vehicle_frames":int(any_lane_cross),"edge_roles":roles,
        "kinematics_ok":kin_ok,"starts_with_native_removed_tokens":int((~active[0,:-1]).sum()),
        "dynamics":dynamics}


def run_one(env, planner, case, target, geo, lanes, frame, ordinal, sid, seed, k, proto, phase):
    states, visibility, active, actions, rewards, plans = [], [], [], [], [], []
    token_ids = []
    output = HERE / "trajectories" / phase / f"{sid}_{seed}_{k}"
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = output.with_suffix(".json")
    if meta.exists():
        data = load(meta)
        if data["status"] != "completed":
            raise RuntimeError("Failed smoke already retained")
        return data
    sim, _, token_ids = snapshot_input(case, geo, frame)
    starts = sim["agents"][:,0].copy()
    env.load_initial_scene = lambda i: {**sim, "agents": sim["agents"].copy(), "agent_types": sim["agent_types"].copy()}
    clock = time.monotonic()

    def record(previous=None):
        actors = env.data_dict["agent"][-1]
        now = env.agent_active & ~env.left_scene
        observe = now if previous is None else (now | previous)
        # At reset no initial object disappears from the geometry audit.
        if previous is None:
            observe = np.ones_like(now)
        states.append(np.vstack((actors,env.ego_state)).copy())
        visibility.append(np.r_[observe & (actors[:,7] == 1), True])
        active.append(np.r_[now & (actors[:,7] == 1), True])

    failure, terminal_info = None, {}
    try:
        reproduce.setup_torch(stable_seed(sid, seed))
        torch.set_float32_matmul_precision("highest")
        obs = env.reset(0)
        planner.reset(obs.copy())
        record()
        if not np.array_equal(states[0], starts):
            raise ValueError("Initial state changed on reset")
        for step in range(STEPS):
            iteration = stable_seed(sid, seed, step, "closed-loop")
            np.random.seed(iteration)
            torch.manual_seed(iteration)
            previous = env.agent_active & ~env.left_scene
            plan = planner.act(obs.copy())
            if not np.isfinite(plan).all():
                raise ValueError("Nonfinite ego action")
            obs, terminal, terminal_info = env.step(plan)
            record(previous)
            actions.append(np.r_[env.data_dict["agent_next_action"],env.data_dict["ego_action"][-1].item()])
            rewards.append(np.asarray(env.data_dict["agent_next_rtg"]).copy())
            plans.append(plan.copy())
            if not np.isfinite(states[-1][visibility[-1]]).all():
                raise ValueError("Nonfinite simulated states")
            # This transition-level check is the existing longitudinal jump
            # tolerance. It catches a native pose snap masked by a valid t0.
            discontinuity = kinematic_error(states[-2][-1], states[-1][-1], proto["thresholds"])
            if discontinuity:
                failure = {"frame":step+1, **discontinuity}
                break
            if terminal:
                break
        if failure is None and not terminal:
            raise ValueError("Native simulator did not produce terminal status")
        metrics = transition_metrics(np.asarray(states), np.asarray(visibility), np.asarray(active),
                                     env.scenario_dict, starts, geo, lanes, frame, target, token_ids, proto) if failure is None else None
    except Exception:
        failure = {"kind":"exception","traceback":traceback.format_exc(),"frame":len(actions)}
        metrics = None
    with output.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, states=np.array(states), visible=np.array(visibility), active=np.array(active),
                            action_tokens=np.array(actions), sampled_returns=np.array(rewards), ego_plans=np.array(plans),
                            decoder_token_ids=np.array(token_ids), dt_s=np.array(DT), world_origin=frame.center, world_angle=frame.angle)
    result = {"status":"failed_safety_gate" if failure else "completed","phase":phase,"scenario_id":sid,"ordinal":ordinal,
              "seed":seed,"candidate_id":k,"target":target,"native_terminal":plain(terminal_info),
              "steps":len(actions),"wall_s":time.monotonic()-clock,"failure":failure,
              "trajectory_sha256":sha(output.with_suffix(".npz")),"metrics":metrics}
    save(meta,result)
    if failure:
        save(HERE/"failure_cases"/f"{sid}_{seed}_{k}.json",result)
        raise RuntimeError(f"Safety gate failed on {sid}, {seed}, {k}: {failure}")
    return result


def setup():
    # The native dataset initializer gets a new empty local input directory,
    # ensuring it can only see audit-allowlisted snapshots supplied by adapter.
    empty = HERE / "logs" / "empty_native_inputs"
    empty.mkdir(exist_ok=True)
    cfg = reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={STEPS}",
                            f"sim.dataset_path={empty.as_posix()}"])
    assert cfg.sim.dt == DT and not cfg.sim.simulate_vehicles_only and cfg.sim.behaviour_model.tilt == 10
    ctl_sha = sha(Path(cfg.sim.behaviour_model.model_path))
    assert ctl_sha == "8ed2d3a0546a06907f797224492c44b38013ae804af1de0fe9991814d12d0062"
    env = Simulator(cfg)
    planner = VectorizedIDM(cfg, env)
    from omegaconf import OmegaConf
    log = HERE / "logs" / "runtime.json"
    if not log.exists():
        save(log, {"sim": OmegaConf.to_container(cfg.sim, resolve=True), "ctrl_sim_checkpoint_sha256": ctl_sha,
                   "simulator_sha256":sha(ROOT/"simulator.py"),"idm_sha256":sha(ROOT/"policies"/"idm_policy.py"),
                   "torch": str(torch.__version__), "cuda": torch.version.cuda})
    return env, planner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("smoke", "evaluation"))
    phase = p.parse_args().phase
    proto = load(HERE/"EXPERIMENT_PROTOCOL.json")
    if phase=="evaluation" and not load(HERE/"logs"/"smoke_gate.json")["passed"]:
        raise RuntimeError("Smoke gate failed")
    history = load(HERE/"logs"/"history_and_admission.json")
    records = load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    env, planner = setup()
    lookup = {v["scenario_id"]:v for v in history["scenes"]}
    pool = {(v["scenario_id"],v["seed"]):v for v in history["selected_pools"]}
    n=0
    for sid in proto[phase]:
        ordinal = lookup[sid]["ordinal"]
        geo, scene, lanes, frame, _ = map_input(records[ordinal])
        del scene
        for seed in proto["seeds"]:
            p = ARCHIVE/"candidate_cache"/sid/f"{seed}.json"
            archived_digest = pool[(sid,seed)]
            assert sha(p)==archived_digest["pool_sha256"]
            r = load(p)
            for k, case in enumerate(r["candidates"]):
                target = archived_digest["candidates"][k]["e1_target"]
                try:
                    with torch.no_grad():
                        result=run_one(env,planner,case,target,geo,lanes,frame,ordinal,sid,seed,k,proto,phase)
                except Exception as e:
                    if phase=="smoke":
                        save(HERE/"logs"/"smoke_gate.json",{"passed":False,"completed":n,"error":str(e)})
                    raise
                n+=1
                print(phase, n, ordinal, seed, k, result["steps"], round(result["wall_s"],2), flush=True)
    if phase=="smoke":
        save(HERE/"logs"/"smoke_gate.json",{"passed":n==96,"completed":n})


if __name__=="__main__":
    main()
