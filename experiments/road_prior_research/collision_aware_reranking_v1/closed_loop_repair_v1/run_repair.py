"""Integrate the existing ContinuousIDM and retain independent repaired traces."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "closed_loop_validation_v1"
ROOT = HERE.parents[3]
sys.path.insert(0, str(OLD))
import rollouts as baseline
from prepare import ACQUISITION, ARCHIVE, DT, STEPS, load, map_input, save, sha, snapshot_input
from map_adapter import wrapped
sys.path.insert(0, str(ROOT/"research_dynamic"/"crossing_followup"))
from run_continuous_ego import ContinuousIDM


def read_history():
    proto = load(OLD/"EXPERIMENT_PROTOCOL.json")
    audit = load(OLD/"logs"/"history_and_admission.json")
    files = [(p,load(p)) for p in sorted((OLD/"trajectories"/"smoke").glob("*.json"))]
    assert len(files)==33
    old_hashes=[]
    for path,row in files:
        recorded=path.with_suffix(".npz")
        assert sha(recorded)==row["trajectory_sha256"]
        old_hashes.append({"name":path.name,"json_sha256":sha(path),"trajectory_sha256":row["trajectory_sha256"]})
    successful = []
    roads={r["ordinal"]:r for r in audit["scenes"]}
    for path,r in files:
        if r["status"] == "completed":
            with np.load(path.with_suffix(".npz")) as trace:
                speed=float(np.linalg.norm(trace["states"][0,-1,2:4]))
            successful.append({**{k:r[k] for k in ("ordinal","scenario_id","candidate_id","seed")},
                               "old_initial_speed_mps":speed,"original_reference_lane":roads[r["ordinal"]]["reference_lane"]})
    b,c = max(((a,b) for a,b in combinations(successful,2) if a["ordinal"]!=b["ordinal"]),
              key=lambda p:abs(p[0]["old_initial_speed_mps"]-p[1]["old_initial_speed_mps"]))
    a=next({k:r[k] for k in ("ordinal","scenario_id","candidate_id","seed")}
           for _,r in files if r["status"]!="completed")
    return proto,audit,old_hashes,{"A":a,"B1":b,"B2":c,"C_repeat_A":a}


def key(sid, seed, candidate):
    return f"{sid}_{seed}_{candidate}"


def runtime():
    empty=HERE/"logs"/"empty_native_inputs"
    empty.mkdir(parents=True,exist_ok=True)
    cfg=baseline.reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={STEPS}",
                                   f"sim.dataset_path={empty.as_posix()}"])
    old=load(OLD/"logs"/"runtime.json")
    from omegaconf import OmegaConf
    sim=OmegaConf.to_container(cfg.sim,resolve=True)
    assert {k:v for k,v in sim.items() if k!="dataset_path"}=={k:v for k,v in old["sim"].items() if k!="dataset_path"}
    assert cfg.sim.dt==DT and sha(Path(cfg.sim.behaviour_model.model_path))==old["ctrl_sim_checkpoint_sha256"]
    assert sha(ROOT/"simulator.py")==old["simulator_sha256"] and sha(ROOT/"policies"/"idm_policy.py")==old["idm_sha256"]
    env=baseline.Simulator(cfg)
    planner=ContinuousIDM(cfg,env)
    provenance={"sim":sim,"torch":str(torch.__version__),"cuda":torch.version.cuda,
         "simulator_sha256":old["simulator_sha256"],"idm_sha256":old["idm_sha256"],
         "ctrl_sim_checkpoint_sha256":old["ctrl_sim_checkpoint_sha256"],
         "continuous_executor_sha256":sha(ROOT/"research_dynamic"/"crossing_followup"/"run_continuous_ego.py")}
    config_path=HERE/"logs"/"runtime.json"
    if config_path.exists():
        assert load(config_path)==provenance
    else:
        save(config_path,provenance)
    return env,planner


def execute(env, planner, row, pool, candidate_id, geo, lanes, frame, phase, label, proto):
    sid,seed=pool["scenario_id"],pool["seed"]
    stem=HERE/"trajectories"/phase/(label+"_"+key(sid,seed,candidate_id))
    path=ARCHIVE/"candidate_cache"/sid/f"{seed}.json"
    assert sha(path)==pool["pool_sha256"]
    candidate=load(path)["candidates"][candidate_id]
    target=pool["candidates"][candidate_id]["e1_target"]
    sim,coorderr,token_ids=snapshot_input(candidate,geo,frame)
    seed_states=sim["agents"][:,0].copy()
    stem.parent.mkdir(parents=True,exist_ok=True)
    if stem.with_suffix(".json").exists():
        return load(stem.with_suffix(".json"))
    env.load_initial_scene=lambda i:{**sim,"agents":sim["agents"].copy(),"agent_types":sim["agent_types"].copy()}
    states=[]; visible=[]; active=[]; actions=[]; rewards=[]; plans=[]; stepchecks=[]
    failure=None; observation_error=None; terminal={}; initial_errors=None
    start=time.monotonic()

    def record(previous=None):
        a=env.data_dict["agent"][-1]
        now=env.agent_active & ~env.left_scene
        shown=np.ones_like(now) if previous is None else (now|previous)
        states.append(np.vstack((a,env.ego_state)).copy())
        visible.append(np.r_[shown&(a[:,7]==1),True])
        active.append(np.r_[now&(a[:,7]==1),True])

    try:
        baseline.reproduce.setup_torch(baseline.stable_seed(sid,seed))
        torch.set_float32_matmul_precision("highest")
        obs=env.reset(0)
        planner.reset(obs.copy())
        record()
        a,b=states[0][-1],seed_states[-1]
        initial_errors={"position_m":float(np.linalg.norm(a[:2]-b[:2])),
                        "heading_rad":abs(wrapped(a[4]-b[4])),
                        "speed_mps":float(abs(np.linalg.norm(a[2:4])-np.linalg.norm(b[2:4]))),
                        "all_actor_state_bitwise_equal":bool(np.array_equal(states[0],seed_states)),
                        "archive_world_se2_error_m":coorderr}
        if not initial_errors["all_actor_state_bitwise_equal"]:
            raise ValueError("Reset state differs from archived candidate")
        for step in range(STEPS):
            rs=baseline.stable_seed(sid,seed,step,"closed-loop")
            np.random.seed(rs)
            torch.manual_seed(rs)
            before=env.ego_state.copy()
            if not np.array_equal(obs[-1,:len(before)],before) or obs[-1,-1]!=1:
                raise ValueError("Planner observation differs from native ego state")
            prev=env.agent_active & ~env.left_scene
            plan=planner.act(obs.copy())
            if not np.isfinite(plan).all():
                raise ValueError("Nonfinite continuous control")
            obs,done,terminal=env.step(plan)
            record(prev)
            actions.append(np.r_[env.data_dict["agent_next_action"],env.data_dict["ego_action"][-1].item()])
            rewards.append(np.asarray(env.data_dict["agent_next_rtg"]).copy())
            plans.append(plan.copy())
            after=states[-1][-1]
            speed0=float(np.linalg.norm(before[2:4]))
            speed1=float(np.linalg.norm(after[2:4]))
            integrated=before[:2]+(before[2:4]+after[2:4])*DT/2
            integration_error=float(np.max(np.abs(integrated-after[:2])))
            state_err=max(float(np.max(np.abs(after[:2]-plan[:2]))),abs(wrapped(after[4]-plan[2])),abs(speed1-plan[3]))
            check={"step":step+1,"displacement_m":float(np.linalg.norm(after[:2]-before[:2])),
                   "budget_m":max(speed0,speed1)*DT+proto["thresholds"]["teleport_slack_m"],
                   "speed_change_mps":speed1-speed0,"yaw_change_rad":wrapped(after[4]-before[4]),
                   "planner_simulator_max_abs_residual":state_err,"trapezoid_xy_max_error_m":integration_error}
            stepchecks.append(check)
            failure=baseline.kinematic_error(before,after,proto["thresholds"])
            if (not np.isfinite(states[-1][visible[-1]]).all() or state_err>1e-10 or integration_error>1e-10):
                failure={"kind":"state_or_integration_inconsistency",**check}
            if failure:
                failure["step"]=step+1
                break
            if done:
                break
        if not failure and not done:
            raise ValueError("No native termination")
    except Exception:
        failure={"kind":"exception","traceback":traceback.format_exc(),"step":len(actions)}
    metrics=None
    if failure is None and phase=="smoke":
        try:
            metrics=baseline.transition_metrics(np.asarray(states),np.asarray(visible),np.asarray(active),
                env.scenario_dict,seed_states,geo,lanes,frame,target,token_ids,proto)
        except Exception:
            observation_error=traceback.format_exc()
    with stem.with_suffix(".npz").open("xb") as file:
        np.savez_compressed(file, states=np.asarray(states),visible=np.asarray(visible),active=np.asarray(active),
                            action_tokens=np.asarray(actions),sampled_returns=np.asarray(rewards),ego_plans=np.asarray(plans),
                            decoder_token_ids=np.asarray(token_ids),dt_s=np.array(DT),world_origin=frame.center,world_angle=frame.angle)
    result={"status":"completed" if failure is None else "continuity_failed","label":label,"phase":phase,
            "ordinal":row["ordinal"],"scenario_id":sid,"seed":seed,"candidate_id":candidate_id,
            "target":target,"native_terminal":baseline.plain(terminal),"initial_errors":initial_errors,
            "first_step":stepchecks[0] if stepchecks else None,"all_step_checks":stepchecks,"failure":failure,
            "evaluation_error":observation_error,"steps":len(actions),"wall_s":time.monotonic()-start,
            "trajectory_sha256":sha(stem.with_suffix(".npz")),"trace_relative":str(stem.with_suffix(".npz").relative_to(HERE)).replace("\\","/"),
            "metrics":metrics}
    save(stem.with_suffix(".json"),result)
    if failure or observation_error:
        save(HERE/"failure_cases"/f"{label}_{key(sid,seed,candidate_id)}.json",result)
    return result


def repeat_test(a,c):
    with np.load(HERE/a["trace_relative"]) as one,np.load(HERE/c["trace_relative"]) as two:
        n=min(len(one["states"]),len(two["states"]),6)
        fields={k:bool(np.array_equal(one[k][:n-(0 if k in ("states","visible","active") else 1)],
                                     two[k][:n-(0 if k in ("states","visible","active") else 1)]))
                for k in ("states","ego_plans","action_tokens","sampled_returns","visible","active")}
        xy=float(np.max(np.abs(one["states"][:n,:,:2]-two["states"][:n,:,:2])))
        return {"initial_plus_frames":n,"all_fields_exact":n==6 and all(fields.values()),
                "first_frames_equal":fields,"xy_max_error_m":xy,
                "full_state_exact":bool(np.array_equal(one["states"],two["states"]))}


def main():
    proto,audit,old_hashes,reg=read_history()
    spec=HERE/"EXPERIMENT_PROTOCOL.json"
    if not spec.exists():
        save(spec,{"status":"frozen_before_rollouts","source_protocol_sha256":sha(OLD/"EXPERIMENT_PROTOCOL.json"),
             "old_runtime_sha256":sha(OLD/"logs"/"runtime.json"),"history_preserved":old_hashes,
             "configuration":"old native Simulator/VectorizedIDM/CtRL-Sim; existing ContinuousIDM on ego only",
             "last_dyn_gate":"no formal 576 in this task, regardless of gate",
             "regression":reg,"smoke_ids":proto["smoke"],"smoke_seed_list":proto["seeds"],"smoke_candidate_count":96,
             "dt_s":DT,"max_steps":STEPS,"thresholds":proto["thresholds"],
             "gate":"all initial/continuous state checks, exact first 5-step replay, E1 pool relevance assessed by clustered window support",
             "edge_scope":"visible same-map source boundary, NA on missing support"})
    records=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    row={x["scenario_id"]:x for x in audit["scenes"]}
    pool={(x["scenario_id"],x["seed"]):x for x in audit["selected_pools"]}
    env,planner=runtime()

    def run(r, phase, label):
        sid=r["scenario_id"]
        geo,_,lanes,frame,_=map_input(records[row[sid]["ordinal"]])
        with torch.no_grad():
            return execute(env,planner,row[sid],pool[sid,r["seed"]],r["candidate_id"],geo,lanes,frame,phase,label,proto)

    a=run(reg["A"],"regression","A")
    if a["status"]!="completed":
        save(HERE/"logs"/"regression.json",{"passed":False,"tests":[a],"reason":"former failing scene failed"})
        return
    rr=[a,run(reg["B1"],"regression","B1"),run(reg["B2"],"regression","B2"),run(reg["C_repeat_A"],"regression","C")]
    det=repeat_test(a,rr[-1])
    passed=all(x["status"]=="completed" for x in rr) and det["all_fields_exact"]
    save(HERE/"logs"/"regression.json",{"passed":passed,"tests":rr,"repeat":det})
    if not passed:
        return
    completed=[]
    for sid in proto["smoke"]:
        geo,_,lanes,frame,_=map_input(records[row[sid]["ordinal"]])
        for seed in proto["seeds"]:
            for cid in range(4):
                with torch.no_grad():
                    x=execute(env,planner,row[sid],pool[sid,seed],cid,geo,lanes,frame,"smoke","repair",proto)
                completed.append(x)
                print("SMOKE",len(completed),row[sid]["ordinal"],seed,cid,x["status"],x["steps"],round(x["wall_s"],2),flush=True)
    save(HERE/"logs"/"smoke_rollup.json",{"attempted":len(completed),"expected":96,
         "continuity_passed":sum(r["status"]=="completed" for r in completed),
         "evaluator_errors":sum(r["evaluation_error"] is not None for r in completed),
         "status_counts":dict(Counter(r["status"] for r in completed))})


if __name__=="__main__":
    main()
