"""Execute and resume paired historical-development rollouts using the native simulator."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np
import torch

from evaluate_event import evaluate
from prepare_cohort import HERE, ROOT, MERGE, HEADWAY, load_snapshot, read, save, sha
sys.path.insert(0,str(MERGE))
from rollout import VectorizedIDM, reproduce, stable_seed
from controller import steer
from run import intervention
from simulator import Simulator

LINEAGE = HERE/"audit/pilot_lineage_v2.json"
PROTO = HERE/"EXPERIMENT_PROTOCOL.json"
OUT = HERE/"experiment_results/controller_complementarity"


def serialize(data):
    if isinstance(data,dict):
        return {k:serialize(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)):
        return [serialize(v) for v in data]
    if isinstance(data,np.generic):
        return data.item()
    return data


def run_trial(config, env, planner, case, seed, arm):
    n = config["pilot"]["max_steps"]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    start, finish = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    reproduce.setup_torch(stable_seed(case["source_key"], seed))
    torch.set_float32_matmul_precision("highest")
    obs = env.reset(0)
    planner.reset(obs.copy())
    state,visible,active,tokens,returns = [],[],[],[],[]
    target=case["target_index"]

    def record(previous=None):
        actors=env.data_dict["agent"][-1]
        current=env.agent_active & ~env.left_scene
        mask=current if previous is None else current|previous
        state.append(np.vstack((actors,env.ego_state)).copy())
        visible.append(np.r_[mask & (actors[:,7]==1),True])
        active.append(np.r_[current & (actors[:,7]==1),True])

    record()
    if arm=="A":
        context = nullcontext({})
    elif case["event"]=="E1":
        context=intervention(env,target,"route_near",case["source_key"],seed)
    else:
        context=steer(env,case["case"],seed,config["arms"]["B"][case["event"]])
    with torch.no_grad(), context as guidance:
        for step in range(n):
            per_step=stable_seed(case["source_key"],seed,step,"closed-loop")
            np.random.seed(per_step)
            torch.manual_seed(per_step)
            previous=env.agent_active & ~env.left_scene
            action=planner.act(obs.copy())
            obs,done,info=env.step(action)
            record(previous)
            tokens.append(np.r_[env.data_dict["agent_next_action"],env.data_dict["ego_action"][-1].item()])
            returns.append(np.asarray(env.data_dict["agent_next_rtg"]).copy())
            if done:
                break
    finish.record()
    torch.cuda.synchronize()
    rollouts=np.asarray(state)
    vis=np.asarray(visible)
    expected=load_snapshot(ROOT/case["snapshot"])["agents"][:,0]
    if not np.array_equal(rollouts[0],expected):
        raise ValueError("Initial state differs from frozen cache")
    if not done or len(rollouts)<2 or not np.isfinite(rollouts[vis]).all():
        raise ValueError("Incomplete or nonfinite simulation states")
    results=evaluate(case,env.scenario_dict,rollouts,vis,info,config)
    meta={"scene":case["scene"],"source_key":case["source_key"],"event":case["event"],"seed":seed,
          "arm":arm,"target_index":target,"n_actors_including_ego":rollouts.shape[1],
          "terminal":serialize(info),"steps":len(tokens),"guidance":serialize(guidance),
          "matched_initial_exact":True,"timing_wall_s":time.perf_counter()-begin,
          "cuda_stream_elapsed_s":start.elapsed_time(finish)/1000,
          "peak_cuda_alloc_bytes":torch.cuda.max_memory_allocated(),
          "metrics":results,
          "changed_target_steps_inside_controller":int(guidance.get("changed_steps",guidance.get("changed",0)))}
    return meta, {"states":rollouts,"observable_transition":vis,"active":np.asarray(active),
                  "action_tokens":np.asarray(tokens),"sampled_returns":np.asarray(returns)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["smoke","pilot"])
    args=parser.parse_args()
    if args.phase=="pilot" and not read(OUT/"smoke_gate.json")["pass"]:
        raise RuntimeError("Smoke gate did not pass")
    config=read(PROTO)
    lineage=read(LINEAGE)
    cases=lineage["cases"]
    if args.phase=="smoke":
        cases=[next(c for c in cases if c["event"]==event) for event in ("E1","E2","E3")]
    seeds=[config["smoke"]["seed"]] if args.phase=="smoke" else config["pilot"]["seeds"]
    source_hashes={p:sha(ROOT/p) for p in ("simulator.py","models/ctrl_sim.py","policies/idm_policy.py",
           "experiments/route_headway_pilot/run.py","experiments/merge_event_control/controller.py",
           "experiments/merge_event_control/rollout.py","utils/k_disks_helpers.py",
           "metadata/k_disks_vocab_384_10Hz_seed42.pkl","checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt",
           "research_dynamic/evaluate_event.py","research_dynamic/run_dynamic.py")}
    assert source_hashes["checkpoints/ctrl_sim_waymo_1M_steps/last.ckpt"]=="8ed2d3a0546a06907f797224492c44b38013ae804af1de0fe9991814d12d0062"
    reproduce.setup_torch()
    cfg=reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={config['pilot']['max_steps']}"])
    environment=Simulator(cfg)
    planner=VectorizedIDM(cfg,environment)
    from omegaconf import OmegaConf
    fingerprint={"protocol_sha256":sha(PROTO),"cohort_sha256":sha(LINEAGE),
                 "file_sha256":source_hashes,"resolved_sim_cfg":OmegaConf.to_container(cfg.sim,resolve=True),
                 "torch":str(torch.__version__),"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0)}
    OUT.mkdir(parents=True,exist_ok=True)
    fingerprint_path=OUT/"runtime.json"
    if fingerprint_path.exists() and read(fingerprint_path)!=fingerprint:
        raise RuntimeError("Runtime provenance changed, use a new preregistered experiment")
    if not fingerprint_path.exists():
        save(fingerprint_path,fingerprint)
    carried=[]
    for case in cases:
        path=ROOT/case["snapshot"]
        assert sha(path)==case["cached_snapshot_sha256"]
        environment.test_files=[path.as_posix()]
        for seed in seeds:
            for arm in "AB":
                ident=f"{case['event']}_{Path(case['scene']).stem}_{seed}_{arm}"
                meta_path=OUT/(ident+".json")
                trace=OUT/(ident+".npz")
                if meta_path.exists():
                    meta=read(meta_path)
                    if sha(trace)!=meta["trajectory_sha256"] or meta["runtime_sha256"]!=sha(fingerprint_path):
                        raise RuntimeError("Cannot resume from mismatched artifacts")
                else:
                    meta,arrays=run_trial(config,environment,planner,case,seed,arm)
                    temp=trace.with_suffix(".tmp.npz")
                    np.savez_compressed(temp,**arrays)
                    temp.replace(trace)
                    meta.update(trajectory=trace.name,trajectory_sha256=sha(trace),runtime_sha256=sha(fingerprint_path))
                    save(meta_path,meta)
                carried.append(meta)
                print(ident,meta["steps"],round(meta["timing_wall_s"],3),meta["changed_target_steps_inside_controller"],
                      meta["metrics"]["target_event_success"],meta["metrics"]["joint_proxy_success"],
                      meta["metrics"]["failure_categories"],flush=True)
    if args.phase=="smoke":
        pairs=[]
        for left,right in zip(carried[::2],carried[1::2]):
            with np.load(OUT/left["trajectory"]) as a,np.load(OUT/right["trajectory"]) as b:
                same=bool(np.array_equal(a["states"][0],b["states"][0]))
                j=left["target_index"]
                common=min(len(a["action_tokens"]),len(b["action_tokens"]))
                different=bool((a["action_tokens"][:common,j]!=b["action_tokens"][:common,j]).any())
            pairs.append({"source":left["source_key"],"event":left["event"],"same_initial":same,
                          "steps":[left["steps"],right["steps"]],"target_tokens_differ":different,
                          "b_intervention_steps":right["changed_target_steps_inside_controller"]})
        ok=all(g["same_initial"] and g["target_tokens_differ"] and g["b_intervention_steps"]>0
               and min(g["steps"])>=2 for g in pairs)
        save(OUT/"smoke_gate.json",{"pass":ok,"scenes":len(pairs),"pairs":pairs})
        print("smoke gate",ok,flush=True)
        if not ok:
            raise SystemExit(2)


if __name__=="__main__":
    main()
