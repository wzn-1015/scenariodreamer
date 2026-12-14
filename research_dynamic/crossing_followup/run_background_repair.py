"""Exploratory closed-loop test on historical crossing fixtures only."""
from contextlib import contextmanager
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_dynamic import ROOT, LINEAGE, PROTO, OUT as ORIGINAL, Simulator, VectorizedIDM, run_trial, reproduce
from prepare_cohort import read, save, sha

OUT = HERE/"rollouts"

@contextmanager
def repair_background(env, target, thresholds):
    behavior = env.behaviour_model
    saved = behavior.predict
    vocab = env.ctrl_sim_dset.V
    dt = env.dt
    speed_ok = np.linalg.norm(vocab[:, :2], axis=-1)/dt <= thresholds["max_kinematic_speed_mps"]
    yaw_ok = np.abs(vocab[:, 2])/dt <= thresholds["max_kinematic_yaw_rad_s"]
    counts = dict(inspected=0, invalid=0, replaced=0, no_support=0)
    output = []
    hook = behavior.model.register_forward_hook(lambda _m,_a,result: output.append(result["action_preds"]))
    def wrapped(motion, data, correspondence):
        output.clear()
        result = saved(motion,data,correspondence)
        if len(output) != len(motion)*(2 if behavior.predict_rtgs else 1):
            raise ValueError("Unexpected model calls")
        states = data["agent"][-1]
        token_index = behavior.t if behavior.t < behavior.cfg_dataset.train_context_length else -1
        for i, packet in enumerate(motion):
            logits = output[(2*i+1 if behavior.predict_rtgs else i)][0,:,token_index].detach().cpu().numpy()
            for j, actor in enumerate(correspondence[packet]):
                if j == 0 or actor == target or not env.agent_active[actor] or env.left_scene[actor]:
                    continue
                counts["inspected"] += 1
                s = states[actor]
                c,d = np.cos(s[4]),np.sin(s[4])
                velocities = vocab[:, :2] @ np.array([[c,d],[-d,c]]) / dt
                mask = speed_ok & yaw_ok & (np.linalg.norm(velocities - s[2:4],axis=1)/dt <= thresholds["max_kinematic_accel_mps2"])
                chosen = int(result["agent_next_action"][actor])
                if mask[chosen]:
                    continue
                counts["invalid"] += 1
                if mask.any():
                    result["agent_next_action"][actor] = int(np.argmax(np.where(mask,logits[j],-np.inf)))
                    counts["replaced"] += 1
                else:
                    counts["no_support"] += 1
        return result
    behavior.predict = wrapped
    try:
        yield counts
    finally:
        behavior.predict = saved
        hook.remove()

def main():
    cfg = read(PROTO)
    prereg = HERE/"protocol.json"
    smoke_digest = sha(HERE/"audit_results.json")
    OUT.mkdir(exist_ok=True)
    reproducer = reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={cfg['pilot']['max_steps']}"])
    env = Simulator(reproducer)
    planner = VectorizedIDM(reproducer,env)
    manifest = {str(path.relative_to(ROOT)):sha(path) for path in (PROTO,LINEAGE,prereg,Path(__file__),HERE.parent/"run_dynamic.py",HERE.parent/"evaluate_event.py",ROOT/"simulator.py")}
    fingerprint = {"files":manifest,"audit_sha":smoke_digest}
    stamp = OUT/"runtime.json"
    if stamp.exists():
        assert read(stamp)==fingerprint
    else:
        save(stamp,fingerprint)
    for case in (c for c in read(LINEAGE)["cases"] if c["event"]=="E3"):
        path = ROOT/case["snapshot"]
        assert sha(path)==case["cached_snapshot_sha256"]
        env.test_files=[path.as_posix()]
        for seed in cfg["pilot"]["seeds"]:
            for parent, arm in (("A","C"),("B","D")):
                legacy = ORIGINAL/f"E3_{Path(case['scene']).stem}_{seed}_{parent}.json"
                ref = read(legacy)
                assert sha(ORIGINAL/ref["trajectory"]) == ref["trajectory_sha256"]
                tag=f"E3_{Path(case['scene']).stem}_{seed}_{arm}"
                meta_path, trace = OUT/(tag+".json"), OUT/(tag+".npz")
                if meta_path.exists():
                    assert read(meta_path)["trajectory_sha256"]==sha(trace)
                    continue
                with repair_background(env,case["target_index"],cfg["thresholds"]) as counts:
                    meta, arrays = run_trial(cfg,env,planner,case,seed,parent)
                with np.load(ORIGINAL/ref["trajectory"]) as base:
                    assert np.array_equal(arrays["states"][0],base["states"][0])
                tmp=trace.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,**arrays)
                tmp.replace(trace)
                meta.update(arm=arm,parent_trial=legacy.name,background_token_repair=counts,
                            trajectory=trace.name,trajectory_sha256=sha(trace))
                save(meta_path,meta)
                print(tag,counts,meta["metrics"]["failure_categories"],flush=True)
if __name__ == "__main__":
    main()
