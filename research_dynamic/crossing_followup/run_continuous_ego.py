"""Ablate only the execution of native IDM ego proposals."""
import hashlib
from pathlib import Path
import numpy as np

import run_background_repair as parent
from prepare_cohort import load_snapshot, read, save, sha

HERE=Path(__file__).resolve().parent
OUT=HERE/"continuous_rollouts"

class ContinuousIDM(parent.VectorizedIDM):
    def act(self, obs, is_planner=True):
        before = obs[-1].copy()
        proposal = super().act(obs, is_planner)
        current = before[2:4]
        yaw = before[4]
        angle = np.angle(np.exp(1j*(float(proposal[2])-yaw)))
        goal = yaw + np.clip(angle,-1.35*self.dt,1.35*self.dt)
        desired_velocity = max(0.,float(proposal[3])) * np.array([np.cos(goal),np.sin(goal)])
        delta = desired_velocity-current
        velocity = current + delta * min(1.,8.*self.dt/max(np.linalg.norm(delta),1e-9))
        speed = np.linalg.norm(velocity)
        next_yaw = float(np.arctan2(velocity[1],velocity[0])) if speed > 1e-8 else yaw
        assert abs(np.angle(np.exp(1j*(next_yaw-yaw)))) <= 1.5*self.dt+1e-7
        pos = before[:2] + (current+velocity)*self.dt/2
        return np.array([*pos,next_yaw,speed])

def run():
    spec=read(parent.PROTO)
    prereg=HERE/"executor_protocol.json"
    cfg=parent.reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={spec['pilot']['max_steps']}"])
    env=parent.Simulator(cfg)
    planner=ContinuousIDM(cfg,env)
    OUT.mkdir(exist_ok=True)
    inputs=(parent.PROTO,parent.LINEAGE,prereg,Path(__file__),HERE/"run_background_repair.py",HERE.parent/"run_dynamic.py",HERE.parent/"evaluate_event.py",parent.ROOT/"simulator.py")
    fingerprint={p.name:sha(p) for p in inputs}
    fp=OUT/"runtime.json"
    if fp.exists():
        assert read(fp)==fingerprint
    else:
        save(fp,fingerprint)
    for case in (c for c in read(parent.LINEAGE)["cases"] if c["event"]=="E3"):
        src=parent.ROOT/case["snapshot"]
        assert sha(src)==case["cached_snapshot_sha256"]
        env.test_files=[src.as_posix()]
        for seed in spec["pilot"]["seeds"]:
            for intervention,old,new in (("A","C","E"),("B","D","F")):
                prefix=f"E3_{Path(case['scene']).stem}_{seed}_"
                ref=read(HERE/"rollouts"/(prefix+old+".json"))
                reftrace=HERE/"rollouts"/ref["trajectory"]
                assert sha(reftrace)==ref["trajectory_sha256"]
                mp,trace = OUT/(prefix+new+".json"), OUT/(prefix+new+".npz")
                if mp.exists():
                    assert read(mp)["trajectory_sha256"]==sha(trace)
                    continue
                with parent.repair_background(env,case["target_index"],spec["thresholds"]) as counts:
                    meta,arrays=parent.run_trial(spec,env,planner,case,seed,intervention)
                with np.load(reftrace) as a:
                    assert np.array_equal(a["states"][0],arrays["states"][0])
                tmp=trace.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,**arrays)
                tmp.replace(trace)
                meta.update(arm=new,parent_trial=prefix+old,trajectory=trace.name,
                            trajectory_sha256=sha(trace),background_token_repair=counts)
                save(mp,meta)
                print(prefix+new,meta["metrics"]["failure_categories"],flush=True)

if __name__=="__main__":
    run()
