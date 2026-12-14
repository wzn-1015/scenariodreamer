"""Native target feasibility only. Preserve the original target event and score."""
from pathlib import Path

import numpy as np
import run_background_repair as p
from run_continuous_ego import ContinuousIDM
from prepare_cohort import read, save, sha

HERE=Path(__file__).resolve().parent
OUT=HERE/"target_feasible_rollouts"

def main():
    spec=read(p.PROTO)
    cfg=p.reproduce.config(["sim.policy=idm","sim.verbose=False",f"sim.steps={spec['pilot']['max_steps']}"])
    env=p.Simulator(cfg)
    ego=ContinuousIDM(cfg,env)
    OUT.mkdir(exist_ok=True)
    files=(p.PROTO,p.LINEAGE,HERE/"target_feasible_protocol.json",Path(__file__),
           HERE/"run_background_repair.py",HERE/"run_continuous_ego.py",HERE.parent/"run_dynamic.py",HERE.parent/"evaluate_event.py")
    fingerprint={f.name:sha(f) for f in files}
    mark=OUT/"runtime.json"
    if mark.exists():
        assert read(mark)==fingerprint
    else:
        save(mark,fingerprint)
    for case in (x for x in read(p.LINEAGE)["cases"] if x["event"]=="E3"):
        src=p.ROOT/case["snapshot"]
        assert sha(src)==case["cached_snapshot_sha256"]
        env.test_files=[src.as_posix()]
        for seed in spec["pilot"]["seeds"]:
            name=f"E3_{Path(case['scene']).stem}_{seed}_"
            prior=HERE/"continuous_rollouts"
            parent=read(prior/(name+"E.json"))
            assert sha(prior/parent["trajectory"])==parent["trajectory_sha256"]
            meta,trace=OUT/(name+"G.json"),OUT/(name+"G.npz")
            if meta.exists():
                assert read(meta)["trajectory_sha256"]==sha(trace)
                continue
            with p.repair_background(env,-1,spec["thresholds"]) as diag:
                row,arrays=p.run_trial(spec,env,ego,case,seed,"A")
            with np.load(prior/parent["trajectory"]) as x:
                assert np.array_equal(x["states"][0],arrays["states"][0])
            tmp=trace.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**arrays)
            tmp.replace(trace)
            row.update(arm="G",parent_trial=name+"E",background_token_repair=diag,trajectory=trace.name,trajectory_sha256=sha(trace))
            save(meta,row)
            print(name+"G",row["metrics"]["failure_categories"],flush=True)
if __name__=="__main__":
    main()
