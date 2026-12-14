"""Read-only posthoc decomposition of the already frozen kinematic guard."""
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_cohort import HERE, read, save

OUT=HERE/"experiment_results/controller_complementarity"
protocol=read(HERE/"EXPERIMENT_PROTOCOL.json")


def violations(states,mask,t):
    speed=np.linalg.norm(states[...,2:4],axis=-1)
    accel=np.linalg.norm(np.diff(states[...,2:4],axis=0),axis=-1)/.1
    yaw=np.abs(np.angle(np.exp(1j*np.diff(states[...,4],axis=0))))/.1
    jump=np.linalg.norm(np.diff(states[...,:2],axis=0),axis=-1)
    vis=mask[1:]&mask[:-1]
    return {"speed_limit":(speed[1:]>t["max_kinematic_speed_mps"])&mask[1:],
            "accel_limit":(accel>t["max_kinematic_accel_mps2"])&vis,
            "yaw_limit":(yaw>t["max_kinematic_yaw_rad_s"])&vis,
            "displacement_consistency":(jump>np.fmax(speed[:-1],speed[1:])*.1+t["teleport_slack_m"])&vis}


def main():
    details=[]
    totals=Counter()
    for path in sorted(OUT.glob("E[123]_*.json")):
        row=read(path)
        with np.load(OUT/row["trajectory"]) as a:
            states=a["states"]
            mask=a["observable_transition"]
            evidence=violations(states,mask,protocol["thresholds"])
        j=row["target_index"]
        bg=np.arange(states.shape[1])
        bg=bg[(bg!=j)&(bg!=len(bg)-1)]
        categories={}
        for k,v in evidence.items():
            roles={"ego":v[:,-1],"target":v[:,j],"other":v[:,bg]}
            for role,m in roles.items():
                if m.any():
                    totals[row["arm"],k,role]+=1
                    cells=np.nonzero(m)
                    categories[f"{k}/{role}"]={"count":int(m.sum()),"first_transition":int(cells[0][0])+1}
        details.append({"trial":path.stem,"terminal":row["terminal"],"violations":categories})
    save(HERE/"failure_cases/kinematic_guard_decomposition.json",{"analysis":"posthoc diagnostic, acceptance unchanged",
            "counts":[{"arm":a,"guard":b,"actor_role":c,"trials":n} for (a,b,c),n in sorted(totals.items())],
            "n_trials":len(details),"details":details})
    print(len(details),dict(totals),flush=True)

if __name__=="__main__":
    main()
