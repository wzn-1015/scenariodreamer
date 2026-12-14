"""Compare nested pools and freeze the unique-candidate rollout schedule."""

from collections import defaultdict, Counter
from itertools import product
import numpy as np

from generate_k16 import HERE, load, save

EVENTS=("E1","E2","E3")
METHODS=tuple(f"M{i}" for i in range(6))


def mean(values):
    x=[v for v in values if v is not None]
    return float(np.mean(x)) if x else None


def gather(rows,k):
    sub=[r["sizes"][str(k)] for r in rows]
    out={"pools":len(rows),"windows":len({r["scenario_id"] for r in rows}),
         "any_eligible_candidates":sum(x["any_eligible"] for x in sub),
         "eligible_pools":sum(x["any_eligible"]>0 for x in sub),
         "eligible_windows":len({r["scenario_id"] for r,x in zip(rows,sub) if x["any_eligible"]}),
         "M2_M5_disagreements":sum(x["disagreement"] for x in sub),
         "M2_M5_selected_event_sets_differ":sum(x["selected_event_sets_differ"] for x in sub),
         "boundary_comparable":sum(x["boundary_comparable"] for x in sub),
         "M5_differs_from_collision_only_due_to_boundary":sum(x["boundary_comparable"] and x["indices"]["M5"] != x["indices"]["M3"] for x in sub),
         "static_danger_supported_pools":sum(x["danger_pool_support"] for x in sub),
         "candidate_diversity":mean([x["candidate_diversity"] for x in sub]),"events":{},"selected":{}}
    for e in EVENTS:
        z=[(r,x) for r,x in zip(rows,sub) if x["eligibility_by_event"][e]]
        out["events"][e]={"candidates":sum(x["eligibility_by_event"][e] for _,x in z),"pools":len(z),
                "windows":len({r["scenario_id"] for r,_ in z}),
                "M2_M5_both_eligible_distinct":sum(x["comparisons"][e]["both_distinct"] for x in sub),
                "M2_M5_same_role_distinct":sum(x["comparisons"][e]["roles_match"] for x in sub),
                "M2_M5_same_role_distinct_windows":len({r["scenario_id"] for r,x in zip(rows,sub) if x["comparisons"][e]["roles_match"]}),
                "statuses":dict(Counter(c[e]["status"] for r in rows for c in r["candidates"][:k]))}
    for m in METHODS:
        out["selected"][m]={key:mean([x["selected_metrics"][m][key] for x in sub]) for key in sub[0]["selected_metrics"][m]}
        out["selected"][m]["static_danger_retention"]=mean([x["danger_selected"][m] for x in sub])
        out["selected"][m]["event_eligible_pools"]={e:sum(r["candidates"][x["indices"][m]][e]["status"]=="eligible" for r,x in zip(rows,sub)) for e in EVENTS}
    return out


def contrast(group,seed):
    x=np.array([mean(v) for v in group.values() if any(x is not None for x in v)],dtype=float)
    if not len(x):
        return {"windows":0,"delta":None,"ci95":None,"p":None,"holm_p":None}
    rng=np.random.default_rng(seed)
    draws=x[rng.integers(len(x),size=(4000,len(x)))].mean(1)
    permutations=np.array(list(product((-1,1),repeat=len(x))))
    p=float(np.mean(np.abs((permutations*x).mean(axis=1))>=abs(x.mean())-1e-13))
    return {"windows":len(x),"delta":float(x.mean()),"ci95":np.quantile(draws,[.025,.975]).tolist(),"p":p,"holm_p":None}


def holm(family):
    existing=sorted((key for key,x in family.items() if x["p"] is not None),key=lambda k:family[k]["p"])
    value=0.
    for i,key in enumerate(existing):
        value=min(1.,max(value,(len(existing)-i)*family[key]["p"]))
        family[key]["holm_p"]=value
    return family


def differences(rows, pairs, seed=261223):
    families={}
    for key,(fun_a,fun_b) in pairs.items():
        group=defaultdict(list)
        for row in rows:
            a,b=fun_a(row),fun_b(row)
            group[row["scenario_id"]].append(a-b if a is not None and b is not None else None)
        families[key]=contrast(group,seed)
    return holm(families)


def main():
    historic=load(HERE/"event_eligibility.json")
    expanded=load(HERE/"logs"/"k16_eligibility.json")
    assert len(historic)==192 and len(expanded)==24 and all(len(r["candidates"])==16 for r in expanded)
    stats={"historical_all":gather(historic,4),
           "historical_tuning":gather([r for r in historic if r["partition"]=="tuning"],4),
           "historical_development":gather([r for r in historic if r["partition"]=="development_evaluation"],4),
           "pilot_K4":gather(expanded,4),"pilot_K16":gather(expanded,16)}
    four,sixteen=stats["pilot_K4"],stats["pilot_K16"]
    passed=sixteen["eligible_pools"]>four["eligible_pools"] and sixteen["M2_M5_disagreements"]>four["M2_M5_disagreements"]
    schedule=[]
    for r in expanded:
        chosen=r["sizes"]["16"]["indices"]
        for c in sorted(set(chosen.values())):
            schedule.append({"scenario_id":r["scenario_id"],"ordinal":r["ordinal"],"seed":r["seed"],"candidate_id":c,
                  "methods":[m for m in METHODS if chosen[m]==c],"frozen_targets":r["candidates"][c],
                  "old_repaired_trajectory_reuse":c<4})
    assert len(schedule)<=144
    stats["closed_loop_gate"]={"passed":passed,"scheduled_if_passed":len(schedule),"new_rollouts_if_passed":sum(not z["old_repaired_trajectory_reuse"] for z in schedule)}
    pairs={"pool_support":(lambda r:int(r["sizes"]["16"]["any_eligible"]>0),lambda r:int(r["sizes"]["4"]["any_eligible"]>0)),
           "choice_disagreement":(lambda r:int(r["sizes"]["16"]["disagreement"]),lambda r:int(r["sizes"]["4"]["disagreement"])),
           "candidate_diversity":(lambda r:r["sizes"]["16"]["candidate_diversity"],lambda r:r["sizes"]["4"]["candidate_diversity"])}
    for e in EVENTS:
        pairs[e+"_pool_support"]=(lambda r,e=e:int(r["sizes"]["16"]["eligibility_by_event"][e]>0),
                                   lambda r,e=e:int(r["sizes"]["4"]["eligibility_by_event"][e]>0))
        pairs[e+"_comparable_disagreement"]=(lambda r,e=e:int(r["sizes"]["16"]["comparisons"][e]["roles_match"]),
                                              lambda r,e=e:int(r["sizes"]["4"]["comparisons"][e]["roles_match"]))
    h1={k:(lambda r,k=k:r["sizes"]["16"]["selected_metrics"]["M5"][k],
                lambda r,k=k:r["sizes"]["16"]["selected_metrics"]["M2"][k])
        for k in ("collision","total_area","gap","crossing","boundary_support")}
    save(HERE/"logs"/"static_summary.json",stats)
    save(HERE/"logs"/"rollout_schedule.json",{"passed":passed,"trials":schedule})
    save(HERE/"logs"/"static_bootstrap.json",{"K16_minus_K4":differences(expanded,pairs),"M5_minus_M2_K16":differences(expanded,h1)})


if __name__=="__main__":
    main()
