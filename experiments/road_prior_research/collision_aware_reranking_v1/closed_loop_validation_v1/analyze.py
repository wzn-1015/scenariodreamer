"""Summarize certified rollout records, keeping unobserved targets and blocked contrasts null."""

from collections import Counter
from pathlib import Path

import numpy as np

from prepare import HERE, NAMES, load, save


def average(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def distribution(records):
    return {key: {"count": len(rows), "mean": average(rows),
                  "median": float(np.median(rows)) if rows else None,
                  "p05_p95": np.quantile(rows,[.05,.95]).tolist() if rows else None}
            for key in ("speed","acceleration","jerk","yaw_rate","lateral_offset","centerline_distance","nearest_neighbor","vehicle_counts")
            for rows in [[x for m in records for x in m["dynamics"][key]]]}


def bootstrap(windows, spec):
    endpoints = ("valid_target","target_event","non_target_collision","any_dynamic_collision","road_off_edge",
                 "initial_validity","target_yield","road_violation_frame_rate")
    rng = np.random.default_rng(spec["seed"])
    result = {}
    for key in endpoints:
        family = {}
        for m in [k for k in NAMES if k!="M5"]:
            compare = []
            n = 0
            for source in windows:
                ds = [a["M5"][key]-a[m][key] for a in source if a["M5"][key] is not None and a[m][key] is not None]
                n += len(ds)
                if ds:
                    compare.append(float(np.mean(ds)))
            delta = np.asarray(compare)
            if not len(delta):
                family[m]={"n_windows":0,"n_paired_seeds":0,"difference":None,"ci95":None,"p":None,"holm_p":None}
                continue
            boot = delta[rng.integers(len(delta),size=(spec["window_bootstrap_n"],len(delta)))].mean(axis=1)
            signs = rng.choice([-1,1],size=(spec["window_bootstrap_n"],len(delta)))
            p = float(((np.abs((signs*delta).mean(1))>=abs(delta.mean())-1e-12).sum()+1)/(len(signs)+1))
            family[m]={"n_windows":len(delta),"n_paired_seeds":n,"difference":float(delta.mean()),
                       "median_paired_difference":float(np.median(delta)),"ci95":np.quantile(boot,[.025,.975]).tolist(),"p":p,"holm_p":None}
        active = sorted((m for m in family if family[m]["p"] is not None),key=lambda m:family[m]["p"])
        corrected = 0
        for i,m in enumerate(active):
            corrected = min(1.,max(corrected,(len(NAMES)-1-i)*family[m]["p"]))
            family[m]["holm_p"] = corrected
        result[key]=family
    return result


def analyze():
    config=load(HERE/"EXPERIMENT_PROTOCOL.json")
    admission=load(HERE/"logs"/"history_and_admission.json")
    gate=load(HERE/"logs"/"smoke_gate.json")
    smoke = [load(p) for p in sorted((HERE/"trajectories"/"smoke").glob("*.json"))]
    formal = [load(p) for p in sorted((HERE/"trajectories"/"evaluation").glob("*.json"))]
    metrics = [x["metrics"] for x in smoke if x["status"]=="completed"]
    audit = {"tuning_candidates_E1":sum(q["e1_assignments"] for q in admission["scenes"] if q["partition"]=="tuning"),
             "evaluation_candidates_E1":sum(q["e1_assignments"] for q in admission["scenes"] if q["partition"]=="development_evaluation"),
             "smoke_candidates_E1":sum(q["e1_assignments"] for q in admission["scenes"] if q["scenario_id"] in config["smoke"])}
    selections={}
    eval_pools = [a for a in admission["selected_pools"] if a["partition"]=="development_evaluation"]
    for m in NAMES:
        picks = [q["candidates"][q["methods"][m]["chosen_id"]] for q in eval_pools]
        selections[m]={"static_E1_eligible":sum(p["e1_target"] is not None for p in picks),
                       "static_initial_collision":sum(p["score"]["collision"] for p in picks),"n_selected":len(picks)}
    full = len(formal)==config["expected_evaluation_simulations"] and all(x["status"]=="completed" for x in formal)
    result={}
    windows=[]
    if full:
        by_raw={(r["scenario_id"],r["seed"],r["candidate_id"]):r for r in formal}
        selected={m:[] for m in NAMES}
        for sid in config["evaluation"]:
            win=[]
            for p in [p for p in eval_pools if p["scenario_id"]==sid]:
                branch={}
                for m in NAMES:
                    idx=p["methods"][m]["chosen_id"]
                    r=by_raw[sid,p["seed"],idx]
                    obs=r["metrics"]
                    selected[m].append(r)
                    branch[m]={k:None if obs[k] is None else int(obs[k]) for k in
                               ("valid_target","target_event","non_target_collision","any_dynamic_collision","road_off_edge")}
                    branch[m]["initial_validity"]=int(not obs["t0_initial_overlaps"])
                    branch[m]["target_yield"]=int(obs["valid_target"] is True)
                    support=obs["supported_outer_edge_vehicle_frames"]
                    branch[m]["road_violation_frame_rate"]=obs["outer_edge_crossing_vehicle_frames"]/support if support else None
                win.append(branch)
            windows.append(win)
        for m,runs in selected.items():
            mm=[r["metrics"] for r in runs]
            result[m]={"metrics":{k:average([r[k] for r in mm]) for k in ("valid_target","target_event",
                       "non_target_collision","any_dynamic_collision","road_off_edge","target_pet_s","kinematics_ok")},
                       "target_event_observed_count":sum(r["target_event"] is not None for r in mm),
                       "valid_target_observed_count":sum(r["valid_target"] is not None for r in mm),
                       "failure_scenarios":[[r["scenario_id"],r["seed"],r["candidate_id"]] for r in runs
                                            if r["metrics"]["any_dynamic_collision"] or r["metrics"]["road_off_edge"]
                                            or not r["metrics"]["kinematics_ok"]],
                       "distribution":distribution(mm)}
    decision = "HOLD"
    tag = "smoke_gate_failed" if not gate["passed"] else "evaluation_pending"
    if full:
        contrasts=bootstrap(windows,config["stats"])
        m2=contrasts["target_yield"]["M2"]
        safe=contrasts["any_dynamic_collision"]["M2"]
        if (m2["holm_p"] is not None and m2["holm_p"] < .05 and m2["difference"] > 0 and
                safe["difference"] is not None and safe["difference"] <= 0):
            tag="target_yield_improved_in_development_only"
        else:
            tag="no_supported_target_yield_improvement_vs_M2"
    else:
        contrasts = None
    save(HERE/"paired_bootstrap.json",{"status":"computed" if full else "not_estimable_no_completed_formal_cohort",
                                      "prespecified":config["stats"],"eval_window_count":48 if full else 0,
                                      "comparisons_M5_minus_other":contrasts})
    save(HERE/"summary.json",{"status":tag,"decision":decision,"development_pools":144,"historical_candidate_count":768,
                              "pool_replay_budget":{"smoke":96,"evaluation":576},"smoke_completed":len(metrics),
                              "smoke_failed":len(smoke)-len(metrics),"formal_completed":sum(r["status"]=="completed" for r in formal),
                              "smoke_gate":gate,"preflight_target_assignments":audit,"preflight_selections":selections,
                              "evaluation_results":result if full else None,
                              "smoke_outcomes_diagnostic_only":[{"scenario_id":r["scenario_id"],"candidate_id":r["candidate_id"],
                                     "seed":r["seed"],"steps":r["steps"],"status":r["status"],"failure":r["failure"],
                                     "metrics":{k:v for k,v in r["metrics"].items() if k!="dynamics"} if r["metrics"] else None}
                                     for r in smoke]})


if __name__=="__main__":
    analyze()
