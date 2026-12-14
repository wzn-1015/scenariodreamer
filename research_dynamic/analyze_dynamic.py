"""Read completed paired data and compute source-grouped exploratory statistics."""
from collections import Counter

from html import escape

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from prepare_cohort import HERE, read, save, sha

OUT=HERE/"experiment_results/controller_complementarity"
EVENTS={"E1":"跟驰急刹","E2":"汇入式切入","E3":"交叉口冲突","ALL":"合计"}
SEEDS=read(HERE/"EXPERIMENT_PROTOCOL.json")["pilot"]["seeds"]


def code(a,b,key):
    return (int(a["metrics"][key]),int(b["metrics"][key]))


def sign_p(delta):
    # First convert to exact integer seed sums so ties are compared exactly.
    counts={0:1}
    for change in np.round(delta*len(SEEDS)).astype(int):
        updated=Counter()
        for k,n in counts.items():
            updated[k-change]+=n
            updated[k+change]+=n
        counts=updated
    observed=abs(round(np.sum(delta)*len(SEEDS)))
    return sum(n for k,n in counts.items() if abs(k)>=observed)/sum(counts.values())


def geometry(a,b):
    with np.load(OUT/a["trajectory"]) as x,np.load(OUT/b["trajectory"]) as y:
        if not np.array_equal(x["states"][0],y["states"][0]):
            raise ValueError("Pair starts from different initial states")
        n=min(len(x["states"]),len(y["states"]))
        left,right=x["states"][:n],y["states"][:n]
        active=x["active"][:n]&y["active"][:n]
        active[:,[a["target_index"],-1]]=False
        if not active[1:].any():
            return None
        active[0]=False
        errors=np.linalg.norm((left-right)[...,:2],axis=-1)
        final=np.max(np.where(active,np.arange(n)[:,None],-1),axis=0)
        tracked=np.flatnonzero(final>=0)
        metrics={"background_ade_m":float(errors[active].mean()),
                 "background_fde_m":float(errors[final[tracked],tracked].mean())}
        if active.any():
            metrics["speed_w1_mps"]=float(wasserstein_distance(
                np.linalg.norm(left[...,2:4],axis=2)[active],np.linalg.norm(right[...,2:4],axis=2)[active]))
        continuous=active[1:]&active[:-1]
        if continuous.any():
            def dynamics(states):
                accel=np.linalg.norm(np.diff(states[...,2:4],axis=0),axis=-1)/.1
                yaw=np.abs(np.angle(np.exp(1j*np.diff(states[...,4],axis=0))))/.1
                return accel[continuous],yaw[continuous]
            ax,wx=dynamics(left)
            ay,wy=dynamics(right)
            metrics["accel_w1_mps2"]=float(wasserstein_distance(ax,ay))
            metrics["yaw_w1_rad_s"]=float(wasserstein_distance(wx,wy))
        return metrics


def summarize(groups,key,rng,count):
    if not groups:
        return None
    cases=np.array([np.mean([[a,b,int(a==1 and b==0),int(a==0 and b==1),int(a|b),int(a and b),b-a]
                             for a,b in [code(x,y,key) for x,y in pair]],axis=0) for pair in groups])
    matrix=Counter(code(x,y,key) for group in groups for x,y in group)
    draws=rng.integers(0,len(cases),size=(count,len(cases)))
    means=cases[draws].mean(axis=1)
    labels=("A","B","A_only","B_only","union","intersection","B_minus_A")
    ci={label:np.percentile(means[:,i],[2.5,97.5]).tolist() for i,label in enumerate(labels)}
    return {"source_count":len(groups),"pair_count":sum(map(len,groups)),
            "counts":{"both":matrix[(1,1)],"A_only":matrix[(1,0)],"B_only":matrix[(0,1)],"neither":matrix[(0,0)]},
            "source_average":dict(zip(labels,cases.mean(axis=0).tolist())),"ci95":ci,
            "distinct_A_only_sources":int(np.count_nonzero(cases[:,2])), "distinct_B_only_sources":int(np.count_nonzero(cases[:,3])),
            "distinct_A_failure_sources":int(np.count_nonzero(cases[:,0]<1)), "distinct_B_failure_sources":int(np.count_nonzero(cases[:,1]<1)),
            "A_failure_pairs":matrix[(0,0)]+matrix[(0,1)],"B_failure_pairs":matrix[(0,0)]+matrix[(1,0)],
            "jaccard":matrix[(1,1)]/(matrix[(1,1)]+matrix[(1,0)]+matrix[(0,1)]) if matrix[(1,1)]+matrix[(1,0)]+matrix[(0,1)] else None,
            "paired_exact_sign_p":sign_p(cases[:,-1]) if all(len(g)==len(SEEDS) for g in groups) else None}


def mean(data,key):
    series=[item[key] for item in data if item.get(key) is not None]
    return float(np.mean(series)) if series else None


def main():
    protocol=read(HERE/"EXPERIMENT_PROTOCOL.json")
    rng=np.random.default_rng(protocol["stats"]["seed"])
    planned=read(HERE/"audit/pilot_lineage_v2.json")["cases"]
    gate=read(OUT/"smoke_gate.json") if (OUT/"smoke_gate.json").exists() else {"pass":False,"status":"unavailable"}
    completed,failures=[],[]
    paired,diags={},[]
    for case in planned:
        sources=[]
        for seed in SEEDS:
            ident=f"{case['event']}_{Path(case['scene']).stem}_{seed}"
            results=[]
            for arm in "AB":
                p=OUT/(ident+"_"+arm+".json")
                if p.exists():
                    row=read(p)
                    assert sha(OUT/row["trajectory"])==row["trajectory_sha256"]
                    completed.append(row)
                    results.append(row)
                    if not row["metrics"]["joint_proxy_success"]:
                        failures.append(row)
            if len(results)==2:
                a,b=results
                sources.append((a,b))
                diag=geometry(a,b)
                if diag:
                    diags.append({"event":case["event"],**diag})
        if sources:
            paired[case["source_key"]]=(case["event"],sources)
    full_groups={e:[v for k,v in paired.values() if (k==e or e=="ALL") and len(v)==len(SEEDS)] for e in EVENTS}
    analyzed={}
    for e in EVENTS:
        analyzed[e]={tag:summarize(full_groups[e],key,rng,protocol["stats"]["bootstrap_draws"])
                     for tag,key in (("joint","joint_proxy_success"),("event","target_event_success"))}
    family=sorted([(e,row["joint"]["paired_exact_sign_p"]) for e,row in analyzed.items() if row["joint"]],key=lambda r:r[1])
    mx=0.
    for idx,(event,p) in enumerate(family):
        mx=max(mx,min(1.,p*(len(family)-idx)))
        analyzed[event]["joint"]["p_adjusted_holm"]=mx
    rollups={}
    for arm in "AB":
        src=[r for r in completed if r["arm"]==arm and r["source_key"] in
             {g[0][0]["source_key"] for g in full_groups["ALL"]}]
        rollups[arm]={"n":len(src),"wall_s":mean(src,"timing_wall_s"),"cuda_stream_elapsed_s":mean(src,"cuda_stream_elapsed_s"),
                      "joint_success_first_attempt_time_s_conditional":mean(
                          [row for row in src if row["metrics"]["joint_proxy_success"]],"timing_wall_s"),
                      "target_collisions":sum(r["metrics"]["target_collision"] for r in src),
                      "n_non_target_collision_runs":sum(bool(r["metrics"]["non_target_collisions"]) for r in src),
                      "n_road_proxy_failures":sum(r["metrics"]["road_valid_proxy"] is False for r in src),
                      "n_kinematic_proxy_failures":sum(not r["metrics"]["background_kinematic_valid"] for r in src),
                      "failure_categories":dict(Counter(f for r in src for f in r["metrics"]["failure_categories"])),
                      "ttc_observations":sum(r["metrics"]["ttc_s"] is not None for r in src),
                      "pet_observations":sum(r["metrics"]["pet_s"] is not None for r in src),
                      "n_early_terminations":sum(r["steps"]<protocol["pilot"]["max_steps"] for r in src),
                      "terminal_causes":dict(Counter(c for r in src for c in ("collision","off_route","completed")
                                                  if r["terminal"].get(c)))}
    overall=analyzed["ALL"]["joint"]
    all_completed=bool(overall and overall["source_count"]==len(planned))
    no_go=bool(all_completed and overall["source_count"]>=12 and (
        overall["counts"]["B_only"]==0 and overall["distinct_A_failure_sources"]>=10 or
        overall["counts"]["A_only"]==0 and overall["distinct_B_failure_sources"]>=10))
    decision="NO-GO" if no_go else "HOLD"
    out={"decision":decision,"scope":"historical development pilot; proxy-only joint endpoint","smoke":gate,
         "expected_trial_count":len(planned)*len(SEEDS)*2,"completed_trial_count":len(completed),
         "all_pairs_completed":all_completed,"event_results":analyzed,"rollup":rollups,
         "background_paired_motion":{k:mean(diags,k) for k in ("background_ade_m","background_fde_m",
             "speed_w1_mps","accel_w1_mps2","yaw_w1_rad_s")},
         "n_background_motion_pairs":len(diags),"attempt_budget_curve":"not_run",
         "prediction_and_routing":"not_run","confirm_source_reads":0,"protocol_sha256":sha(HERE/"EXPERIMENT_PROTOCOL.json")}
    save(HERE/"summary.json",out)
    save(HERE/"paired_bootstrap.json",{"draws":protocol["stats"]["bootstrap_draws"],"sample_unit":"historical source, seed average",
         "intervals":analyzed,"holm_comparisons":family})
    save(HERE/"failure_cases/failed_trials.json",failures)
    (HERE/"figures").mkdir(exist_ok=True)
    if overall:
        x=np.arange(3)
        fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),layout="constrained",sharey=True)
        for ax,key,title in zip(axes,("event","joint"),("Target event only","Joint proxy acceptance")):
            for i,(val,color) in enumerate((("A_only","#38617B"),("B_only","#9D6540"),("both","#6D927F"))):
                items=[analyzed[e][key]["counts"][val] if analyzed[e][key] else 0 for e in ("E1","E2","E3")]
                bars=ax.bar(x+(i-1)*.23,items,width=.22,label=val.replace("_"," "),color=color)
                ax.bar_label(bars,padding=2,fontsize=8)
            ax.set(xticks=x,xticklabels=["E1 Brake","E2 Cut-in","E3 Crossing"],title=title)
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set_ylabel("Paired rollout count")
        axes[0].legend(frameon=False,loc="upper left")
        axes[0].set_ylim(0,max(1,axes[0].get_ylim()[1]*1.3))
        fig.savefig(HERE/"figures/controller_joint_counts.png",dpi=170)
    lines=[]
    for event,row in analyzed.items():
        r=row["joint"]
        if r:
            c=r["counts"]
            lines.append((EVENTS[event],r["source_count"],r["pair_count"],c["both"],c["A_only"],c["B_only"],c["neither"],
                          f'{100*r["source_average"]["B_minus_A"]:+.2f} pp'))
    hdr=("事件","场景","配对","都成功","仅 A","仅 B","均失败","B−A")
    body="<table><thead><tr>"+"".join(f"<th>{escape(str(v))}</th>" for v in hdr)+"</tr></thead><tbody>"
    for row in lines:
        body+="<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>"
    body+="</tbody></table>"
    css="body{font:16px/1.6 'Microsoft YaHei',sans-serif;max-width:920px;margin:35px auto;padding:0 22px;color:#203b51}table{border-collapse:collapse;width:100%;border-top:2px solid;border-bottom:2px solid}thead{border-bottom:1px solid}td,th{padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}"
    (HERE/"three_line_table.html").write_text('<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><style>'+css+
        '</style><h1>动态控制策略配对</h1><p>历史开发探索。联合成功采用道路和背景代理。</p>'+body+
        f'<p>阶段决策 {out["decision"]}。完成回放 {len(completed)} / {out["expected_trial_count"]}。路由阶段未运行。</p></html>',encoding="utf8")
    print(decision,len(completed),{k:v["joint"]["counts"] if v["joint"] else None for k,v in analyzed.items()},flush=True)


if __name__=="__main__":
    (HERE/"failure_cases").mkdir(exist_ok=True)
    main()
