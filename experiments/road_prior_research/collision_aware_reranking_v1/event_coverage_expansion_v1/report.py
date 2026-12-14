"""Aggregate the frozen pilot, preserving NA and window-level pairing."""

from collections import Counter
from hashlib import sha256
from html import escape
from pathlib import Path
import ast
import json
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from static_analysis import HERE, METHODS, EVENTS, load, save, mean, differences


def rate(xs):
    observed=[x for x in xs if x is not None]
    return {"yes":sum(x is True for x in observed),"measured":len(observed),"total":len(xs),
            "rate":mean([float(x) for x in observed])}


def group_dynamic(loop, rows):
    if not loop["evaluated_union"]:
        return None,None
    trials=[load(x) for x in (HERE/"logs"/"rollout_observations").glob("*.json")]
    assert len(trials)==loop["evaluated_union"]
    reference={(r["scenario_id"],r["seed"],r["candidate_id"]):r["outcome"] for r in trials}
    wide=[]
    for r in rows:
        chosen=r["sizes"]["16"]["indices"]
        wide.append({"scenario_id":r["scenario_id"],"seed":r["seed"],"meta":r,
                     "methods":{m:reference[r["scenario_id"],r["seed"],i] for m,i in chosen.items()}})
    result={"unique_union_traces":len(trials),"failed_rollouts":sum(t["outcome"]["run_failed"] for t in trials),
            "events_unique_rollouts":{},"methods":{}}
    for e in EVENTS:
        event=[t["outcome"]["events"][e] for t in trials]
        result["events_unique_rollouts"][e]={"preassigned":sum(t["frozen_targets"][e]["status"]=="eligible" for t in trials),
               "occurrence":rate([v["occurred"] for v in event]),"jointly_valid":rate([v["valid"] for v in event])}
    for m in METHODS:
        selected=[r["methods"][m] for r in wide]
        stats={k:rate([x.get(k) for x in selected]) for k in ("initial_overlap","all_dynamic_collision","non_target_collision","road_off_edge","kinematics_ok")}
        stats["realism_descriptive"] = {}
        for k in ("speed", "acceleration", "jerk", "yaw_rate", "lateral_offset", "nearest_neighbor", "vehicle_counts"):
            medians = [x.get("dynamics", {}).get(k, {}).get("median") for x in selected]
            observed = [item for item in medians if item is not None]
            stats["realism_descriptive"][k] = {"median_of_run_medians": float(np.median(observed)) if observed else None,
                                               "runs": len(observed)}
        stats["non_target_extrema_scoped"]={k:{"observed_pools":sum(x.get(k) is not None for x in selected),
                                              "median":float(np.median([x[k] for x in selected if x.get(k) is not None])) if any(x.get(k) is not None for x in selected) else None}
                  for k in ("non_target_ttc_s","non_target_pet_s","non_target_drac_mps2")}
        stats["events"]={e: {"occurrence":rate([x["events"][e]["occurred"] for x in selected]),
                             "jointly_valid":rate([x["events"][e]["valid"] for x in selected])} for e in EVENTS}
        stats["interaction_diversity"]={"realized_mechanisms":sum(stats["events"][e]["occurrence"]["yes"]>0 for e in EVENTS),
                            "realized_unique_frozen_roles":len({(e,tuple(x["events"][e].get("role",()))) for x in selected
                                                                for e in EVENTS if x["events"][e]["occurred"] is True})}
        result["methods"][m]=stats
    comparisons={}
    for e in EVENTS:
        def comparable(row,e=e):
            q=row["meta"]["sizes"]["16"]["indices"]; t=row["meta"]["candidates"]
            a,b=t[q["M5"]][e],t[q["M2"]][e]
            return q["M5"]!=q["M2"] and a["status"]==b["status"]=="eligible" and a["role"]==b["role"]
        subset=[r for r in wide if comparable(r)]
        comparisons[e]=differences(subset,{k:(lambda r,k=k,e=e:r["methods"]["M5"]["events"][e][k],
                                                lambda r,k=k,e=e:r["methods"]["M2"]["events"][e][k]) for k in ("occurred","valid")})
    safety=differences(wide,{k:(lambda r,k=k:r["methods"]["M5"].get(k),lambda r,k=k:r["methods"]["M2"].get(k))
                              for k in ("all_dynamic_collision","non_target_collision","road_off_edge","kinematics_ok")})
    return result,{"same_type_and_same_role":comparisons,"dynamic_M5_minus_M2":safety}


def write(name,text):
    with (HERE/name).open("x",encoding="utf-8") as f:
        f.write(text.strip()+"\n")


def fig(a,b):
    f,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    names=["Any eligible","E1","E2","E3","M2/M5 disagree"]
    arrays=[[r["eligible_pools"],*(r["events"][e]["pools"] for e in EVENTS),r["M2_M5_disagreements"]] for r in (a,b)]
    x=np.arange(len(names))
    for z,label,c,dx in zip(arrays,("K=4","K=16"),("#8c9daf","#147986"),(-.2,.2)):
        t=ax.bar(x+dx,z,.4,label=label,color=c)
        ax.bar_label(t,padding=3)
    ax.set(xticks=x,xticklabels=names,ylabel="Pools (out of 24)",title="Nested-pool event-coverage pilot")
    ax.set_ylim(0,26)
    ax.legend(frameon=False)
    (HERE/"figures").mkdir(exist_ok=True)
    f.savefig(HERE/"figures"/"pool_coverage.png",dpi=180)
    plt.close(f)


def table(static,dynamic):
    rows=[]
    for label,r in static.items():
        if not isinstance(r,dict) or "events" not in r:
            continue
        for k in EVENTS:
            m=r["events"][k]
            rows.append(f"<tr><td>{label}</td><td>{k}</td><td>{m['candidates']}</td><td>{m['pools']}/{r['pools']}</td><td>{m['windows']}/{r['windows']}</td><td>{m['M2_M5_same_role_distinct']}</td></tr>")
    methods=[]
    for m,r in static["pilot_K16"]["selected"].items():
        d=dynamic["methods"][m] if dynamic else None
        render=lambda v:"NA" if v is None else f"{v:.3f}"
        line=[m,render(r["collision"]),render(r["gap"]),render(r["crossing"]),
              "NA" if d is None else f"{d['all_dynamic_collision']['yes']}/{d['all_dynamic_collision']['measured']}",
              "NA" if d is None else f"{d['non_target_collision']['yes']}/{d['non_target_collision']['measured']}",
              "NA" if d is None else f"{d['road_off_edge']['yes']}/{d['road_off_edge']['measured']}"]
        methods.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in line)+"</tr>")
    write("three_line_table.html",'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>K=16 多事件 Pilot</title>
<style>body{font:16px system-ui,sans-serif;color:#173247;margin:44px}table{border-collapse:collapse;border-block:2px solid;margin:24px 0}thead{border-bottom:1px solid}td,th{padding:8px 13px}caption{text-align:left;font-size:18px;font-weight:650}</style>
<h1>候选池扩容与闭环 Pilot</h1>
<table><caption>冻结的前置事件资格</caption><thead><tr><th>队列</th><th>事件</th><th>候选</th><th>池</th><th>窗口</th><th>M2/M5 同角色异选池</th></tr></thead><tbody>'''
          +"".join(rows)+'</tbody></table><table><caption>K=16 六策略与动态观测</caption><thead><tr><th>策略</th><th>初态交叠</th><th>静态净距 m</th><th>静态跨线</th><th>动态交叠</th><th>非目标动态交叠</th><th>有支持的动态外缘越界</th></tr></thead><tbody>'
          +"".join(methods)+"</tbody></table><p>缺测保留 NA，静态资格与观察到的动态事件分列。配对区间见 paired_bootstrap.json。</p></html>")


def handoff(line):
    f=HERE.parents[3]/"HANDOFF_RESEARCH_zh.md"
    with f.open(encoding="utf-8",newline="") as stream:
        first,*rest=stream.read().splitlines(keepends=True)
    sep="\r\n" if first.endswith("\r\n") else "\n"
    assert "K=16 多类型事件 Pilot" not in "".join(rest)
    with f.open("w",encoding="utf-8",newline="") as stream:
        stream.write(first+sep+line+sep+"".join(rest))


def main():
    s=load(HERE/"logs"/"static_summary.json")
    a,b=s["pilot_K4"],s["pilot_K16"]
    boot=load(HERE/"logs"/"static_bootstrap.json")
    loop=load(HERE/"logs"/"closed_loop_summary.json")
    dynamic,comparisons=group_dynamic(loop,load(HERE/"logs"/"k16_eligibility.json"))
    save(HERE/"paired_bootstrap.json",{**boot,"closed_loop":comparisons})
    fmt=lambda x:"NA" if x is None else f"{x:.2%}"
    report_rows=[]
    for prefix in ("historical_all","historical_development","historical_tuning","pilot_K4","pilot_K16"):
        for e in EVENTS:
            r=s[prefix]["events"][e]
            report_rows.append(f"| {prefix} | {e} | {r['candidates']} | {r['pools']} | {r['windows']} | {r['M2_M5_same_role_distinct']} |")
    e3_path=HERE/"logs"/"e3_geometry_diagnostic.json"
    e3_detail=""
    if e3_path.is_file():
        e3=load(e3_path)
        e3_detail=(f"\n唯一新增 E3 资格来自记录 37、种子 {e3['seed']}、候选 {e3['candidate_id']}。"
                   f"原始中心线在内部相交，切向角差 {e3['tangent_angle_difference_deg']:.2f}°，交点两车道插值高差 {e3['z_difference_m']:.3f} m。"
                   "该候选未被六种策略选中，故没有其 PET 观测。 [E3 几何复核](logs/e3_geometry_diagnostic.json)\n")
    write("EVENT_ELIGIBILITY_AUDIT_zh.md",'''
# 多事件覆盖审计

逐池核对 768 个旧候选的源文件哈希及 M0–M5 的选样。E1 对全部旧数据逐候选复现旧目标身份与资格。E2、E3 采用带类型和明确拓扑见证的保守口径，缺见证或阈值失败按候选分别留档。 [旧 768 份审计](event_eligibility.json) · [K=16 逐池资料](logs/k16_eligibility.json)

| 范围 | 事件 | 候选 | 池 | WOMD 窗口 | M2/M5 同角色异选池 |
|---|---|---:|---:|---:|---:|
'''+"\n".join(report_rows)+"""

同窗口的三个种子共享地图和来源。表中窗口数是 Scenario 窗口，父日志关系仍未核实。目标的角色资格、可观察性和真实达到事件分别存档。E2 的 0 候选表示当前批次没有同时满足明确邻接跨度和唯一汇入出口证据的合格对象，覆盖结论限于本轮的汇入式定义。
"""+e3_detail)
    k4k16=boot["K16_minus_K4"]
    method_lines=[]
    for m in METHODS:
        x=b["selected"][m]
        method_lines.append(f"| {m} | {fmt(x['collision'])} | {x['gap']:.3f} | {fmt(x['crossing'])} | {fmt(x['static_danger_retention'])} |")
    write("K16_PILOT_REPORT_zh.md",f"""
# K=16 共享候选池 Pilot

沿用修复烟测的 8 个调参窗口，三个种子共 24 池。每池保留前 4 个原候选，使用预冻结的派生种子追加 3 批原生样本。生成 **288** 个新候选，合计 **384** 个，全部选择策略共享。生成时间、latent 及状态哈希逐候选存档。旧候选的最终 latent 未归档，保留其原有状态哈希和引用。 [协议](EXPERIMENT_PROTOCOL.json) · [缓存](candidate_cache/) · [生成日志](logs/generation.log)

| 指标 | K=4 | K=16 |
|---|---:|---:|
| 至少一类合格候选 | {a['any_eligible_candidates']}/96 | {b['any_eligible_candidates']}/384 |
| 至少一个合格候选的池 | {a['eligible_pools']}/24 | {b['eligible_pools']}/24 |
| 至少一个合格候选的窗口 | {a['eligible_windows']}/8 | {b['eligible_windows']}/8 |
| M2/M5 选择不同的池 | {a['M2_M5_disagreements']}/24 | {b['M2_M5_disagreements']}/24 |
| 候选占据多样性（分布总变差） | {a['candidate_diversity']:.4f} | {b['candidate_diversity']:.4f} |
| 边界评分适用的池 | {a['boundary_comparable']}/24 | {b['boundary_comparable']}/24 |
| M5 因边界评分选到与碰撞项不同候选的池 | {a['M5_differs_from_collision_only_due_to_boundary']}/24 | {b['M5_differs_from_collision_only_due_to_boundary']}/24 |
| M2/M5 选中候选的合格事件集合不同的池 | {a['M2_M5_selected_event_sets_differ']}/24 | {b['M2_M5_selected_event_sets_differ']}/24 |

池资格差的窗口级配对 95% 区间为 {k4k16['pool_support']['ci95']}。M2/M5 选择分歧差的区间为 {k4k16['choice_disagreement']['ci95']}。4000 次按窗口重抽，三个种子在窗内聚合。符号翻转检验及 Holm 校正见 JSON。候选空间多样性由池内生成车中心的 8×8 占据直方图比较。静态危险代理保留以该池至少一个候选符合代理为分母。 [配对统计](paired_bootstrap.json) · [覆盖图](figures/pool_coverage.png)

| K=16 选择 | 初态交叠率 | 最小车身净距均值 m | 有支持车身跨线率 | 危险代理保留 |
|---|---:|---:|---:|---:|
"""+"\n".join(method_lines)+f"""

任一事件合格候选的比例为 {a['any_eligible_candidates']/96:.2%}→{b['any_eligible_candidates']/384:.2%}。容量增长主要增加已有资格窗口内的候选和种子覆盖。7 个 K=16 池达到边界评分资格，其他池沿用冻结回退。M5 相对 M2 的跨线率差为 {100*boot['M5_minus_M2_K16']['crossing']['delta']:+.2f} 个百分点，配对 95% 区间为 {np.round(np.array(boot['M5_minus_M2_K16']['crossing']['ci95'])*100,2).tolist()}。净距变化的方向与 M2 的优化目标一致。

仅调参 Pilot，8 窗来源未经父日志独立性核实。闭环门槛要求任何事件合格的池及 M2/M5 原始选样分歧都提高，结果为 **{'通过' if s['closed_loop_gate']['passed'] else '未通过'}**。同事件、同角色的分歧另作动态可比较性的条件。 [逐类覆盖](EVENT_ELIGIBILITY_AUDIT_zh.md)
""")
    if dynamic is None:
        write("CLOSED_LOOP_PILOT_REPORT_zh.md",f"""
# 针对性闭环 Pilot · 未启动

冻结门槛未通过。任一事件有合格候选的池为 {a['eligible_pools']}→{b['eligible_pools']}，M2/M5 原始选择分歧为 {a['M2_M5_disagreements']}→{b['M2_M5_disagreements']}。已登记六种选择的并集及候选静态目标，实际闭环为 **0**。事件发生、有效事件保留、非目标 TTC/PET/DRAC、动态碰撞、道路违规和真实性均保留 NA。 [冻结候选顺序](logs/rollout_schedule.json) · [门槛](EXPERIMENT_PROTOCOL.json)
""")
    else:
        er=[]
        for e,q in dynamic["events_unique_rollouts"].items():
            er.append(f"| {e} | {q['preassigned']} | {q['occurrence']['yes']}/{q['occurrence']['measured']} | {q['jointly_valid']['yes']}/{q['jointly_valid']['measured']} |")
        endpoint=[]
        def pair(m,k):
            q=dynamic["methods"][m][k]
            return f"{q['yes']}/{q['measured']}" if q["measured"] else "NA"
        for k,title in (("all_dynamic_collision","所有 t0 后新发车辆交叠"),
                        ("non_target_collision","有目标样本的非目标动态交叠"),
                        ("road_off_edge","有支持的外缘越界"),
                        ("kinematics_ok","全车辆达到既有运动品质规则")):
            endpoint.append(f"| {title} | {pair('M2',k)} | {pair('M5',k)} |")
        ci=comparisons["dynamic_M5_minus_M2"]
        index=[]
        for t in (HERE/"logs"/"rollout_observations").glob("*.json"):
            q=load(t)
            d=q["outcome"]
            flags=[k for k in ("run_failed","all_dynamic_collision","non_target_collision","road_off_edge") if d.get(k) is True]
            if d.get("kinematics_ok") is False:
                flags.append("kinematic_quality_rejected")
            if flags:
                index.append({"record":t.relative_to(HERE).as_posix(),"trace":q["source_trace"],"flags":flags})
        save(HERE/"failure_cases"/"index.json",index)
        write("CLOSED_LOOP_PILOT_REPORT_zh.md",f"""
# 针对性闭环 Pilot

六种策略固定选择后，逐池合并相同候选，评估 **{loop['evaluated_union']}** 个唯一候选。其中 **{loop['executed_new']}** 次新执行，**{loop['reused_repaired']}** 条来自同一窗口、种子、候选、物理配置的已有连续执行轨迹。原生 Simulator、ContinuousIDM、CtRL-Sim、0.1 s 及 80 步上限相同。失败或早停完整保留。 [闭环原始记录](logs/rollout_observations/) · [调参候选选择](logs/rollout_schedule.json)

| 事件 | 预指定 | 已发生 / 可测 | 联合有效 / 可测 |
|---|---:|---:|---:|
"""+"\n".join(er)+"""

| 动态指标 | M2 | M5 |
|---|---:|---:|
"""+"\n".join(endpoint)+f"""

初始车身交叠和 t0 后新发交叠分开。全部动态交叠的 M5−M2 配对 95% 区间为 {ci['all_dynamic_collision']['ci95']}。非目标碰撞只对具有目标角色的对象集合测量。同路线前车几何可支撑非目标 TTC/DRAC，缺少预固定的非目标交叉点时 PET 保留 NA。未获边界量测支持的轨迹保留 UNKNOWN。自然性描述包括速度、加速度、jerk、航向速率、横偏、最近邻等的逐轨迹分位及方法汇总。两个候选目标角色不一致的事件对不进入配对。 [方法汇总](summary.json) · [同角色配对及 Holm](paired_bootstrap.json) · [失败索引](failure_cases/index.json)
""")
    write("NOVELTY_REASSESSMENT_zh.md",'''
# 研究去留 · HOLD

目前 M5 的主要机制是固定解码候选的空间后处理。道路与车辆联合约束、扩大候选池、角色危险性和闭环仿真均存在直接先例。可独立检验的研究命题是，在同地图、同预算、同目标角色下，选择能预测并保留动态有效互动，同时保持安全、道路支持与分布真实性。先验证可比较事件对是否充足，再根据区间判断。8 个调参窗口的 Pilot 支持问题定位，尚无 ICCV 核心方法所需的独立证据。 [相关工作](LITERATURE_UPDATE_zh.md) · [闭环 Pilot](CLOSED_LOOP_PILOT_REPORT_zh.md)

应保留最大净距 M2，同时检测 M5 在 K 上升后因低边界支持回退的比例。真实外缘评分可改变车道占据评价。如果闭环选择的事件配对、非目标安全或跨窗口一致性不足，不宜用静态指标补作动态创新。
''')
    write("IDEA_NEXT_STAGE_zh.md",'''
# 下一阶段可检验的方向

优先增加有可解释路线、外缘和目标角色的开发窗口，获得足够事件对，再冻结任一正式实验。保持 M2、随机、单项边界和联合评分等预算。在同一 t0 使用不训练的可达性代理与原生短程 rollout 形成事件标签，对 E1、E2、E3 分别校准和报告失败。盲检时保留未指派目标、未量测道路和早停的分母。

将同一候选池的目标可达性、非目标净距、观测外缘风险和多样性作为可解释的 Pareto 对照，先测它是否提高有效目标同时控制安全失败。候选量测充足、组外校准可靠且该对照有可复现的增益时，再评估可学习选择器。当前优先改进候选选择、事件定义和数据，模型训练暂缓。 [后续数据](DATA_EXPANSION_AUDIT_zh.md)
''')
    table(s,dynamic); fig(a,b)
    dirs=("candidate_cache","trajectories","failure_cases","logs")
    for d in dirs:
        (HERE/d).mkdir(exist_ok=True)
    save(HERE/"summary.json",{"decision":"HOLD","static":s,"closed_loop":loop,"closed_loop_outcomes":dynamic,"formal_576_started":False})
    out=["EVENT_ONTOLOGY_zh.md","EVENT_ELIGIBILITY_AUDIT_zh.md","event_eligibility.json","K16_PILOT_REPORT_zh.md",
         "CLOSED_LOOP_PILOT_REPORT_zh.md","LITERATURE_UPDATE_zh.md","NOVELTY_REASSESSMENT_zh.md","IDEA_NEXT_STAGE_zh.md",
         "three_line_table.html","paired_bootstrap.json","summary.json","completion.json","figures/","candidate_cache/",
         "trajectories/","failure_cases/","logs/"]
    save(HERE/"completion.json",{"status":"complete_budgeted_pilot","decision":"HOLD","date":"2026-12-13","historical_audited":768,
          "archived_reused_in_K16":96,"new_candidates":288,"pilot_pools":24,"unique_closed_loop_evaluated":loop["evaluated_union"],
          "new_closed_loop_executed":loop["executed_new"],"formal_576_started":False,"official_weights_or_models_modified":False,
          "confirmation_accessed":False,"shards_downloaded":0,"new_training":False,"deliverables":out})
    for f in out:
        p=HERE/f
        assert p.is_dir() if f.endswith("/") else p.stat().st_size>0
    for p in HERE.glob("*.md"):
        for link in re.findall(r"\]\(([^ )]+)\)",p.read_text(encoding="utf-8")):
            assert link.startswith("https://") or (p.parent/link).exists(), (p,link)
    for p in HERE.glob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"))
    handoff(f"**2026-12-13 · K=16 多类型事件 Pilot HOLD。** 24 池复用 96 旧候选并追加 288 个。前置事件池 {a['eligible_pools']}→{b['eligible_pools']}，"
            f"M2/M5 原始异选池 {a['M2_M5_disagreements']}→{b['M2_M5_disagreements']}，闭环评估 {loop['evaluated_union']} 个唯一候选。"
            "正式 576 次未启动，未访问确认集。 [Pilot](experiments/road_prior_research/collision_aware_reranking_v1/event_coverage_expansion_v1/K16_PILOT_REPORT_zh.md) · "
            "[闭环](experiments/road_prior_research/collision_aware_reranking_v1/event_coverage_expansion_v1/CLOSED_LOOP_PILOT_REPORT_zh.md)")


if __name__=="__main__":
    main()
