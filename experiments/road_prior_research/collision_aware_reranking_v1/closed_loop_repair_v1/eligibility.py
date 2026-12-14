"""Audit t0 E1 assignment at candidate, pool and WOMD-window levels."""

from collections import Counter
from html import escape
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"closed_loop_validation_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def static():
    a=read(OLD/"logs"/"history_and_admission.json")
    ids={p["scenario_id"]:p["ordinal"] for p in a["scenes"]}
    pools=[]
    for p in a["selected_pools"]:
        if p["partition"]!="development_evaluation":
            continue
        eligible=[{"candidate_id":q["id"],"decoder_token_id":q["e1_target"]["decoder_token_id"],
                   "native_actor_index":q["e1_target"]["target"],"initial_net_gap_m":q["e1_target"]["initial_gap_m"],
                   "initial_headway_s":q["e1_target"]["initial_headway_s"],"initial_ego_speed_mps":q["e1_target"]["initial_ego_speed_mps"]}
                  for q in p["candidates"] if q["e1_target"] is not None]
        methods={m:r["chosen_id"] for m,r in p["methods"].items() if m.startswith("M")}
        pools.append({"scenario_id":p["scenario_id"],"ordinal":ids[p["scenario_id"]],"seed":p["seed"],
                      "eligible":eligible,"selected":methods})
    counts=Counter(len(p["eligible"]) for p in pools)
    counts_by_seed={seed:{str(k):sum(p["seed"]==seed and len(p["eligible"])==k for p in pools) for k in range(5)}
                   for seed in sorted({p["seed"] for p in pools})}
    qualified=[p for p in pools if p["eligible"]]
    paired={}
    for m in ("M0","M1","M2","M3","M4"):
        both=[p for p in pools if {p["selected"]["M5"],p["selected"][m]}.issubset({e["candidate_id"] for e in p["eligible"]})]
        different=[p for p in both if p["selected"]["M5"]!=p["selected"][m]]
        paired[m]={"both_eligible_pools":len(both),"both_eligible_windows":len({p["ordinal"] for p in both}),
                   "distinct_candidate_both_eligible_pools":len(different),"distinct_candidate_both_eligible_windows":len({p["ordinal"] for p in different}),
                   "distinct_pool_keys":[[p["ordinal"],p["seed"]] for p in different]}
    return {"development_candidates":sum(len(p["eligible"]) for p in pools),"development_pools":len(pools),
            "development_windows":len({p["scenario_id"] for p in pools}),"eligible_pool_count":len(qualified),
            "eligible_window_count":len({p["ordinal"] for p in qualified}),
            "pool_histogram":{str(k):counts[k] for k in range(5)},
            "pool_histogram_by_seed":counts_by_seed,
            "qualified_candidate_counts_by_seed":{seed:sum(len(p["eligible"]) for p in pools if p["seed"]==seed)
                                                   for seed in counts_by_seed},
            "paired_M5":paired,"pools":pools}


def trace_audit():
    entries=[]
    for version,path in (("historical",OLD/"trajectories"/"smoke"),("repaired",HERE/"trajectories"/"smoke")):
        for p in sorted(path.glob("*.json")):
            r=read(p)
            t=r["target"]
            if not t:
                continue
            with np.load(p.with_suffix(".npz")) as a:
                slot=t["target"]; ids=a["decoder_token_ids"]; state=a["states"][:,slot]
                exists=state[:,7]==1
                active=a["active"][:,slot]
                visible=a["visible"][:,slot]
                entries.append({"version":version,"scenario_id":r["scenario_id"],"ordinal":r["ordinal"],"seed":r["seed"],
                                "candidate_id":r["candidate_id"],"decoder_token_id":t["decoder_token_id"],"sim_slot":slot,
                                "id_mapping_unique_and_matches":bool(ids[slot]==t["decoder_token_id"] and len(set(ids))==len(ids)),
                                "native_state_slots":len(state),"finite":bool(np.isfinite(state).all()),
                                "states_marked_exists":int(exists.sum()),"visible_frames":int(visible.sum()),"active_frames":int(active.sum()),
                                "all_frames_observable":bool((active&visible&exists).all()),
                                "native_size_unchanged":bool(np.array_equal(state[:,5:7],np.broadcast_to(state[0,5:7],state[:,5:7].shape))),
                                "target_event":r["metrics"]["target_event"] if r["metrics"] else None})
    return entries


def write():
    data=static()
    data["observed_trace_target_identity_diagnostics"]=trace_audit()
    data["formal_development_trajectory_evidence"]=None
    (HERE/"e1_eligibility.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    rows=[]
    for p in data["pools"]:
        rendered="；".join(f"候选 {q['candidate_id']} / token {q['decoder_token_id']} / {q['initial_headway_s']:.2f}s" for q in p["eligible"])
        row=[str(p["ordinal"]),p["scenario_id"],str(p["seed"]),str(len(p["eligible"])),rendered or "无"]
        rows.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in row)+"</tr>")
    summary="<tr>"+"".join(f"<td>{data['pool_histogram'][str(k)]}</td>" for k in range(5))+"</tr>"
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>E1 候选池覆盖</title>
<style>body{font:16px system-ui,sans-serif;color:#24394f;margin:42px}table{border-collapse:collapse;border-block:2px solid;margin-bottom:32px}th,td{padding:7px 16px;text-align:left}thead{border-bottom:1px solid}caption{font-weight:650;text-align:left;margin-bottom:8px}</style>
<h1>E1 前置资格覆盖</h1><p>资格在 t0 冻结。下表按 WOMD 窗口与种子列出原有 K=4 池。</p>
<table><caption>每池合格候选数</caption><thead><tr><th>0</th><th>1</th><th>2</th><th>3</th><th>4</th></tr></thead><tbody>"""
    html+=summary+"</tbody></table><table><caption>原始 144 池</caption><thead><tr><th>记录序号</th><th>窗口</th><th>种子</th><th>合格数</th><th>候选 ID、前车 token 和初始时距</th></tr></thead><tbody>"
    html+="\n".join(rows)+"</tbody></table></html>"
    (HERE/"e1_pool_distribution.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    write()
