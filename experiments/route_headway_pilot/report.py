"""Summarize measured rollout outcomes with paired scene/seed denominators."""
from pathlib import Path
import json

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def summarize(rows):
    n = len(rows)
    guided = sum(r["guided_steps"] for r in rows)
    forwarded = sum(r["prior_calls"] for r in rows)
    return {
        "n": n,
        "near_valid": sum(r["near_valid"] for r in rows),
        "wide_valid": sum(r["wide_valid"] for r in rows),
        "near_raw": sum(r["near_raw"] for r in rows),
        "wide_raw": sum(r["wide_raw"] for r in rows),
        "collisions": sum(r["ego_collision"] for r in rows),
        "off_route": sum(r["ego_off_route"] for r in rows),
        "target_violated_corridor": sum(r["target_corridor_violation_steps"] > 0 for r in rows),
        "target_background_collision": sum(r["target_background_collision"] for r in rows),
        "progress_m": float(np.mean([r["progress_m"] for r in rows])),
        "guided_steps": guided,
        "fallback_steps": sum(r["fallback_steps"] for r in rows),
        "unobserved_steps": sum(r["unobserved_steps"] for r in rows),
        "band_supported_steps": sum(r["band_supported_steps"] for r in rows),
        "prior_calls": forwarded,
        "changed_steps": sum(r["changed_steps"] for r in rows),
        "mean_selected_prior_rank": sum(r["selected_rank_total"] for r in rows) / guided if guided else None,
    }


def longest_band_run(values, interval):
    start = best = 0
    for value in values:
        start = start + 1 if value is not None and interval[0] <= value <= interval[1] else 0
        best = max(best, start)
    return best


def main():
    protocol = load("protocol.json")
    rows = load("rollouts.json")
    arms = protocol["arms"]
    cases = [(c["scene"], seed) for c in protocol["cases"] for seed in protocol["seeds"]]
    grouped = {(r["scene"], r["seed"], r["arm"]): r for r in rows}
    assert len(grouped) == len(rows) == len(cases) * len(arms)
    assert set(grouped) == {(s, seed, arm) for s, seed in cases for arm in arms}
    for row in rows:
        assert len(row["headway_trace_s"]) == row["steps"]
        assert row["guided_steps"] + row["fallback_steps"] == row["prior_calls"]
        assert row["band_supported_steps"] <= row["guided_steps"]
        assert not row["near_valid"] or row["near_raw"]
        assert not row["wide_valid"] or row["wide_raw"]
        for name in ("near", "wide"):
            samples = longest_band_run(row["headway_trace_s"], protocol["bands_s"][name])
            assert (samples >= protocol["persistence_steps"]) == row[name + "_raw"]
    result = {a: summarize([grouped[s, seed, a] for s, seed in cases]) for a in arms}
    for name, arm in result.items():
        arm["longest_observed_near_run_steps"] = max(
            longest_band_run(grouped[s, seed, name]["headway_trace_s"], protocol["bands_s"]["near"])
            for s, seed in cases
        )
    pair_stats = []
    for s, seed in cases:
        close = grouped[s, seed, "route_near"]["headway_trace_s"]
        far = grouped[s, seed, "route_wide"]["headway_trace_s"]
        differences = [b - a for a, b in zip(close, far) if a is not None and b is not None]
        pair_stats.append({"scene": s, "seed": seed, "common_observed_steps": len(differences),
                           "wide_minus_near_s": float(np.mean(differences)) if differences else None})
    deltas = [r["wide_minus_near_s"] for r in pair_stats if r["wide_minus_near_s"] is not None]
    pair = {"pairs_observed": len(deltas), "pairs_wide_larger": sum(x > 0 for x in deltas),
            "mean_wide_minus_near_s": float(np.mean(deltas)) if deltas else None}
    identical = sum(grouped[s, seed, "distance_near"]["headway_trace_s"] ==
                    grouped[s, seed, "route_near"]["headway_trace_s"] for s, seed in cases)
    raw_diff = [int(grouped[s, seed, "route_near"]["near_raw"]) -
                int(grouped[s, seed, "distance_near"]["near_raw"]) for s, seed in cases]
    near_comparison = {"exact_same_headway_traces": identical,
                       "raw_near_success_only_route": sum(x == 1 for x in raw_diff),
                       "raw_near_success_only_distance": sum(x == -1 for x in raw_diff)}
    (HERE / "summary.json").write_text(json.dumps({"arms": result, "pairs": pair, "case_pairs": pair_stats,
                                                  "distance_vs_route_near": near_comparison},
                                                 ensure_ascii=False, indent=2), encoding="utf8")
    labels = dict(original="原 CtRL-Sim", distance_near="平面距离近距组",
                  route_near="道路时距近距组", route_wide="道路时距宽裕组")
    lines = [
        "# 基于路线跟车时距的闭环仿真试验", "",
        f"从官方 75 个 Scenario Dreamer 200 米环境中按初始条件选出 {len(protocol['cases'])} 个既有跟车场景。"
        f"每场景使用 {len(protocol['seeds'])} 个种子，四组共执行 {len(rows)} 次。",
        "官方 IDM 控制自车，官方 CtRL-Sim 生成背景动作。引导组限定同一固定前车，最多检查该前车概率最高的 32 个动作 token。",
        "三组引导共用车道走廊、正间距与单步运动可行性筛选。平面距离组用前瞻欧氏距离评分。道路组用沿路线的前瞻净间距除以自车沿路线速度评分。",
        "执行第一步后重新读取仿真状态。动作来源为已有模型。",
        "目标前车持续为同向走廊内最近前车至少 0.5 秒，并满足近距 0.65–1.50 秒或宽裕 2.00–3.40 秒时距，记为原始事件。",
        "自车碰撞、偏离路线、目标车超出路线走廊或与背景对象碰撞的回合记为事件无效。",
        "路线走廊是几何代理。时距量的是当前净车距与自车速度之比，与车辆相撞所需的时间含义不同。",
        "宽裕区间可包含起始状态，宽裕命中可表示维持已有间距。选样与仿真发生在同一旧环境库，结论范围为试验队列。",
        "", "| 组别 | 有效近距 | 有效宽裕 | 原始近距 | 自车碰撞 | 自车偏离 | 目标车与背景车碰撞 | 目标车超出走廊 | 平均进度（m） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, a in result.items():
        n = a["n"]
        lines.append(f"| {labels[arm]} | {a['near_valid']}/{n} | {a['wide_valid']}/{n} | "
                     f"{a['near_raw']}/{n} | {a['collisions']}/{n} | {a['off_route']}/{n} | "
                     f"{a['target_background_collision']}/{n} | {a['target_violated_corridor']}/{n} | {a['progress_m']:.2f} |")
    lines += ["", "短时前瞻候选覆盖率只诊断采样空间。主结果来自真实闭环轨迹。",
              "", "| 组别 | 常规动作采样回退次数 | 引导次数 | 至少一个候选预计进入目标区间 | 目标动作变化次数 |",
              "|---|---:|---:|---:|---:|"]
    for arm in arms[1:]:
        a = result[arm]
        lines.append(f"| {labels[arm]} | {a['fallback_steps']} | {a['guided_steps']} | "
                     f"{a['band_supported_steps']}/{a['prior_calls']} | {a['changed_steps']} |")
    lines += ["", "固定同一初态与种子，逐帧比较两个道路组同时可测的跟车关系。"
              f"可比较的配对为 {pair['pairs_observed']} 组，其中宽裕组的平均时距更大者为 {pair['pairs_wide_larger']} 组。"]
    if deltas:
        lines.append(f"对各配对等权汇总，宽裕组比近距组的时距平均大 {pair['mean_wide_minus_near_s']:+.3f} 秒。")
    lines += ["", f"道路近距与平面距离近距的逐帧时距完全相同者有 {identical}/{len(cases)} 组。"
              f"仅道路组和仅距离组达到原始近距事件的配对分别为 {near_comparison['raw_near_success_only_route']}、"
              f"{near_comparison['raw_near_success_only_distance']}。"]
    road = result["route_near"]
    lines.append(f"道路近距组实测最长一次近距持续 {road['longest_observed_near_run_steps']} 帧。"
                 "候选预测达标次数与实测持续达标次数采用独立口径。")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps({"arms": result, "pairs": pair}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
