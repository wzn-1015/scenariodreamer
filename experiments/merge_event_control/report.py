"""Summarize matched scene/seed pairs and retain every requested trial."""

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = {"envelope_long_obstacles": "多车联合前瞻（周边外推3.2秒）",
         "envelope_long_obstacles_ahead": "多车联合前瞻（周边外推3.2秒，目标车先行）",
         "original": "原始 CtRL-Sim", "one_step": "单步时距", "multi_step": "多步时距",
         "multi_ahead": "多步时距（目标车先行）", "envelope": "多车联合前瞻",
         "envelope_ahead": "多车联合前瞻（目标车先行）", "branch_proposals": "车道分支补充候选",
         "branch_proposals_ahead": "车道分支补充候选（目标车先行）", "phase": "按汇入阶段选择性干预",
         "phase_ahead": "按汇入阶段选择性干预（目标车先行）", "nearest": "平面最近车（同一多车前瞻）",
         "schedule": "显式时窗规划", "schedule_ahead": "显式时窗规划（目标车先行）",
         "track": "路线引导动作候选", "track_ahead": "路线引导动作候选（目标车先行）",
         "reactive": "考虑自车响应的时窗", "reactive_ahead": "考虑自车响应的时窗（目标车先行）"}


def aggregate(rows, arms):
    grouped = {(r["scene"], r["seed"], r["arm"]): r for r in rows if r["two_upstream_branches"]}
    cases = sorted({(s, seed) for s, seed, _ in grouped if all((s, seed, a) in grouped for a in arms)})
    if not cases:
        raise ValueError("There are no fully matched rollouts for the requested arms")
    summary = {}
    scene_ids = sorted({s for s, _ in cases})
    bootstrap = np.random.default_rng(47).integers(0, len(scene_ids), size=(10000, len(scene_ids)))
    for arm in arms:
        items = [grouped[s, seed, arm] for s, seed in cases]
        objective = "target_ahead" if arm.endswith("ahead") else "target_behind"
        fields = ("both_clear", "valid_pair", "target_behind", "target_ahead", "collision", "off_route",
                  "ego_target_collision", "target_background_collision", "target_corridor_loss", "short_route_censoring")
        values = {field: sum(r[field] for r in items) for field in fields}
        values["eligible_pairs"] = len(items)
        values["requested_order_success"] = values[objective]
        values["new_order_success"] = sum(r[objective] and not grouped[s, seed, "original"][objective]
                                          for r, (s, seed) in zip(items, cases))
        values["lost_order_success"] = sum(not r[objective] and grouped[s, seed, "original"][objective]
                                           for r, (s, seed) in zip(items, cases))
        differences = {
            s: [int(grouped[s, seed, arm][objective]) - int(grouped[s, seed, "original"][objective])
                for scene, seed in cases if scene == s] for s in scene_ids
        }
        scene_rates = np.array([np.mean(differences[s]) for s in scene_ids])
        values["paired_delta_pp"] = float(100 * scene_rates.mean())
        values["paired_scene_bootstrap_ci95_pp"] = (100 * np.quantile(scene_rates[bootstrap].mean(axis=1),
                                                                      [0.025, 0.975])).tolist()
        values["mean_ego_progress_m"] = float(np.mean([r["progress"] for r in items]))
        accel = [r["target_abs_accel_p95"] for r in items if r["target_abs_accel_p95"] is not None]
        values["median_target_abs_accel_p95"] = float(np.median(accel)) if accel else None
        for key in ("guided", "changed", "no_feasible_token", "favorable_candidates", "selected_favorable",
                    "selected_outside_top_k", "recovered_feasible_steps", "kept_prior_action", "nearest_incompatible"):
            values[key] = sum(r["guidance"].get(key, 0) for r in items)
        summary[arm] = values
    dual = {}
    for arm in arms:
        companion = "multi_ahead" if arm == "multi_step" else arm + "_ahead"
        if companion in arms:
            dual[arm] = sum(grouped[s, seed, arm]["target_behind"] and
                            grouped[s, seed, companion]["target_ahead"] for s, seed in cases)
    return {"matched_cases": cases, "arms": summary, "both_orders_successful": dual}


def main(args):
    output = HERE / "waymo_prospective" if args.prospective else (HERE / "waymo_test" if args.waymo else HERE)
    rows = json.loads((output / "outcomes.json").read_text(encoding="utf-8"))
    if args.simple_routes:
        rows = [row for row in rows if row["simple_routes"]]
    summary = aggregate(rows, args.arms)
    suffix = (f"_{args.tag}" if args.tag else "") + ("_simple_routes" if args.simple_routes else "")
    (output / f"summary{suffix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    name = "Waymo 独立初态" if args.prospective else ("Waymo 测试快照" if args.waymo else "官方生成环境")
    n = len(summary["matched_cases"])
    scenes = len({s for s, _ in summary["matched_cases"]})
    lines = [f"# {name}的闭环汇入实验", "",
             f"共 {scenes} 个不同场景、{n} 个场景与种子配对。各组使用相同初态、IDM 自车策略、CtRL-Sim 模型和每步随机种子。",
             "最多仿真 12 秒。两车起始时须位于不同上游支路。通过和驶离由实际轨迹判定。",
             "计时门位于共享车道起点之后 5 米。有效事件要求两车通过并继续驶过门后 3 米，",
             "且自车未碰撞或偏离、指定背景车在通过前保持在对应道路走廊且未碰撞。",
             "目标间隔固定为 1.6 秒，成功区间为 0.8 到 2.8 秒，正负由通过先后决定。",
             "原始组同时列出两种通过顺序。其余组按各自控制目标计成功。", "",
             "| 方法 | 两车驶离 | 有效汇入 | 目标车后行成功 | 目标车先行成功 | 自车碰撞 | 自车偏离 | 指定车车对碰撞 | 指定车与背景车碰撞 | 指定车偏离走廊 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, a in summary["arms"].items():
        parts = [f"{a[key]}/{n}" for key in ("both_clear", "valid_pair", "target_behind", "target_ahead", "collision",
                                             "off_route", "ego_target_collision", "target_background_collision", "target_corridor_loss")]
        lines.append("| " + " | ".join([NAMES[arm], *parts]) + " |")
    lines += ["", "| 方法 | 新增目标成功 | 丢失目标成功 | 自车平均进度（米） | 动作重选步数 | 无可行候选步数 | 短路线可能截断目标车后行观察 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, a in summary["arms"].items():
        lines.append(f"| {NAMES[arm]} | {a['new_order_success']} | {a['lost_order_success']} | "
                     f"{a['mean_ego_progress_m']:.2f} | {a['changed']} | {a['no_feasible_token']} | {a['short_route_censoring']} |")
    if summary["both_orders_successful"]:
        lines += ["", "同一初态和随机种子下，两种相反汇入顺序都生成成功的配对数。"]
        lines.extend(f"- {NAMES[arm]} {count}/{n}" for arm, count in summary["both_orders_successful"].items())
    lines += ["", "配对变化按场景等权计算。区间按场景重采样 10,000 次，仅作小样本不确定性描述。", "",
              "| 方法 | 目标顺序成功率差（百分点） | 场景重采样 95% 区间（百分点） |",
              "|---|---:|---:|"]
    for arm, a in summary["arms"].items():
        low, high = a["paired_scene_bootstrap_ci95_pp"]
        lines.append(f"| {NAMES[arm]} | {a['paired_delta_pp']:+.1f} | [{low:+.1f}, {high:+.1f}] |")
    lines += ["", "这些结果对应当前筛选队列。真实初态的 Waymo 队列来自官方预处理道路和车辆快照，",
              "规划路线由有向道路图构造。原始轨迹标签和道路边界未提供，无法计算 Waymo 榜单的分布现实性总分。"]
    (output / f"RESULTS{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--waymo", action="store_true")
    parser.add_argument("--prospective", action="store_true")
    parser.add_argument("--simple-routes", action="store_true")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--tag", choices=["replication", "selection", "baseline", "reaction", "long_obstacles"])
    main(parser.parse_args())
