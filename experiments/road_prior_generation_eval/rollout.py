"""Short-route closed-loop pilot using the paired generated initial scenes."""
import copy
import hashlib
import json
import random

from evaluate import ARMS, HERE, collect_samples, official, store_batch
from policies.idm_policy import IDMPolicy
from simulator import Simulator
from utils.sim_env_helpers import check_scene_validity, clean_up_scene, postprocess_sim_env, sample_route
from utils.lane_graph_helpers import resample_polyline_every
import numpy as np
import torch

ROUTE_POINTS = 30
STEPS = 80
MAX_CASES = 6


def scene_seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def prepare(raw, route):
    if raw["agent_types"][0].argmax() != 0:
        return None, "ego_not_vehicle"
    clean = clean_up_scene(copy.deepcopy(raw), "waymo", "initial_scene")
    clean["route"] = route.copy()
    env = postprocess_sim_env(clean, route_length=ROUTE_POINTS, dataset="waymo")
    if env["route_lane_indices"] is None:
        return None, "route_lane_matching_failed"
    if env["num_agents"] <= 1:
        return None, "no_other_agents_after_filtering"
    return env, "eligible"


def select(samples):
    records = {}
    selected = []
    folders = {arm: HERE / "rollout_inputs" / arm for arm in ARMS}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    for key, original in samples["official"].items():
        if not check_scene_validity(original, "waymo"):
            records[key] = {"lane_filter": "failed"}
            continue
        random.seed(scene_seed(key))
        route, found = sample_route(original, "waymo")
        if not found or len(resample_polyline_every(route, every=1)) < ROUTE_POINTS:
            records[key] = {"lane_filter": "no_eligible_route"}
            continue
        # Same lane stream and same sampled route for all arms.
        environments = {}
        statuses = {}
        for arm in ARMS:
            environments[arm], statuses[arm] = prepare(samples[arm][key], route)
        records[key] = statuses
        if len(selected) < MAX_CASES and all(status == "eligible" for status in statuses.values()):
            selected.append(key)
            for arm in ARMS:
                store_batch(folders[arm] / f"{key}.pkl", environments[arm])
    eligible_counts = {arm: sum(row.get(arm) == "eligible" for row in records.values()) for arm in ARMS}
    common_count = sum(all(row.get(arm) == "eligible" for arm in ARMS) for row in records.values())
    selection = {"selected": selected, "eligible_counts": eligible_counts, "eligible_all_arms": common_count,
                 "qualification": records, "route_points_one_meter_spacing": ROUTE_POINTS,
                 "rollout_steps_max": STEPS, "dt": 0.1, "policy": "IDM", "behavior": "official CtRL-Sim"}
    official.save("rollout_selection.json", selection)
    return selected, folders, selection


def rollout(selected, folders):
    torch.set_float32_matmul_precision("highest")
    cfg = official.config(["sim.policy=idm", "sim.mode=scenario_dreamer", "sim.verbose=False",
                           f"sim.steps={STEPS}", f"sim.dataset_path={folders['official'].as_posix()}"])
    env = Simulator(cfg)
    rows = []
    for key in selected:
        for arm in ARMS:
            path = folders[arm] / f"{key}.pkl"
            env.test_files = [path.as_posix()]
            env.num_test_scenarios = 1
            planner = IDMPolicy(cfg, env)
            seed = scene_seed(key)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            with torch.no_grad():
                obs = env.reset(0)
                planner.reset(obs)
                for step in range(STEPS):
                    obs, terminal, info = env.step(planner.act(obs))
                    if terminal:
                        break
            row = {"scene": key, "arm": arm, "steps": step + 1, "agents": len(env.scenario_dict["agents"]) + 1,
                   **{name: float(info[name]) for name in ("collision", "off_route", "completed", "progress")}}
            rows.append(row)
            official.save("rollout_rows.json", rows)
            print(json.dumps(row), flush=True)
    return rows


def report(selection, rows):
    summary = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {"scenes": len(group), "eligible_before_limit": selection["eligible_counts"][arm],
                        "collided": sum(r["collision"] for r in group),
                        "off_route": sum(r["off_route"] for r in group),
                        "completed": sum(r["completed"] for r in group),
                        "mean_progress_m": float(np.mean([r["progress"] for r in group])) if group else None}
    official.save("rollout_metrics.json", {"selection": selection["selected"], "arms": summary})
    lines = ["# 新生成场景的闭环短程试验", "",
             "基于同一批配对生成的初始场景，用官方函数验证车道并沿同一路线处理各组的初始车辆。",
             f"每条路线保留 {ROUTE_POINTS} 个间隔一米的点，各组最多仿真 {STEPS} 步（8 秒）。",
             "自车由 IDM 驱动，背景车辆由官方 CtRL-Sim 控制。每个配对场景使用相同仿真随机种子。",
             "仅取所有版本均可仿真的前六个配对案例，且每个版本处理后至少有一辆背景对象。此规则用于短程试验，因此另报各组可用率。",
             "原报告的 75 个 200 米环境和本次短程试验采用不同路线与筛选口径。", "",
             f"所有版本都满足条件的场景共有 {selection['eligible_all_arms']} 个。", "",
             "| 解码器 | 可用场景数 | 闭环场景数 | 自车碰撞场景数 | 偏离路线数 | 路线完成数 | 平均进度（m） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, m in summary.items():
        progress = "—" if m["mean_progress_m"] is None else f"{m['mean_progress_m']:.2f}"
        lines.append(f"| {arm} | {m['eligible_before_limit']} | {m['scenes']} | {m['collided']:.0f} | {m['off_route']:.0f} | {m['completed']:.0f} | {progress} |")
    (HERE / "CLOSED_LOOP.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    official.setup_torch()
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    scenes = collect_samples(protocol["count"], protocol["batch_size"])
    cases, folders, selection = select(scenes)
    print(json.dumps({k: v for k, v in selection.items() if k != "qualification"}), flush=True)
    report(selection, rollout(cases, folders) if cases else [])
