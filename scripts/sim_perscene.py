"""Per-scene closed-loop evaluation (same setup as run_simulation.py).

Writes a CSV/JSON with one row per scenario plus the aggregate metrics, so the
closed-loop results can be analysed and plotted instead of only averaged.
"""
import csv
import json
import os
import random

import hydra
import numpy as np
import torch
from tqdm import tqdm

from cfgs.config import CONFIG_PATH
from policies.idm_policy import IDMPolicy
from policies.rl_policy import RLPolicy
from simulator import Simulator


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg):
    torch.manual_seed(cfg.sim.seed)
    random.seed(cfg.sim.seed)
    np.random.seed(cfg.sim.seed)

    env = Simulator(cfg)
    policy = RLPolicy(cfg.sim) if cfg.sim.policy == "rl" else IDMPolicy(cfg, env)

    names = sorted(os.listdir(cfg.sim.dataset_path))
    names = [n for n in names if n.endswith(".pkl")]

    rows = []
    for i in tqdm(range(env.num_test_scenarios)):
        obs = env.reset(i)
        if hasattr(policy, "reset"):
            policy.reset(obs)
        info = {}
        for _ in range(env.steps):
            action = policy.act(obs)
            obs, terminated, info = env.step(action)
            if terminated:
                break
        rows.append({
            "scene": names[i] if i < len(names) else str(i),
            "collision": float(info.get("collision", 0)),
            "off_route": float(info.get("off_route", 0)),
            "completed": float(info.get("completed", 0)),
            "progress": float(info.get("progress", 0)),
        })

    out_dir = os.path.dirname(os.path.abspath(__file__)) + "/../runs/perscene"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sim_perscene.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = {
        "n_scenes": len(rows),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "off_route_rate": float(np.mean([r["off_route"] for r in rows])),
        "completed_rate": float(np.mean([r["completed"] for r in rows])),
        "progress_mean": float(np.mean([r["progress"] for r in rows])),
        "progress_std": float(np.std([r["progress"] for r in rows])),
    }
    with open(os.path.join(out_dir, "sim_aggregate.json"), "w") as f:
        json.dump(agg, f, indent=2)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
