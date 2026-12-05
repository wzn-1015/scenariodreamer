"""Resume paired closed-loop simulations from independent trajectory records."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "route_headway_pilot"))
from run import ROOT as BASELINE_ROOT, reproduce, stable_seed
from policies.idm_policy import IDMPolicy
from simulator import Simulator

assert ROOT == BASELINE_ROOT
MAPS = ROOT / "metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles"
AUDIT = HERE.parent / "route_headway_pilot/map_capacity.json"
STEPS = 120
DT = 0.1


class VectorizedIDM(IDMPolicy):
    def _get_closest_lane_from_position(self, position, lane_geometries, max_dist=None):
        distance = np.linalg.norm(lane_geometries - position, axis=-1)
        index = np.unravel_index(distance.argmin(), distance.shape)
        return int(index[0]), int(index[1]), distance[index]


def cohort_paths(waymo=False, prospective=False, cohort_dir=None):
    if cohort_dir is not None:
        return cohort_dir / "cohort_testing.json", cohort_dir / "maps", cohort_dir
    if not waymo and not prospective:
        return AUDIT, MAPS, HERE
    destination = HERE / ("waymo_prospective" if prospective else "waymo_test")
    return destination / "cohort_testing.json", destination / "maps", destination


def simulate(env, planner, index, scene, seed, intervention):
    reproduce.setup_torch(stable_seed(scene, seed))
    torch.set_float32_matmul_precision("highest")
    obs = env.reset(index)
    if hasattr(planner, "reset"):
        planner.reset(obs)
    ego, actors, visible = [], [], []

    def record():
        ego.append(env.ego_state.copy())
        states = env.data_dict["agent"][-1]
        actors.append(states.copy())
        visible.append(env.agent_active & ~env.left_scene & (states[:, 7] == 1))

    start = time.monotonic()
    record()
    with intervention as diagnostics, torch.no_grad():
        for step in range(STEPS):
            step_seed = stable_seed(scene, seed, step, "closed-loop")
            np.random.seed(step_seed)
            torch.manual_seed(step_seed)
            obs, terminal, info = env.step(planner.act(obs))
            record()
            if terminal:
                break
    if not terminal or not info:
        raise RuntimeError(f"Simulator did not report termination for {scene}")
    outcomes = {key: float(value) if key == "progress" else bool(value) for key, value in info.items()}
    outcomes["steps"] = len(ego) - 1
    outcomes["wall_s"] = time.monotonic() - start
    outcomes["guidance"] = diagnostics
    return {"ego": np.array(ego), "actors": np.array(actors), "visible": np.array(visible),
            "outcomes": json.dumps(outcomes)}


def run(args):
    audit, maps, destination = cohort_paths(args.waymo, args.prospective, args.cohort_dir)
    scenarios = [s for s in json.loads(audit.read_text(encoding="utf-8"))["scenes"]
                 if s["candidate_vehicles"]]
    if args.scenes:
        selected = set(args.scenes)
        scenarios = [s for s in scenarios if s["scene"] in selected]
        if {s["scene"] for s in scenarios} != selected:
            raise ValueError("A requested scene was absent from the topology audit")
    if args.limit is not None:
        scenarios = scenarios[:args.limit]
    pending = [(case, seed, arm) for case in scenarios for seed in args.seeds for arm in args.arms]
    output = destination / ("trajectories" if args.ego_policy == "idm" else "trajectories_rl")
    output.mkdir(exist_ok=True)
    reproduce.setup_torch()
    torch.set_float32_matmul_precision("highest")
    overrides = [f"sim.policy={args.ego_policy}", "sim.verbose=False", f"sim.steps={STEPS}",
                 f"sim.dataset_path={maps.as_posix()}"]
    if args.ego_policy == "rl":
        rl_maps = destination / "maps_rl"
        missing = [case["scene"] for case in scenarios if not (rl_maps / Path(case["scene"]).with_suffix(".json")).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing RL map conversion for {missing[0]}")
        overrides.append(f"sim.json_path={rl_maps.as_posix()}")
    cfg = reproduce.config(overrides)
    assert not cfg.sim.simulate_vehicles_only and cfg.sim.dt == DT
    env = Simulator(cfg)
    env.test_files = sorted(path.as_posix() for path in maps.glob("*.pkl"))
    indices = {Path(path).name: i for i, path in enumerate(env.test_files)}
    if args.ego_policy == "rl":
        from policies.rl_policy import RLPolicy
        planner = RLPolicy(cfg.sim)
    else:
        planner = (VectorizedIDM if args.fast_idm else IDMPolicy)(cfg, env)
    for case, seed, arm in pending:
        scene = case["scene"]
        seed_scene = case.get("seed_scene", scene)
        filename = output / f"{Path(scene).stem}_{seed}_{arm}.npz"
        if filename.exists():
            if args.verify_idm and arm == "original":
                actual = simulate(env, planner, indices[scene], seed_scene, seed, nullcontext({}))
                with np.load(filename) as reference:
                    for key in ("ego", "actors", "visible"):
                        np.testing.assert_array_equal(actual[key], reference[key], err_msg=f"{scene}: {key}")
                    left = json.loads(actual["outcomes"])
                    right = json.loads(reference["outcomes"].item())
                    left.pop("wall_s")
                    right.pop("wall_s")
                    assert left == right
                print(f"IDM equality verified for {scene}, seed={seed}", flush=True)
            continue
        if arm == "original":
            intervention = nullcontext({})
        elif arm == "target_rtg":
            from collision_guidance import target_return_tilt
            target = case["candidate_vehicles"][0]["actor_index"]
            intervention = target_return_tilt(env.behaviour_model, target)
        else:
            from controller import steer
            intervention = steer(env, case, seed, arm)
        result = simulate(env, planner, indices[scene], seed_scene, seed, intervention)
        temporary = filename.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(filename)
        print(json.dumps({"scene": scene, "seed": seed, "arm": arm, **json.loads(result["outcomes"])}),
              flush=True)
    print(f"Done {len(pending)} requested rollouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--arms", nargs="+", default=["original"])
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--waymo", action="store_true")
    cohort.add_argument("--prospective", action="store_true")
    cohort.add_argument("--cohort-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fast-idm", action="store_true")
    parser.add_argument("--ego-policy", choices=["idm", "rl"], default="idm")
    parser.add_argument("--verify-idm", action="store_true")
    args = parser.parse_args()
    if args.verify_idm and args.ego_policy != "idm":
        parser.error("--verify-idm requires the IDM planner")
    run(args)
