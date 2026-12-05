"""Replay changed inpainting choices with the repository's normal IDM policy."""

from copy import deepcopy
import hashlib
import json
import pickle
import random

import numpy as np
import torch

from probe_model import HERE, load_scene
from sample_inpainting import official
from utils.sim_env_helpers import (_check_overlapping_tiles, _extend_simulation_environment,
                                   _transform_corners, clean_up_scene, postprocess_sim_env, sample_route)
from utils.lane_graph_helpers import estimate_heading, resample_polyline_every
from policies.idm_policy import IDMPolicy
from simulator import Simulator


def run():
    source = HERE / "phase3_inpainting_pilot"
    pilot = json.loads((source / "results.json").read_text(encoding="utf-8"))
    candidates = load_scene(source / "candidates.pkl")
    steps = 400
    envs = source / "merged_rollout_inputs"
    envs.mkdir(exist_ok=True)
    output = {"steps_limit": steps, "paired": [], "skipped": []}
    plan = []
    for row in pilot["scenes"]:
        first, second = row["native"], row["route_selection"]
        if first is None or first["draw"] == second["draw"]:
            continue
        prefix = row["prefix"]
        seed = int.from_bytes(hashlib.sha256(prefix.encode()).digest()[:4], "little")
        initial = load_scene(source / "inputs" / f"{prefix}.pkl")
        prefix_length = float(np.linalg.norm(np.diff(initial["route"], axis=0), axis=1).sum())
        _, last_heading = estimate_heading(initial["route"])
        corners = np.array([[32, 32], [-32, 32], [-32, -32], [32, -32]])
        tile = _transform_corners(corners, {"center": initial["route"][-1], "yaw": last_heading}, "waymo")
        if _check_overlapping_tiles(tile, initial["tile_occupancy"]):
            output["skipped"].append({"prefix": prefix, "reason": "overlapping_tile"})
            continue
        arms = {}
        route_length = round(prefix_length) + 30
        for arm, draw in (("first_valid", first["draw"]), ("route_screened", second["draw"])):
            sample = deepcopy(candidates[draw][prefix])
            random.seed(seed)
            route, found = sample_route(sample, "waymo")
            assert found
            scene = clean_up_scene(sample, "waymo", "inpainting")
            scene["route"] = route
            scene["tile_occupancy"] = [tile]
            merged = _extend_simulation_environment(deepcopy(initial), scene, route_length, "waymo")
            distance = len(resample_polyline_every(merged["route"], every=1))
            route_length = min(route_length, distance)
            arms[arm] = (merged, draw)
        if route_length <= prefix_length + 1:
            output["skipped"].append({"prefix": prefix, "reason": "no_common_extension_length"})
            continue
        inputs = {}
        for arm, (merged, draw) in arms.items():
            np.testing.assert_array_equal(merged["agent_states"][0], initial["agent_states"][0])
            env = postprocess_sim_env(merged, route_length=route_length, dataset="waymo")
            if env["route_lane_indices"] is None:
                output["skipped"].append({"prefix": prefix, "arm": arm, "reason": "route_lane_matching"})
                continue
            path = envs / f"{prefix}_{arm}.pkl"
            with path.open("wb") as f:
                pickle.dump(env, f)
            inputs[arm] = (path, draw)
        if len(inputs) == 2:
            plan.append((prefix, seed, prefix_length, route_length, inputs))

    if plan:
        cfg = official.config(["sim.policy=idm", "sim.mode=scenario_dreamer", "sim.verbose=False",
                               f"sim.steps={steps}", f"sim.dataset_path={envs.as_posix()}"])
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        simulator = Simulator(cfg)
        for prefix, seed, prefix_length, route_length, inputs in plan:
            pair = {"prefix": prefix, "seed": seed, "prefix_length_m": prefix_length,
                    "route_length_m": route_length}
            for arm, (path, draw) in inputs.items():
                simulator.test_files = [path.as_posix()]
                simulator.num_test_scenarios = 1
                planner = IDMPolicy(cfg, simulator)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                with torch.no_grad():
                    obs = simulator.reset(0)
                    planner.reset(obs)
                    for index in range(steps):
                        obs, done, info = simulator.step(planner.act(obs))
                        if done:
                            break
                pair[arm] = {"draw": draw, "steps": index + 1, **{key: float(info[key])
                             for key in ("collision", "off_route", "completed", "progress")}}
            output["paired"].append(pair)
    official.OUT = source
    official.save("rollout_smoke.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    run()
