"""Paired CtRL-Sim simulation pilot for route-relative following-gap control."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "runs/baseline_20261201"))
import reproduce
import numpy as np
import torch
from policies.idm_policy import IDMPolicy
from simulator import Simulator
from utils.collision_helpers import batched_collision_checker
from utils.k_disks_helpers import forward_k_disks
from utils.sim_helpers import ego_collided


STEPS = 65
DT = 0.1
K = 32
SUSTAIN_STEPS = 5
NEAR_BAND = (0.65, 1.5)
WIDE_BAND = (2.0, 3.4)
ARMS = ("original", "distance_near", "route_near", "route_wide")


def save(name, data):
    path = HERE / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little")


class Route:
    def __init__(self, points):
        positions = np.asarray(points)[:, :2]
        steps = np.diff(positions, axis=0)
        length = np.linalg.norm(steps, axis=1)
        valid = length > 1e-8
        if not valid.any():
            raise ValueError("degenerate route")
        self.start = positions[:-1][valid]
        self.delta = steps[valid]
        self.length = length[valid]
        self.cumulative = np.r_[0.0, np.cumsum(self.length)[:-1]]
        self.tangent = self.delta / self.length[:, None]

    def project(self, points):
        points = np.atleast_2d(points)
        difference = points[:, None, :] - self.start[None, :, :]
        along = np.clip(np.einsum("nsi,si->ns", difference, self.tangent), 0, self.length)
        distance = np.linalg.norm(difference - along[..., None] * self.tangent, axis=-1)
        index = distance.argmin(axis=1)
        rows = np.arange(len(points))
        return self.cumulative[index] + along[rows, index], distance[rows, index], self.tangent[index]

    def relation(self, ego, actors):
        s, d, tangent = self.project(np.vstack((ego[:2], actors[:, :2])))
        gap = s[1:] - s[0] - (ego[5] + actors[:, 5]) / 2
        ego_speed = float(ego[2:4] @ tangent[0])
        heading = np.c_[np.cos(actors[:, 4]), np.sin(actors[:, 4])]
        aligned = (heading * tangent[1:]).sum(axis=1) >= 0.85
        on_route = (d[1:] <= 1.75) & (d[0] <= 1.75) & aligned
        return gap, ego_speed, d[1:], on_route, tangent[1:]


def choose_target(data):
    route = Route(data["route"])
    actors = data["agents"][:-1, 0]
    ego = data["agents"][-1, 0]
    if not len(actors) or ego_collided(ego, actors):
        return None
    gap, speed, _, same, _ = route.relation(ego, actors)
    vehicles = (data["agent_types"][:-1, 1] == 1) & (actors[:, 7] == 1)
    if speed < 3:
        return None
    ahead = np.flatnonzero(vehicles & same & (gap > 0))
    if len(ahead) == 0:
        return None
    # Keep the nearest lead on the ego route, with no intervening vehicle.
    target = int(ahead[gap[ahead].argmin()])
    headway = float(gap[target] / speed)
    lead_speed = float(np.linalg.norm(actors[target, 2:4]))
    if not (1.55 <= headway <= 4.2 and 3 <= lead_speed and gap[target] <= 45):
        return None
    return {"target": target, "initial_headway_s": headway, "initial_gap_m": float(gap[target]),
            "initial_ego_speed_mps": speed}


def select_scenes(root, n):
    candidates = []
    for path in root.glob("*.pkl"):
        with path.open("rb") as handle:
            case = choose_target(pickle.load(handle))
        if case:
            candidates.append({"scene": path.name, **case})
    candidates.sort(key=lambda row: stable_seed("route-headway-cohort", row["scene"]))
    print(f"Eligible scenes: {len(candidates)}. Running {min(n, len(candidates))}.", flush=True)
    return candidates[:n], len(candidates)


def score_candidates(route, previous, ego, future, mode):
    gap, ego_speed, road_distance, on_route, tangent = route.relation(ego, future)
    previous_gap, _, previous_distance, _, _ = route.relation(ego, previous[None])
    old_speed = np.linalg.norm(previous[2:4])
    new_speed = np.linalg.norm(future[:, 2:4], axis=1)
    dv = np.abs(new_speed - old_speed)
    dyaw = np.abs(np.angle(np.exp(1j * (future[:, 4] - previous[4]))))
    # Simulated one-token admissibility, with conservative gap and route checks.
    safe = (gap > 0.75) & (road_distance <= max(1.75, previous_distance[0] + 0.08))
    safe &= (dv <= 1.5) & (dyaw <= 0.12)
    if ego_speed < 2 or previous_gap[0] < 0:
        return np.zeros(len(future)), np.zeros(len(future), dtype=bool), np.zeros(len(future), dtype=bool)
    lead_forward = np.einsum("ij,ij->i", future[:, 2:4], tangent)
    projected_gap = gap + lead_forward - ego_speed
    safe &= on_route & (projected_gap > 0.75)
    if mode == "distance_near":
        projected_ego = ego[:2] + ego[2:4]
        future_xy = future[:, :2] + future[:, 2:4]
        euclidean_gap = np.linalg.norm(future_xy - projected_ego, axis=1) - (ego[5] + previous[5]) / 2
        headway = euclidean_gap / ego_speed
        target = 1.15
    else:
        headway = projected_gap / ego_speed
        target = 1.15 if mode == "route_near" else 2.75
    band = WIDE_BAND if mode == "route_wide" else NEAR_BAND
    score = -np.abs(headway - target)
    return score, safe, safe & (headway >= band[0]) & (headway <= band[1])


@contextmanager
def intervention(env, target, mode, scene, seed):
    stats = {"guided_steps": 0, "fallback_steps": 0, "band_supported_steps": 0, "changed_steps": 0,
             "selected_rank_total": 0, "prior_calls": 0, "unobserved_steps": 0}
    if mode == "original":
        yield stats
        return
    behavior = env.behaviour_model
    original = behavior.predict
    route = Route(env.scenario_dict["route"])
    calls = []
    hook = behavior.model.decoder.predict_action.register_forward_hook(
        lambda _module, _inputs, output: calls.append(output.detach()))

    def predict(motion_datas, data_dict, correspondences):
        calls.clear()
        result = original(motion_datas, data_dict, correspondences)
        if not env.agent_active[target] or env.left_scene[target]:
            return result
        repeats = 2 if behavior.predict_rtgs else 1
        if len(calls) != repeats * len(motion_datas):
            raise RuntimeError("CtRL-Sim action head invocation mismatch")
        for i, key in enumerate(motion_datas):
            matches = np.flatnonzero(np.asarray(correspondences[key]) == target)
            if not len(matches):
                continue
            if len(matches) != 1 or matches[0] == 0:
                raise RuntimeError("Invalid target mapping")
            logits = calls[(i + 1) * repeats - 1]
            agents = behavior.cfg_dataset.max_num_agents
            time_step = min(behavior.t, behavior.cfg_dataset.train_context_length - 1)
            row = logits[0, time_step * agents + int(matches[0])] / behavior.action_temperature
            if row.numel() != len(env.ctrl_sim_dset.V):
                raise RuntimeError("Action head does not match k-disks vocabulary")
            scores, tokens = torch.topk(row, K)
            tokens = tokens.cpu().numpy()
            prior = scores.cpu().double().numpy()
            current = data_dict["agent"][-1][target]
            future = forward_k_disks(np.repeat(current[None], K, axis=0), tokens,
                                     env.ctrl_sim_dset.V, DT, np.ones(K))
            scored, eligible, reaches_band = score_candidates(route, current, env.ego_state, future, mode)
            # The actual ego pose has advanced one step in Simulator.step.
            # Screen exact vehicle boxes at that pose, before using the proxy score.
            relevant = np.flatnonzero(eligible)
            if len(relevant):
                fields = [0, 1, 4, 5, 6]
                overlaps = batched_collision_checker(env.ego_state[None, None, fields],
                                                      future[relevant][:, None, fields])[:, 0]
                eligible[relevant[overlaps.astype(bool)]] = False
            stats["prior_calls"] += 1
            if not eligible.any():
                stats["fallback_steps"] += 1
                return result
            stats["guided_steps"] += 1
            stats["band_supported_steps"] += int((eligible & reaches_band).any())
            adjusted = np.where(eligible, prior + 8.0 * scored, -np.inf)
            # Reuse the same independent random draw across the three intervention arms.
            rng = np.random.default_rng(stable_seed(scene, seed, env.t, "target-token"))
            choice = int(np.argmax(adjusted + rng.gumbel(size=K)))
            stats["selected_rank_total"] += choice + 1
            stats["changed_steps"] += int(tokens[choice] != result["agent_next_action"][target])
            result["agent_next_action"][target] = int(tokens[choice])
            return result
        stats["unobserved_steps"] += 1
        return result

    behavior.predict = predict
    try:
        yield stats
    finally:
        behavior.predict = original
        hook.remove()


def sustained(values, band):
    run = 0
    for x in values:
        run = run + 1 if x is not None and band[0] <= x <= band[1] else 0
        if run >= SUSTAIN_STEPS:
            return True
    return False


def run_case(env, planner, index, case, seed, mode):
    target = case["target"]
    reproduce.setup_torch(stable_seed(case["scene"], seed))
    torch.set_float32_matmul_precision("highest")
    obs = env.reset(index)
    planner.reset(obs)
    route = Route(env.scenario_dict["route"])
    values = []
    corridor_violations = 0
    other_collision = False
    start = time.monotonic()
    with torch.no_grad(), intervention(env, target, mode, case["scene"], seed) as stats:
        for step in range(STEPS):
            step_seed = stable_seed(case["scene"], seed, step, "closed-loop")
            np.random.seed(step_seed)
            torch.manual_seed(step_seed)
            obs, terminal, info = env.step(planner.act(obs))
            actors = env.data_dict["agent"][-1]
            actor = actors[target]
            gap, speed, distance, same, _ = route.relation(env.ego_state, actors)
            visible = bool(env.agent_active[target]) and not env.left_scene[target] and actor[7] == 1
            vehicles = env.data_dict["agent_type"][0][:, 1] == 1
            front = np.flatnonzero(env.agent_active & ~env.left_scene & vehicles & same & (gap > 0))
            nearest_lead = len(front) and int(front[gap[front].argmin()]) == target
            values.append(float(gap[target] / speed) if visible and nearest_lead and speed >= 2 else None)
            corridor_violations += int(visible and distance[target] > 2.5)
            if visible and not other_collision:
                mask = env.agent_active.copy()
                mask[target] = False
                if mask.any():
                    other_collision = bool(ego_collided(actor, actors[mask]))
            if terminal:
                break
    valid = not (info["collision"] or info["off_route"] or corridor_violations or other_collision)
    return {**case, "seed": seed, "arm": mode, "steps": len(values),
            "ego_collision": bool(info["collision"]), "ego_off_route": bool(info["off_route"]),
            "target_background_collision": other_collision, "target_corridor_violation_steps": corridor_violations,
            "near_raw": sustained(values, NEAR_BAND), "wide_raw": sustained(values, WIDE_BAND),
            "near_valid": valid and sustained(values, NEAR_BAND), "wide_valid": valid and sustained(values, WIDE_BAND),
            "mean_headway_s": float(np.mean([x for x in values if x is not None])) if any(x is not None for x in values) else None,
            "progress_m": float(info["progress"]), "headway_trace_s": values,
            "wall_s": time.monotonic() - start, **stats}


def verify_geometry():
    line = Route([[0, 0], [0, 0], [0, 20], [20, 20]])
    s, d, _ = line.project([[0, 5], [5, 21]])
    np.testing.assert_allclose(s, [5, 25])
    np.testing.assert_allclose(d, [0, 1])
    assert sustained([1.1] * 5, NEAR_BAND)
    assert not sustained([1.1] * 4 + [None] + [1.1] * 4, NEAR_BAND)
    ego = np.array([0, 0, 0, 8, np.pi/2, 4, 2, 1])
    lead = np.array([0, 14, 0, 8, np.pi/2, 4, 2, 1])
    gap, speed, _, same, _ = line.relation(ego, lead[None])
    assert gap[0] == 10 and speed == 8 and same[0]
    straight = Route([[0, 0], [0, 60]])
    front = np.array([0, 19, 0, 8, np.pi/2, 4, 2, 1])
    futures = np.repeat(front[None], 3, axis=0)
    futures[:, 1] = [19.7, 19.9, 19.7]
    futures[:, 3] = [7, 9, 7]
    futures[2, 0] = 5
    near, eligible, _ = score_candidates(straight, front, ego, futures, "route_near")
    wide, eligible_wide, _ = score_candidates(straight, front, ego, futures, "route_wide")
    np.testing.assert_array_equal(eligible, [True, True, False])
    np.testing.assert_array_equal(eligible_wide, eligible)
    assert near[0] > near[1] and wide[0] < wide[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    verify_geometry()
    root = ROOT / "metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles"
    cases, eligible = select_scenes(root, args.scenes)
    if not cases:
        raise RuntimeError("No eligible following scenes")
    if args.inspect:
        print(json.dumps(cases, indent=2))
        return
    protocol = {"cases": cases, "eligible": eligible, "seeds": args.seeds, "arms": ARMS,
                "steps": STEPS, "dt": DT, "top_k": K, "bands_s": {"near": NEAR_BAND, "wide": WIDE_BAND},
                "persistence_steps": SUSTAIN_STEPS, "ego": "official IDM", "traffic": "CtRL-Sim",
                "control": "one fixed lead vehicle only"}
    # Round-trip tuples first for a stable resume comparison.
    protocol = json.loads(json.dumps(protocol))
    path = HERE / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing run used a different protocol")
    save("protocol.json", protocol)
    results = HERE / "rollouts.json"
    rows = json.loads(results.read_text(encoding="utf-8")) if results.exists() else []
    done = {(r["scene"], r["seed"], r["arm"]) for r in rows}
    reproduce.setup_torch()
    torch.set_float32_matmul_precision("highest")
    cfg = reproduce.config(["sim.policy=idm", "sim.verbose=False", f"sim.steps={STEPS}"])
    env = Simulator(cfg)
    env.test_files = sorted(p.as_posix() for p in root.glob("*.pkl"))
    indices = {Path(p).name: i for i, p in enumerate(env.test_files)}
    planner = IDMPolicy(cfg, env)
    for case in cases:
        for seed in args.seeds:
            for mode in ARMS:
                key = (case["scene"], seed, mode)
                if key in done:
                    continue
                row = run_case(env, planner, indices[case["scene"]], case, seed, mode)
                rows.append(row)
                save("rollouts.json", rows)
                print(json.dumps({k: v for k, v in row.items() if k != "headway_trace_s"}), flush=True)
    assert len(rows) == len(cases) * len(args.seeds) * len(ARMS)
    print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
