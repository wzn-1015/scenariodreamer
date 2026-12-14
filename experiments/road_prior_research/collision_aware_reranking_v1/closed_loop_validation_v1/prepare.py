"""Audit frozen pools and adapt WOMD maps and decoded actors for native simulation."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ARCHIVE), str(ROOT)]
from rerank import get_metrics, pick
from trace import ACQUISITION, load, save
from map_adapter import Frame, choose_reference, original_map, read_scenario, snapshot, vehicle_lanes, wrapped
from utils.lane_graph_helpers import resample_polyline
sys.path.insert(0, str(ROOT / "experiments" / "route_headway_pilot"))
from run import choose_target

NAMES = {"M0": "C0", "M1": "C1", "M2": "D", "M3": "C3", "M4": "B", "M5": "C4"}
DT = .1
STEPS = 80


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def map_input(row):
    source = read_scenario(row)
    lanes, _ = original_map(source)
    frame_index = source["current_time_index"]
    _, ego = snapshot(source, frame_index)
    frame = Frame(np.array(ego["world"]), np.pi / 2 - ego["yaw"])
    relevant = vehicle_lanes(lanes)
    ref = choose_reference(ego, lanes)
    if ref is None:
        raise ValueError("No original SDC reference lane")
    root = ref[0]
    segment = relevant[root].points
    projected = relevant[root].project(ego["world"])
    start = projected[-2]
    _, loc = min((float(np.linalg.norm((a + np.clip((start - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1) * (b - a)) - start)), i)
                 for i, (a, b) in enumerate(zip(segment, segment[1:])))
    route_pieces = [np.vstack((start, segment[loc+1:]))]
    path = [root]
    travelled = np.linalg.norm(np.diff(route_pieces[0], axis=0), axis=1).sum()
    while travelled < 200:
        prev = relevant[path[-1]]
        joints = []
        for key in prev.data.get("exit_lanes", []):
            if key in path or key not in relevant:
                continue
            following = relevant[key]
            gap = float(np.linalg.norm(prev.points[-1] - following.points[0]))
            yaw_change = abs(wrapped(np.arctan2(*following.tangents[0][::-1]) - np.arctan2(*prev.tangents[-1][::-1])))
            if gap <= 1.5 and yaw_change <= np.pi/3:
                joints.append((yaw_change, gap, key))
        if not joints:
            break
        _, gap, key = min(joints)
        path.append(key)
        route_pieces.append(relevant[key].points)
        travelled += gap + relevant[key].stations[-1]

    # Keep every original source lane; only its representation changes to a
    # fixed-size polyline as required by the native policy/observation interface.
    keys = sorted(relevant)
    index = {k: i for i, k in enumerate(keys)}
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(range(len(index)))
    for k, lane in relevant.items():
        nx_graph.add_edges_from((index[k], index[j]) for j in lane.data.get("exit_lanes", []) if j in index)
    route_raw = np.concatenate(route_pieces)
    keep = np.r_[True, np.linalg.norm(np.diff(route_raw, axis=0), axis=1) > 1e-8]
    route_raw = route_raw[keep]
    if len(route_raw) < 2:
        raise ValueError("Degenerate route after projection")
    route = resample_polyline(frame.forward(route_raw), num_points=1000)
    polylines = np.array([resample_polyline(frame.forward(relevant[k].points), num_points=50) for k in keys])
    crop = np.any(np.max(np.abs(polylines), axis=2) < 32., axis=1)
    lens = np.linalg.norm(np.diff(route, axis=0),axis=1)
    curvature = []
    for k, inside in zip(keys, crop):
        if inside:
            ln = relevant[k]
            tangents = np.unwrap(np.arctan2(ln.tangents[:, 1], ln.tangents[:, 0]))
            curvature.extend(np.abs(np.diff(tangents)).tolist())
    geom = {"route": route, "lanes": polylines, "lane_graph": nx_graph,
            "route_lane_indices": [index[x] for x in path], "num_lanes": len(keys)}
    return geom, source, lanes, frame, {"reference_lane": root, "original_route_lane_ids": path,
            "route_length_m": float(lens.sum()), "local_lane_count": int(crop.sum()),
            "local_branching_count": sum(nx_graph.out_degree(i) > 1 for i in np.flatnonzero(crop)),
            "curvature_turn_p90_rad": float(np.quantile(curvature, .9)) if curvature else 0.}


def snapshot_input(candidate, geom, frame):
    a = np.asarray(candidate["all_native_agent_states"], dtype=float)
    categories = np.asarray(candidate["classes"])
    if len(a) < 2 or categories[0] != 0 or not np.isfinite(a).all() or (a[:, 5:7] <= 0).any():
        raise ValueError("Invalid candidate role, dimensions or numerics")
    # The archive decoded these channels in their native float32 dtype.
    yaw = np.arctan2(a[:, 4].astype(np.float32), a[:, 3].astype(np.float32)).astype(float)
    xy = a[:, :2]
    physical = np.column_stack((xy, a[:, 2] * np.cos(yaw), a[:, 2] * np.sin(yaw), yaw, a[:, 5:], np.ones(len(a))))
    recon_err = 0.
    # Archive vehicle IDs are original decoder rows, before the ego-last permutation.
    for r in candidate["metrics"]["rows"]:
        j = r["id"]
        recon_err = max(recon_err, float(np.max(np.abs(frame.inverse(xy[j]) - r["world"]))))
        if max(abs(wrapped(yaw[j] - frame.angle - r["yaw"])), abs(a[j, 2] - r["speed"]),
               abs(a[j, 5] - r["length"]), abs(a[j, 6] - r["width"])) > 1e-9:
            raise ValueError("Restored vehicle is inconsistent with frozen cache")
    if recon_err > 1e-8:
        raise ValueError("Inverse coordinate mismatch")
    native = {**geom, "agents": np.roll(physical, -1, axis=0)[:, None],
              "agent_types": np.roll(np.eye(5)[categories+1], -1, axis=0), "num_agents": len(a)}
    return native, recon_err, np.r_[np.arange(1, len(a)), 0].tolist()


def audit():
    old_spec = load(ARCHIVE / "EXPERIMENT_PROTOCOL.json")
    result = load(ARCHIVE / "summary.json")
    old_records = {r["scenario_id"]: r for r in result["results_by_window"]}
    records = load(ACQUISITION / "RECORD_MANIFEST.json")["records"]
    by_part = Counter()
    all_cases = []
    rankings = []
    for w in old_spec["selection"]["selected"]:
        sid = w["scenario_id"]
        geo, source, lanes, frame, road = map_input(records[w["ordinal"]])
        assert source["scenario_id"] == sid and source["current_time_index"] == w["frame"]
        original = ARCHIVE / "candidate_cache" / sid
        fingerprints = set()
        target_n = eligible_pairs = 0
        for seed, old in zip(old_spec["seeds"], old_records[sid]["choices"]):
            p = original / f"{seed}.json"
            raw = load(p)
            assert [item["index"] for item in raw["candidates"]] == list(range(4))
            fingerprints.add(raw["condition_sha256"])
            stats = [get_metrics(q["metrics"]) for q in raw["candidates"]]
            choices, available = pick(sid, seed, stats, result["weight"])
            assert old["seed"] == seed and choices == old["indices"] and old["boundary_scoring_available"] == available
            by_part[w["partition"]] += 1
            stamps = []
            for q, score in zip(raw["candidates"], stats):
                sim, err, ids = snapshot_input(q, geo, frame)
                target = choose_target(sim)
                if target:
                    target["decoder_token_id"] = ids[target["target"]]
                    target_n += 1
                eligible_pairs += score["danger"]
                stamp = sha256(json.dumps([q["all_native_agent_states"], q["classes"], q["decoded_lane_points"]],
                                           separators=(",", ":")).encode()).hexdigest()
                stamps.append({"id": q["index"], "sha256": stamp, "xy_error_m": err, "e1_target": target,
                               "candidate_native_row_count": sim["num_agents"],
                               "score": {"intersection_area_m2": score["total_area"], "minimum_gap_m": score["gap"],
                                         "boundary_intrusion_m": score["boundary_score"], "boundary_support": score["boundary_support"],
                                         "collision": bool(score["collision"]), "static_danger": bool(score["danger"])}})
            ranking = {}
            for m, key in NAMES.items():
                ranking[m] = {"chosen_id": choices[key]}
            ranking["deterministic_rank_orders"] = {
                "M0": [0, 1, 2, 3], "M1": None,
                "M2": sorted(range(4), key=lambda k: (-(stats[k]["gap"] if stats[k]["gap"] is not None else -1), k)),
                "M3": sorted(range(4), key=lambda k: (stats[k]["collision"], stats[k]["total_area"], k)),
                "M4": sorted(range(4), key=lambda k: (stats[k]["boundary_score"], k)) if available else [0,1,2,3],
                "M5": sorted(range(4), key=lambda k: (stats[k]["collision"], stats[k]["total_area"] +
                                 result["weight"]*stats[k]["boundary_score"], k)) if available else
                                 sorted(range(4), key=lambda k: (stats[k]["collision"], stats[k]["total_area"], k))}
            assert all(ranks is None or ranks[0] == ranking[m]["chosen_id"] for m,ranks in ranking["deterministic_rank_orders"].items())
            rankings.append({"scenario_id": sid, "seed": seed, "partition": w["partition"], "pool_sha256": sha(p),
                             "condition_sha256": raw["condition_sha256"], "candidates": stamps, "methods": ranking,
                             "boundary_comparable": available})
        assert len(fingerprints) == 1
        all_cases.append({**w, **road, "e1_assignments": target_n, "static_danger_candidates": int(eligible_pairs)})
        print("audited", w["ordinal"], w["partition"], round(road["route_length_m"],1), target_n, flush=True)
    tune = [w for w in all_cases if w["partition"] == "tuning"]
    feats = ["local_lane_count", "local_branching_count", "curvature_turn_p90_rad", "static_danger_candidates"]
    ranked = rankdata([[*[w[k] for k in feats], w["features"][0]] for w in tune], axis=0) / len(tune)
    chosen = [int(np.argmin(np.linalg.norm(ranked - .5, axis=1)))]
    while len(chosen)<8:
        distance = np.linalg.norm(ranked[:,None]-ranked[chosen][None], axis=2).min(axis=1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    assert by_part == {"tuning": 48, "development_evaluation": 144}
    save(HERE / "logs" / "history_and_admission.json", {"pools": dict(by_part), "original_candidate_count": 768,
          "source_artifact_hashes": {name: sha(ARCHIVE / name) for name in ("EXPERIMENT_PROTOCOL.json", "summary.json", "paired_bootstrap.json", "completion.json")},
          "weights": result["weight"], "static_danger_pool_coverage": result["static_danger_pool_coverage"],
          "M5_static_danger_retention": result["methods"]["C4"]["static_danger_retention"],
          "original_target_assignments_present": False, "selected_pools": rankings, "scenes": all_cases})
    save(HERE / "EXPERIMENT_PROTOCOL.json", {
        "status": "frozen_before_rollout", "simulator": "native Simulator scenario_dreamer, VectorizedIDM and original +10 CtRL-Sim",
        "sim_configuration_reference": "research_dynamic/EXPERIMENT_PROTOCOL.json",
        "dt_s": DT, "max_steps": STEPS, "seeds": old_spec["seeds"], "smoke": [tune[i]["scenario_id"] for i in chosen],
        "smoke_design": "Only prior tuning. Central case then rank maximin across map structure, curve, vehicle count, and existing static interaction count.",
        "evaluation": [w["scenario_id"] for w in all_cases if w["partition"] == "development_evaluation"],
        "expected_smoke_simulations":96, "expected_evaluation_simulations":576, "M5_weight":result["weight"],
        "route": "Original SDC current lane and deterministic smallest-turn official successor sequence. Start at original SDC projection, exact same original map and route per window. No observed future to simulator.",
        "e1": "Reuse route_headway_pilot choose_target and research_dynamic E1 brake/response event. Assignment frozen per candidate from t0 only. No rule to assign E2/E3 without conflict path/point or cut-in plan. Unassigned target outcomes NA; target-free all-pool selection yield separately.",
        "thresholds": load(ROOT/"research_dynamic"/"EXPERIMENT_PROTOCOL.json")["thresholds"],
        "drac_report_threshold_mps2":3., "static_geometry_overlap_area_m2":1e-4,
        "stats": {"window_bootstrap_n":4000,"seed":261219,"holm":"five paired M5 comparisons per endpoint"},
        "smoke_stop": "stop immediately on snapshot/mapping, state numerics, or simulator error; archive partial trajectory.",
        "original_weights_or_model_changed":False, "candidate_generation":False})


if __name__ == "__main__":
    audit()
