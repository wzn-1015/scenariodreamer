"""Audit only historical, explicitly allowlisted development inputs before rollouts."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import pickle
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MERGE = ROOT / "experiments/merge_event_control"
HEADWAY = ROOT / "experiments/route_headway_pilot"
GENERATED = ROOT / "metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles"
sys.path.insert(0, str(HEADWAY))
from run import Route


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def load_snapshot(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def snapshot_key(data):
    agents = np.asarray(data["agents"][:, 0], dtype="<f8")
    active = agents[:, 7] == 1
    sorted_actors = sorted(tuple(row) for row in np.round(agents[:-1][active[:-1]], 4))
    lanes = sorted(np.round(np.asarray(lane, dtype="<f8"), 4).tobytes() for lane in data["lanes"])
    h = hashlib.sha256(np.round(agents[-1], 4).tobytes())
    h.update(np.asarray(sorted_actors, dtype="<f8").tobytes())
    for lane in lanes:
        h.update(lane)
    return h.hexdigest()


def add(rows, manifest, maps, dataset, event, hook):
    for case in read(manifest)[hook]:
        name = case["scene"]
        if Path(name).name != name or not name.endswith(".pkl"):
            raise ValueError("Unexpected developmental scene filename")
        path = maps / name
        if not path.is_file():
            continue
        data = load_snapshot(path)
        target = case["target"] if event == "E1" else case["candidate_vehicles"][0]["actor_index"]
        states = data["agents"][:, 0]
        actor, ego = states[target], states[-1]
        route = Route(data["route"])
        station, lateral, tangent = route.project(np.stack((ego[:2], actor[:2])))
        speed = np.linalg.norm(np.stack((ego[2:4], actor[2:4])), axis=1)
        heading_delta = abs(float(np.angle(np.exp(1j*(actor[4]-ego[4])))))
        criteria = bool(np.all(np.isfinite(np.stack((actor,ego)))) and actor[7] == 1 and ego[7] == 1)
        if event == "E1":
            criteria &= bool(case["initial_gap_m"] > 0 and actor[7] == 1 and heading_delta <= np.pi/6)
        elif event == "E2":
            criteria &= bool(2.5 <= lateral[1] <= 5.8 and abs(station[1]-station[0]) <= 30
                             and heading_delta <= np.pi/6 and min(speed) >= 2
                             and case["candidate_vehicles"][0]["actor_lane"] != data["route_lane_indices"][0])
        else:
            point = np.asarray(case["crossing_xy"])
            distances = np.linalg.norm(np.stack((ego[:2], actor[:2])) - point, axis=1)
            eta = distances / np.maximum(speed, 1e-9)
            criteria &= bool(min(speed) >= 2 and heading_delta >= np.pi/6 and max(distances) <= 30
                             and max(eta) <= 6 and abs(eta[0]-eta[1]) <= 3)
        source = str(case.get("source", Path(name).stem))
        raw_ids = data.get("track_ids")
        if raw_ids is not None:
            raw_ids = [str(i) for i in raw_ids]
        identity = data.get("scenario_id")
        rows.append({"source_key": dataset + ":" + source, "dataset": dataset, "source": source,
                     "canonical_scenario_id": str(identity) if identity is not None else None,
                     "raw_protobuf_sha256": None, "cached_snapshot_sha256":sha(path),
                     "semantic_snapshot_sha256":snapshot_key(data),
                     "initial_timestamp_ms":case.get("timestamp_ms"), "cache_initial_frame":0,
                     "raw_track_ids":raw_ids, "pair_observed_track_ids":case.get("observed_track_ids"),
                     "active_vehicle_snapshot_slots":[int(i) for i in np.flatnonzero((data["agent_types"][:,1]==1)&(states[:,7]==1))],
                     "target_index":int(target), "event":event, "eligible":bool(criteria),
                     "initial_target_offset_m":float(lateral[1]),
                     "initial_longitudinal_center_gap_m":float(station[1]-station[0]),
                     "initial_pair_heading_delta_rad":heading_delta, "initial_speeds_mps":speed.tolist(),
                     "scene":name, "snapshot":path.relative_to(ROOT).as_posix(),
                     "historical_manifest":manifest.relative_to(ROOT).as_posix(), "case":case})


def main():
    rows = []
    add(rows, HEADWAY / "protocol.json", GENERATED, "scenario_dreamer", "E1", "cases")
    for group in ("waymo_test","waymo_prospective","waymo_validation_motion"):
        base = MERGE / group
        add(rows, base / "cohort_testing.json", base / "maps", "womd", "E2", "scenes")
    taper = MERGE / "interaction_taper_35m"
    add(rows, taper / "cohort_testing.json", taper / "maps", "interaction", "E2", "scenes")
    base = MERGE / "interaction_crossing_rollouts/development"
    add(rows, base / "cohort_testing.json", base / "maps", "interaction", "E3", "scenes")
    eligible = []
    seen_sources, seen_content = set(), set()
    for row in sorted(rows, key=lambda r: (r["event"], hashlib.sha256(("dynamic_2718:"+r["source_key"]).encode()).digest(), r["snapshot"])):
        if not row["eligible"] or row["source_key"] in seen_sources or row["semantic_snapshot_sha256"] in seen_content:
            continue
        seen_sources.add(row["source_key"])
        seen_content.add(row["semantic_snapshot_sha256"])
        eligible.append(row)
    cases = [r for event in ("E1","E2","E3") for r in [x for x in eligible if x["event"]==event][:6]]
    topology = ROOT/"experiments/topology_relational_intervention/experiment_results/pre_edit_selection_v1/stage0_audit.json"
    old_static = read(topology)
    av2 = ROOT/"projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/scenes"
    history = {
        "prior_500":read(ROOT/"experiments/road_prior_geometry/static_seed0/reference_manifest.json"),
        "static_64_links":old_static["historical_sources"],
        "selection_jacobian":read(ROOT/"experiments/selective_counterfactual_response/diagnostic/inputs.json")["scene_ids"],
        "av2_windows":[p.stem for p in sorted(av2.glob("*.json"))],
        "historical_dynamic_manifests":sorted(set(r["historical_manifest"] for r in rows)),
    }
    womd = {r["scene"] for r in cases if r["dataset"]=="womd"}
    payload = {"workspace":"exploratory previously used development only",
               "protected_source_reads":0, "new_independent_sources_verified":0,
               "eligible_before_cap":dict(Counter(r["event"] for r in eligible)),
               "sources_selected":dict(Counter(r["event"] for r in cases)),
               "womd_bare_reference_intersection":sorted(womd & set(history["prior_500"])),
               "cases":cases, "screened":rows, "historical":history}
    path = HERE/"audit/pilot_lineage_v2.json"
    if path.exists() and read(path) != payload:
        raise RuntimeError("Frozen provenance changed. Do not overwrite.")
    if not path.exists():
        save(path,payload)
    print("screened",Counter(r["event"] for r in rows),"eligible",payload["eligible_before_cap"],"pilot",payload["sources_selected"])


if __name__ == "__main__":
    main()
