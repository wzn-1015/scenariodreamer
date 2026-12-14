"""Audit all fixed groups before making exactly one inference selection."""

from collections import Counter
import json

import numpy as np

from map_adapter import (ACQUISITION, HERE, Frame, choose_reference, evaluate,
                         original_map, read_scenario, snapshot)


def save(name, value):
    with (HERE / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def geometry_only(row):
    keys = ("id", "ego", "lane_id", "reference_frame_xy", "reference_lane_frenet",
            "nearest_neighbor_m", "boundary_status", "g0", "g1", "g2")
    return {key: row[key] for key in keys if key in row}


def main():
    audit = json.loads((ACQUISITION / "RECORD_MANIFEST.json").read_text(encoding="utf-8"))
    assert audit["parsed"] == 128 and audit["parse_errors"] == 0
    groups = {key: [] for key in "ABC"}
    entries, selected, coverage = [], None, Counter()
    for row in audit["records"]:
        assert row["parent_log_id"] is None and row["passes_duplicate_window_check"]
        scene = read_scenario(row)
        lanes, _ = original_map(scene)
        full_lanes = sorted(k for k, lane in lanes.items() if lane.coverage().all())
        has_local = any(lane.coverage().any() for lane in lanes.values())
        assert bool(has_local) == bool(row["lanes_with_typed_shared_bilateral_span"])
        assert len(lanes) == row["usable_lanes"]
        idx = scene["current_time_index"]
        actors, ego = snapshot(scene, idx)
        frame = Frame(np.array(ego["world"]), np.pi / 2 - ego["yaw"])
        real = [a for a in actors if a["type"] == 1 and np.all(np.abs(frame.forward(a["world"])) < 32)]
        ref = choose_reference(ego, lanes)
        measurements = evaluate(real, lanes, frame, 32, ref)
        eligible = [a for a in measurements if a["g1"] is not None]
        coverage.update(a["boundary_status"] for a in measurements)
        entry = {
            "scenario_id": row["scenario_id"], "record_index": row["record_index"],
            "record_sha256": row["raw_sha256"], "map_geometry_sha256": row["map_geometry_sha256"],
            "trajectory_sha256": row["trajectory_sha256"], "parent_log_id": None,
            "frame_index": idx, "time_s": scene["timestamps_seconds"][idx],
            "reference_lane_id": ref[0] if ref is not None else None,
            "reference_lane_distance_m": ref[3] if ref is not None else None,
            "reference_frame": {"origin": ref[1].center.tolist(), "rotation_rad": ref[1].angle,
                                "chainage_origin_m": ref[2]} if ref is not None else None,
            "full_boundary_lane_ids": full_lanes,
            "real_vehicles_in_crop": len(real), "real_vehicles_supported": len(eligible),
            "real_vehicles": [geometry_only(a) for a in measurements],
        }
        entries.append(entry)
        if full_lanes:
            groups["A"].append(row["scenario_id"])
        if has_local:
            groups["B"].append(row["scenario_id"])
        if row["map_and_vehicle_tracks_complete"]:
            groups["C"].append(row["scenario_id"])
        ego_metric = next(a for a in measurements if a["ego"])
        if (selected is None and ref is not None and ref[0] in full_lanes and ref[3] <= 2.0
                and ego_metric["lane_id"] == ref[0] and ego_metric["g1"] is not None and len(eligible) >= 2):
            selected = {k: v for k, v in entry.items() if k != "real_vehicles"}
        if (row["record_index"] + 1) % 32 == 0:
            print(f"Geometry audited {row['record_index'] + 1}/128", flush=True)
    assert [len(groups[k]) for k in "ABC"] == [125, 127, 128]
    group_a, group_b, group_c = [set(groups[k]) for k in "ABC"]
    assert group_a <= group_b <= group_c
    assert selected is not None
    save("candidate_geometry.json", {"coverage": dict(coverage), "records": entries})
    save("SCENE_SELECTION.json", {
        "source": "WOMD Motion v1.1.0 validation shard 00003",
        "framed_crc_verified": 275, "previously_decoded": 128, "outside_cohort_not_decoded": 147,
        "groups": groups,
        "A_intersect_B_intersect_C": groups["A"],
        "B_minus_A": sorted(group_b - group_a), "C_minus_B": sorted(group_c - group_b),
        "identity_scope": "Scenario windows; parent logs unknown",
        "rule": "First ordinal in A with compatible SDC reference lane (within 2 m), SDC on supported two-sided footprint span, at least 2 supported real vehicles. No generation before selection.",
        "seed": 261213,
        "selected": selected,
    })
    print(json.dumps({"group_counts": {k: len(v) for k, v in groups.items()},
                      "selected": selected, "coverage": coverage}, indent=2))


if __name__ == "__main__":
    main()
