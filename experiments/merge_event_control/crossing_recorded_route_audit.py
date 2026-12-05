"""Check frozen corridor geometry against the observed vehicle pair."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, ORIGIN, STATE_COLUMNS
from collision_evaluation import write_json
from geometry import CORRIDOR, GATE_OFFSET, make_merge


def observed_pair(case, source, frames):
    if source is None:
        scene = Path(case["scene"]).stem
        folder = CACHE.with_name(f"forecast_{case['dataset']}") / scene
        data = pd.read_parquet(folder / f"scenario_{scene}.parquet")
        return [data.loc[data["track_id"].eq(track)].set_index("timestep")[STATE_COLUMNS].reindex(
            case.get("origin", ORIGIN) + np.arange(frames)).to_numpy(dtype=float)
            for track in case["observed_track_ids"]]
    data = pd.read_csv(source / "recorded_trackfiles" / case["site"] / case["recording"])
    ticks = [case["timestamp_ms"], case.get("target_timestamp_ms", case["timestamp_ms"])]
    columns = ["x", "y", "vx", "vy", "psi_rad"]
    return [data.loc[data["track_id"].astype(str).eq(str(track))].set_index("timestamp_ms")[columns].reindex(
        tick + 100 * np.arange(frames)).to_numpy(dtype=float)
        for track, tick in zip(case["observed_track_ids"], ticks, strict=True)]


def measure(path, track, center):
    station, offset, heading = path.project(track)
    physical_station = station + GATE_OFFSET
    departures = np.flatnonzero((offset > CORRIDOR) | (heading < 0.68))
    crossings = np.flatnonzero(physical_station >= 0)
    first_crossing = int(crossings[0]) if len(crossings) else None
    first_departure = int(departures[0]) if len(departures) else None
    approach_offset = offset[:first_crossing]
    approach_heading = heading[:first_crossing]
    near = np.flatnonzero(np.linalg.norm(track[:, :2] - center, axis=1) <= 2.5)
    return {"observed_frames": len(track), "first_near_crossing_frame": int(near[0]) if len(near) else None,
            "first_crossing_frame": first_crossing, "first_departure_frame": first_departure,
            "departure_before_crossing": first_departure is not None and (
                first_crossing is None or first_departure < first_crossing),
            "max_approach_offset_m": float(max(approach_offset, default=0)),
            "min_approach_heading_cosine": float(min(approach_heading, default=1)),
            "first_departure_offset_m": float(offset[first_departure]) if len(departures) else None,
            "first_departure_heading_cosine": float(heading[first_departure]) if len(departures) else None}


def summarize(rows):
    return {"pairs": len(rows), "both_crossed_within_window": sum(
                row["ego"]["first_crossing_frame"] is not None and row["target"]["first_crossing_frame"] is not None
                for row in rows),
            "at_least_one_departure": sum(any(row[actor]["first_departure_frame"] is not None
                                             for actor in ("ego", "target")) for row in rows),
            "at_least_one_approach_departure": sum(any(row[actor]["departure_before_crossing"]
                                                      for actor in ("ego", "target")) for row in rows),
            "target_approach_departures": sum(row["target"]["departure_before_crossing"] for row in rows),
            "approach_departures_by_offset_m": {str(width): sum(any(
                row[actor]["max_approach_offset_m"] > width or row[actor]["min_approach_heading_cosine"] < .68
                for actor in ("ego", "target")) for row in rows) for width in (1.5, 2.0, 2.5, 3.0)},
            "both_within_2_5m_of_crossing": sum(all(row[actor]["first_near_crossing_frame"] is not None
                                                    for actor in ("ego", "target")) for row in rows)}


def contiguous(track):
    missing = np.flatnonzero(~np.isfinite(track).all(axis=1))
    return track[:missing[0]] if len(missing) else track


def audit(cohort, source):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    sites = defaultdict(list)
    rows, longer = [], []
    for case in cases:
        ego, target = map(contiguous, observed_pair(case, source, frames=81))
        if min(len(ego), len(target)) < 25:
            raise ValueError(f"Missing 2.4-second recorded prefix for {case['scene']}")
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            data = pickle.load(handle)
        route = make_merge(data, case)
        np.testing.assert_allclose(data["agents"][case["source_ego_index"], 0, :5], ego[0], atol=1e-4, rtol=0)
        np.testing.assert_allclose(data["agents"][route.actor, 0, :5], target[0], atol=1e-4, rtol=0)
        ids = {"scene": case["scene"], "site": case["site"]}
        center = np.asarray(case["crossing_xy"], dtype=float)
        row = {**ids, "ego": measure(route.ego_path, ego[:25], center),
               "target": measure(route.actor_path, target[:25], center)}
        rows.append(row)
        sites[case["site"]].append(row)
        longer.append({**ids, "ego": measure(route.ego_path, ego, center),
                       "target": measure(route.actor_path, target, center)})
    return {"window_s": 2.4, "all": summarize(rows), "by_site": {site: summarize(group)
                                                              for site, group in sites.items()}, "rows": rows,
            "up_to_8s_contiguous_per_vehicle": {"all": summarize(longer), "rows": longer}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--interaction-source", type=Path)
    args = parser.parse_args()
    report = audit(args.cohort, args.interaction_source)
    write_json(args.cohort / "recorded_route_audit.json", report)
    print(json.dumps({"all": report["all"], "up_to_8s": report["up_to_8s_contiguous_per_vehicle"]["all"]}))
