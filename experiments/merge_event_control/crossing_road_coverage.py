"""Compare target footprint coverage by mapped road polygons on shared prefixes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import shapely

from av2_motion_fidelity import CACHE
from collision_evaluation import write_json
from crossing_recorded_route_audit import contiguous, observed_pair
from motion_compare import observed_prefix, trajectory_directory
from prepare_interaction_tapers import load_lanes
from reference_motion_audit import shard_ci


MIN_FRAMES = 11
MAX_FRAMES = 25
CORNERS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])


def coverage(road, track):
    heading = np.column_stack((np.cos(track[:, 4]), np.sin(track[:, 4])))
    lateral = np.column_stack((-heading[:, 1], heading[:, 0]))
    offsets = CORNERS[None] * track[:, None, 5:7] / 2
    points = (track[:, None, :2] + offsets[..., :1] * heading[:, None]
              + offsets[..., 1:] * lateral[:, None])
    footprint = shapely.polygons(points)
    area = shapely.area(footprint)
    if (area <= 0).any():
        raise ValueError("Target footprint has zero area")
    return np.clip(shapely.area(shapely.intersection(road, footprint)) / area, 0, 1)


def recorded_track(source, case, frames, ego=False):
    tracks = pd.read_csv(source / "recorded_trackfiles" / case["site"] / case["recording"])
    role = 0 if ego else 1
    target = tracks.loc[tracks["track_id"].eq(int(case["observed_track_ids"][role]))].set_index("timestamp_ms")
    start = case["timestamp_ms"] if ego else case.get("target_timestamp_ms", case["timestamp_ms"])
    ticks = start + 100 * np.arange(frames)
    columns = ["x", "y", "vx", "vy", "psi_rad", "length", "width"]
    return contiguous(target.reindex(ticks)[columns].to_numpy(dtype=float))


def av2_road(case):
    scene = Path(case["scene"]).stem
    path = CACHE.with_name(f"forecast_{case['dataset']}") / scene / f"log_map_archive_{scene}.json"
    drivable = json.loads(path.read_text(encoding="utf-8"))["drivable_areas"]
    polygons = [shapely.Polygon([(vertex["x"], vertex["y"]) for vertex in region["area_boundary"]])
                for region in drivable.values()]
    road = shapely.union_all(shapely.make_valid(polygons))
    if road.is_empty or road.area <= 0:
        raise ValueError(f"Missing drivable polygon area for {scene}")
    return road


def av2_recorded_track(cohort, case, frames, ego):
    tracks = observed_pair(case, None, frames=frames)
    real = contiguous(tracks[0 if ego else 1])
    if not len(real):
        raise ValueError(f"Missing recorded geometry for {case['scene']}")
    index = case["source_ego_index"] if ego else case["candidate_vehicles"][0]["actor_index"]
    with (cohort / "maps" / case["scene"]).open("rb") as handle:
        size = pickle.load(handle)["agents"][index, 0, 5:7]
    return np.column_stack((real, np.broadcast_to(size, (len(real), 2))))


def run(cohort, round_dir, source, ego=False, max_frames=MAX_FRAMES):
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    trajectories = trajectory_directory(cohort, plan)
    refs, candidate = plan["arms"][:-1], plan["arms"][-1]
    roads, rows = {}, []
    for case in manifest["scenes"]:
        site = case["site"]
        if source is None:
            road = av2_road(case)
            real = av2_recorded_track(cohort, case, max_frames, ego)
        else:
            if site not in roads:
                _, _, _, boundaries = load_lanes(source / "maps" / f"{site}.osm", include_boundaries=True)
                polygons = [shapely.Polygon(boundary) for boundary in boundaries.values()]
                roads[site] = shapely.union_all(shapely.make_valid(polygons))
            road = roads[site]
            real = recorded_track(source, case, max_frames, ego)
        real_coverage = coverage(road, real)
        actor = case["candidate_vehicles"][0]["actor_index"]
        name = Path(case["scene"]).stem
        for seed in plan["seeds"]:
            forecasts = {}
            for arm in plan["arms"]:
                with np.load(trajectories / f"{name}_{seed}_{arm}.npz") as record:
                    safe_prefix = observed_prefix(record, actor)[:max_frames]
                    track = record["ego"] if ego else record["actors"][:, actor]
                    np.testing.assert_allclose(track[0, :7], real[0], atol=1e-4, rtol=0)
                    forecasts[arm] = coverage(road, track[:len(safe_prefix)])
            for ref in refs:
                frames = min(len(real_coverage), len(forecasts[ref]), len(forecasts[candidate]))
                if frames < MIN_FRAMES:
                    continue
                tracks = np.stack([real_coverage[:frames], forecasts[ref][:frames], forecasts[candidate][:frames]])
                rows.append({"scene": case["scene"], "site": site, "source": case["source"], "seed": seed,
                             "reference": ref, "frames": frames,
                             "mean_uncovered_fraction": (1 - tracks.mean(axis=1)).tolist(),
                             "ever_more_than_5pct_uncovered": (tracks.min(axis=1) < 0.95).tolist()})
    summary = {}
    for ref in refs:
        paired = [row for row in rows if row["reference"] == ref]
        by_source = defaultdict(list)
        for row in paired:
            real, before, after = row["mean_uncovered_fraction"]
            flags = row["ever_more_than_5pct_uncovered"]
            by_source[row["source"]].append([after - before, abs(after - real) - abs(before - real),
                                             int(flags[2]) - int(flags[1])])
        values = 100 * np.array([np.mean(group, axis=0) for group in by_source.values()])
        measures = ("mean_uncovered_pp", "absolute_error_vs_recorded_pp", "ever_uncovered_pp")
        if not len(values):
            summary[ref] = {"pairs": 0}
            continue
        summary[ref] = {"pairs": len(paired), "recordings": len(values),
                        "ever_uncovered_counts_real_reference_candidate": np.sum(
                            [row["ever_more_than_5pct_uncovered"] for row in paired], axis=0).tolist(),
                        "paired_effects": {name: {"delta_pp": delta, "ci95_pp": ci}
                                           for name, delta, ci in zip(measures, values.mean(axis=0).tolist(),
                                                                       shard_ci(values, list(by_source), statistic=np.mean))}}
    suffix = "_ego" if ego else ""
    if max_frames != MAX_FRAMES:
        suffix += f"_{max_frames - 1}steps"
    filename = f"road_footprint_coverage{suffix}.json"
    write_json(round_dir / filename, {"candidate": candidate, "role": "ego" if ego else "target",
                                     "max_duration_s": (max_frames - 1) / 10,
                                     "map_source": "AV2 drivable areas" if source is None else "INTERACTION lane polygons",
                                     "size_source": "fixed in all streams" if source is None else "recorded",
                                     "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="INTERACTION data directory, or use AV2 caches when omitted")
    parser.add_argument("--ego", action="store_true")
    parser.add_argument("--horizon-steps", type=int, default=MAX_FRAMES - 1)
    args = parser.parse_args()
    if args.horizon_steps < MIN_FRAMES - 1:
        parser.error("The horizon must allow a full comparison window")
    run(args.cohort, args.round, args.source, args.ego, max_frames=args.horizon_steps + 1)
