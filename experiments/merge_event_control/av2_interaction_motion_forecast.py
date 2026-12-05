"""Compare serial motion histories with and without observed traffic context."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, DT, ORIGIN, OUTPUT, STATE_COLUMNS
from av2_short_motion_forecast import HORIZONS, arrays, fit, scene_average
from collision_evaluation import write_json
from motion_forecast_features import apply_motion_residual, constant_turn_endpoint, kinematic_features


def neighbor_features(track, states, local):
    neighbors = states.loc[states.index != track].to_numpy(dtype=float)
    current = states.loc[track].to_numpy(dtype=float)
    offsets = (neighbors[:, :2] - current[:2]) @ local
    relative_velocity = (neighbors[:, 2:4] - current[2:4]) @ local
    heading_delta = neighbors[:, 4] - current[4]
    distance = np.linalg.norm(offsets, axis=1)
    x, y = offsets.T
    near = distance <= 25
    same_heading = np.cos(heading_delta) >= 0.5
    sectors = (near & same_heading & (x > 0) & (np.abs(y) < 2.5),
               near & (y >= 2.5), near & (y <= -2.5), near & ~same_heading)
    context = []
    for sector in sectors:
        candidates = np.flatnonzero(sector)
        if not len(candidates):
            context.extend(np.zeros(7))
            continue
        index = candidates[np.argmin(distance[candidates])]
        context.extend([1.0, *offsets[index], *relative_velocity[index],
                        np.sin(heading_delta[index]), np.cos(heading_delta[index])])
    in_interaction = (distance <= 15).any()
    return np.array(context), in_interaction


def rows_for(cache, ids):
    rows = {n: [] for n in HORIZONS}
    subsets = {n: [] for n in HORIZONS}
    fields = ["track_id", "timestep", "object_type", "observed", *STATE_COLUMNS]
    for i, scene in enumerate(ids, 1):
        folder = cache / scene
        raw = pd.read_parquet(folder / f"scenario_{scene}.parquet", columns=fields)
        tracks = raw.loc[raw["object_type"].eq("vehicle")]
        present = tracks[tracks["timestep"].eq(ORIGIN) & tracks["observed"]].sort_values("track_id")
        states = present.set_index("track_id")[STATE_COLUMNS].dropna()
        for track, record in tracks[tracks["track_id"].isin(states.index)].groupby("track_id", sort=False):
            record = record.set_index("timestep")
            past = record.reindex(np.arange(ORIGIN - 5, ORIGIN + 1))
            history = past[STATE_COLUMNS].to_numpy(dtype=float)
            if not past["observed"].eq(True).all() or not np.isfinite(history).all():
                continue
            design, local, velocity, turn = kinematic_features(history, DT)
            context, nearby = neighbor_features(track, states, local)
            features = np.r_[design, context]
            for n in HORIZONS:
                if ORIGIN + n not in record.index:
                    continue
                future = record.loc[ORIGIN + n, STATE_COLUMNS[:2]].to_numpy(dtype=float)
                if not np.isfinite(future).all():
                    continue
                target = (future - history[-1, :2]) @ local
                elapsed = n * DT
                rows[n].append((scene, features, target, velocity * elapsed,
                                constant_turn_endpoint(velocity, turn, elapsed)))
                subsets[n].append(nearby)
        if i % 256 == 0:
            print(f"{cache.name}: {i}/{len(ids)}", flush=True)
    return {n: (arrays(rows[n]), np.array(subsets[n])) for n in HORIZONS}


def without_context(data):
    ids, features, *targets = data
    return ids, features[:, :36], *targets


def compare(data, mask, base, interaction):
    ids, features, target, _, ctrv = (values[mask] for values in data)
    single = apply_motion_residual(ctrv, features[:, :36], base)
    contextual = apply_motion_residual(ctrv, features, interaction)
    errors = [scene_average(np.linalg.norm(predicted - target, axis=1), ids)
              for predicted in (ctrv, single, contextual)]
    delta = errors[-1] - errors[-2]
    samples = np.random.default_rng(47).integers(0, len(delta), (10_000, len(delta)))
    return {"tracks": len(ids), "scenes": len(delta),
            "macro_error_m": dict(zip(("ctrv", "history", "history_and_neighbors"), [float(e.mean()) for e in errors])),
            "change_vs_history_m": float(delta.mean()),
            "ci95_m": np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()}


def run(expansion, out, excluded_cohorts):
    plan = json.loads((OUTPUT / "short_motion_plan.json").read_text(encoding="utf-8"))
    excluded = {
        case["source"]
        for manifest in excluded_cohorts
        for case in json.loads(manifest.read_text(encoding="utf-8"))["scenes"]
    }
    plan = {name: [scene for scene in ids if scene not in excluded] for name, ids in plan.items()}
    expansion_ids = json.loads(expansion.read_text(encoding="utf-8"))[512:]
    external = [scene for scene in expansion_ids if scene not in excluded][:512]
    assert len(external) == 512 and set(external).isdisjoint(set().union(*plan.values()))
    plan["expansion"] = external
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "interaction_forecast_plan.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != plan:
        raise ValueError("Frozen interaction forecast split changed")
    write_json(manifest, plan)
    train, dev, test, confirm = [
        rows_for(cache, plan[name]) for name, cache in (
            ("train", CACHE.with_name("forecast_validation")), ("development", CACHE.with_name("forecast_validation")),
            ("test", CACHE), ("expansion", CACHE.with_name("forecast_expansion")))
    ]
    report = {}
    for n in HORIZONS:
        base = fit(without_context(train[n][0]), without_context(dev[n][0]))
        contextual = fit(train[n][0], dev[n][0])
        report[str(n)] = {"regularizers": {"history": base["regularizer"], "context": contextual["regularizer"]}}
        for name, data in (("confirmation", test[n]), ("expansion", confirm[n])):
            values, near = data
            report[str(n)][name] = {
                "all": compare(values, np.ones(len(near), bool), base, contextual),
                "neighbor_within_15_m": compare(values, near, base, contextual),
            }
    write_json(out / "interaction_forecast.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--exclude-cohort", type=Path, action="append", default=[])
    args = parser.parse_args()
    run(args.expansion_manifest, args.output, args.exclude_cohort)
