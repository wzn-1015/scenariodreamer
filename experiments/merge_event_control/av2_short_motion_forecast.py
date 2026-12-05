"""Fit and test causal short-horizon motion forecasts on separate AV2 logs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from av2_motion_fidelity import CACHE, DT, ORIGIN, OUTPUT, SOURCE, STATE_COLUMNS
from collision_evaluation import write_json
from motion_forecast_features import apply_motion_residual, constant_turn_endpoint, kinematic_features


HORIZONS = (4, 10, 24)
REGULARIZATION = (0.1, 1.0, 10.0, 100.0)


def rows_for(cache, ids):
    rows = {n: [] for n in HORIZONS}
    for i, scene in enumerate(ids, 1):
        folder = cache / scene
        fields = ["track_id", "timestep", "object_type", "observed", *STATE_COLUMNS]
        tracks = pd.read_parquet(folder / f"scenario_{scene}.parquet", columns=fields)
        relevant = tracks.loc[tracks["object_type"].eq("vehicle")]
        for _, record in relevant.groupby("track_id", sort=False):
            record = record.set_index("timestep")
            past = record.reindex(np.arange(ORIGIN - 5, ORIGIN + 1))
            history = past[STATE_COLUMNS].to_numpy(dtype=float)
            if not past["observed"].eq(True).all() or not np.isfinite(history).all():
                continue
            design, local, velocity, turn = kinematic_features(history, DT)
            for n in HORIZONS:
                if ORIGIN + n not in record.index:
                    continue
                future = record.loc[ORIGIN + n, STATE_COLUMNS[:2]].to_numpy(dtype=float)
                if not np.isfinite(future).all():
                    continue
                xy = (future - history[-1, :2]) @ local
                elapsed = n * DT
                cv = velocity * elapsed
                ctrv = constant_turn_endpoint(velocity, turn, elapsed)
                rows[n].append((scene, design, xy, cv, ctrv))
        if i % 256 == 0:
            print(f"Read {i}/{len(ids)} logs from {cache.name}", flush=True)
    return rows


def arrays(rows):
    scene, features, target, cv, ctrv = zip(*rows, strict=True)
    return np.asarray(scene), np.stack(features), np.stack(target), np.stack(cv), np.stack(ctrv)


def scene_average(errors, scenes):
    _, inverse, counts = np.unique(scenes, return_inverse=True, return_counts=True)
    return np.bincount(inverse, weights=errors) / counts


def fit(train, development):
    train_ids, design, truth, _, nominal = train
    location, scale = design.mean(0), design.std(0).clip(min=1e-5)
    residual = truth - nominal
    offset = residual.mean(axis=0)
    x = (design - location) / scale
    _, group, count = np.unique(train_ids, return_inverse=True, return_counts=True)
    weight = 1 / count[group]
    covariance = (x.T * weight) @ x
    cross = (x.T * weight) @ (residual - offset)
    dev_ids, dev_x, dev_y, _, dev_ctrv = development
    dev_x = (dev_x - location) / scale
    choices = []
    for value in REGULARIZATION:
        estimate = np.linalg.solve(covariance + value * np.eye(x.shape[1]), cross)
        error = np.linalg.norm(dev_ctrv + dev_x @ estimate + offset - dev_y, axis=1)
        choices.append((scene_average(error, dev_ids).mean(), value, estimate))
    _, regularizer, coefficients = min(choices, key=lambda item: item[0])
    return {"regularizer": regularizer, "center": location.tolist(), "scale": scale.tolist(),
            "offset": offset.tolist(), "coefficients": coefficients.tolist()}


def evaluate(test, weights):
    ids, test_x, test_y, cv, ctrv = test
    learned = apply_motion_residual(ctrv, test_x, weights)
    errors = [scene_average(np.linalg.norm(pred - test_y, axis=1), ids) for pred in (cv, ctrv, learned)]
    delta = errors[-1] - errors[-2]
    idx = np.random.default_rng(47).integers(0, len(delta), (10_000, len(delta)))
    return {"scenes": len(delta), "tracks": len(ids), "regularizer": weights["regularizer"],
            "scene_macro_error_m": dict(zip(("cv", "ctrv", "history_residual"), [float(e.mean()) for e in errors])),
            "change_vs_ctrv_m": float(delta.mean()),
            "change_vs_ctrv_ci95_m": np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion-manifest", type=Path)
    args = parser.parse_args()
    plan = OUTPUT / "short_motion_plan.json"
    model_file = OUTPUT / "av2_short_motion_weights.json"
    if args.expansion_manifest:
        full = json.loads(args.expansion_manifest.read_text(encoding="utf-8"))
        ids = full[:512]
        frozen = json.loads(plan.read_text(encoding="utf-8"))
        assert set(ids).isdisjoint(set().union(*frozen.values()))
        weights = json.loads(model_file.read_text(encoding="utf-8"))
        datasets = rows_for(CACHE.with_name("forecast_expansion"), ids)
        results = {str(n): evaluate(arrays(datasets[n]), weights[str(n)]) for n in HORIZONS}
        write_json(OUTPUT / "av2_short_motion_expansion.json", {"source_ids": ids, "results": results})
        print(json.dumps(results, indent=2), flush=True)
        return

    train_ids = json.loads((SOURCE.parent / "av2_validation_ids.json").read_text(encoding="utf-8"))
    confirm_ids = json.loads((SOURCE / "av2_validation_ids.json").read_text(encoding="utf-8"))
    # Contiguous deterministic blocks from two already disjoint source manifests.
    split = {"train": train_ids[:768], "development": train_ids[768:1024], "test": confirm_ids[:512]}
    assert sum(map(len, split.values())) == len(set().union(*split.values()))
    if plan.is_file():
        assert json.loads(plan.read_text(encoding="utf-8")) == split
    else:
        write_json(plan, split)
    names = ("train", "development", "test")
    datasets = [rows_for(CACHE.with_name("forecast_validation") if name != "test" else CACHE, split[name])
                for name in names]
    weights = {str(n): fit(arrays(datasets[0][n]), arrays(datasets[1][n])) for n in HORIZONS}
    results = {str(n): evaluate(arrays(datasets[2][n]), weights[str(n)]) for n in HORIZONS}
    write_json(model_file, weights)
    write_json(OUTPUT / "av2_short_motion_forecast.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
