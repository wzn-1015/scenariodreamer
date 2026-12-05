"""Evaluate pre-rollout support forecasts on all requested scenario/order pairs."""

import argparse
import json
import pickle

import numpy as np

from geometry import make_merge
from merge_timing import forecast, verify
from rollout import cohort_paths


FORECASTS = ("constant_velocity", "kinematic", "route_interval", "ego_response")
ARMS = ("original", "envelope", "envelope_ahead", "schedule", "schedule_ahead")


def prepare(manifest, maps, output):
    verify()
    cases = json.loads(manifest.read_text(encoding="utf-8"))["scenes"]
    values = {}
    for case in cases:
        scene = case["scene"]
        data = pickle.loads((maps / scene).read_bytes())
        merge = make_merge(data, case)
        agents = data["agents"][:, 0]
        indices = np.arange(len(agents))
        blockers = agents[(indices != merge.actor) & (indices != len(agents) - 1) & (agents[:, 7] == 1)]
        values[scene] = forecast(merge, agents[-1], agents[merge.actor], blockers)
    (output / "forecasts.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    for name in FORECASTS:
        print(name, {d: sum(value[name][d] for value in values.values()) for d in ("ahead", "behind")}, flush=True)


def score(output, include_track=False):
    predictions = json.loads((output / "forecasts.json").read_text(encoding="utf-8"))
    replay = json.loads((output / "outcomes.json").read_text(encoding="utf-8"))
    matching = {(r["scene"], r["seed"], r["arm"]): r for r in replay}
    methods = ARMS + (("track", "track_ahead") if include_track else ())
    cases = sorted({(s, seed) for s, seed, _ in matching if all((s, seed, a) in matching for a in methods)})
    if not cases:
        raise ValueError("No complete original/envelope/schedule comparisons")
    observed = {}
    for scene, seed in cases:
        for direction in ("ahead", "behind"):
            arms = ("original", "envelope_ahead", "schedule_ahead") if direction == "ahead" else (
                "original", "envelope", "schedule")
            if include_track:
                arms += ("track_ahead" if direction == "ahead" else "track",)
            observed[scene, seed, direction] = any(matching[scene, seed, arm]["target_" + direction] for arm in arms)
    metrics = {}
    for name in FORECASTS:
        metrics[name] = {}
        for direction in ("ahead", "behind"):
            pairs = [(predictions[s][name][direction], done) for (s, _, d), done in observed.items() if d == direction]
            n = len(pairs)
            yes = sum(p for p, _ in pairs)
            hits = sum(y for _, y in pairs)
            tp = sum(p and y for p, y in pairs)
            metrics[name][direction] = {"n": n, "predicted_possible": yes, "observed_success_any": hits,
                                         "true_positive": tp, "false_positive": yes - tp,
                                         "false_negative": hits - tp,
                                         "precision": tp / yes if yes else None,
                                         "recall": tp / hits if hits else None}
    result = {"n_scene_seed_pairs": len(cases), "n_distinct_scenes": len({s for s, _ in cases}),
              "observed_success_in_both_orders": sum(observed[s, seed, "ahead"] and observed[s, seed, "behind"]
                                                    for s, seed in cases),
              "methods": methods,
              "reference": "Success observed in at least one listed method for the corresponding order; unseen success may be possible",
              "metrics": metrics}
    arrived = [(predictions[s], matching[s, seed, "original"]["ego_pass_s"]) for s, seed in cases
               if matching[s, seed, "original"]["ego_pass_s"] is not None]
    comparable = [(p, t) for p, t in arrived if p["ego_response_pass_s"] is not None]
    result["baseline_ego_pass_time"] = {"observed_passages": len(arrived), "paired_forecasts": len(comparable),
                                         "cv_mae_s": float(np.mean([abs(p["ego_cv_pass_s"] - t) for p, t in comparable]))
                                         if comparable else None,
                                         "response_mae_s": float(np.mean([abs(p["ego_response_pass_s"] - t) for p, t in comparable]))
                                         if comparable else None}
    suffix = "_track" if include_track else ""
    (output / f"support_metrics{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prospective", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--include-track", action="store_true")
    args = parser.parse_args()
    manifest, maps, output = cohort_paths(True, args.prospective)
    if args.score:
        score(output, args.include_track)
    else:
        prepare(manifest, maps, output)
