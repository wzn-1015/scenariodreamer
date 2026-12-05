"""Compare centerline and turn-rate forecasts against both matched futures."""

import argparse
import json
from pathlib import Path

import numpy as np

from av2_forecast_audit import DT, ORIGIN, STATE_COLUMNS, write_json
from av2_matched_sim import STEPS, load_scene
from av2_matched_summary import summarize
from av2_turn_rate_baseline import HISTORY_STEPS, turn_position


def run(cache, source, cohort, real_baseline, output, seed=0):
    av2 = json.loads(source.read_text(encoding="utf-8"))["rows"]
    manifest = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    filename = "comparison.json" if seed == 0 else f"comparison_seed{seed}.json"
    matched = json.loads((cohort / filename).read_text(encoding="utf-8"))
    histories = {row["scene"]: row["means_m"][2]
                 for row in json.loads(real_baseline.read_text(encoding="utf-8"))["rows"]}
    observed = {row["scene"]: row["pair"] for row in av2 if row["pair"]}
    roles = {case["source"]: case["candidate_vehicles"][0]["actor_index"] for case in manifest}
    rows = []
    for row in matched["rows"]:
        scene = row["scene"]
        if "sim_errors_m" not in row:
            rows.append({"scene": scene, "excluded": row["excluded"]})
            continue
        if scene not in histories:
            rows.append({"scene": scene, "excluded": "incomplete_observed_history"})
            continue
        tracks, _ = load_scene(cache, scene)
        predicted = []
        for key in ("track_a", "track_b"):
            history = tracks.loc[tracks["track_id"].eq(observed[scene][key])].set_index("timestep")
            current = history.loc[ORIGIN, STATE_COLUMNS].to_numpy(dtype=float)
            previous_heading = history.loc[ORIGIN - HISTORY_STEPS, "heading"]
            predicted.append(turn_position(current, previous_heading, STEPS * DT))
        with np.load(cohort / "trajectories" / f"{scene}_{seed}_original.npz") as record:
            truth = record["ego"][STEPS, :2] - record["actors"][STEPS, roles[scene], :2]
        sim_turn = float(np.linalg.norm(predicted[0] - predicted[1] - truth))
        rows.append({"scene": scene, "city": row["city"],
                     "real_errors_m": [histories[scene], *row["real_errors_m"][1:]],
                     "sim_errors_m": [sim_turn, *row["sim_errors_m"][1:]]})
    summary = summarize({"eligible": matched["eligible"], "rows": rows})
    for key in ("real_error_m", "sim_error_m"):
        if key in summary:
            summary[key]["turn_rate_cv"] = summary[key].pop("planar_cv")
    write_json(output, {"secondary_baseline": "turn_rate_cv", "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "source", "cohort", "real_baseline", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.cache, args.source, args.cohort, args.real_baseline, args.output, args.seed)
