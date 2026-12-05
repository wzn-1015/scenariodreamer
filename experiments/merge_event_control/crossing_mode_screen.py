"""Select an existing equal-budget score using only the initial crossing geometry."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from av2_motion_fidelity import METRICS
from collision_evaluation import write_json
from crossing_round_report import summarize
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from reference_motion_audit import shard_ci


BASELINES = ("original", "risk_distance", "crossing_eta")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare(cohort, output):
    cases = read(cohort / "cohort_testing.json")["scenes"]
    choices = []
    for case in cases:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            snapshot = pickle.load(handle)
        crossing = make_merge(snapshot, case)
        states = snapshot["agents"][:, 0][[case["source_ego_index"], crossing.actor]]
        distances = []
        for path, state in zip((crossing.ego_path, crossing.actor_path), states):
            s = path.project(state)[0][0]
            eta = max(0, -s - GATE_OFFSET) / max(float(np.linalg.norm(state[2:4])), 0.2)
            predictor = state[:2] + eta * state[2:4]
            distances.append(float(np.linalg.norm(predictor - path.position(-GATE_OFFSET))))
        chosen = "risk_distance" if max(distances) <= CORRIDOR else "crossing_eta"
        choices.append({"scene": case["scene"], "straight_line_miss_m": distances, "arm": chosen})
    payload = {"rule": "Use planar distance when both straight-line forecasts hit the crossing within the existing corridor width",
               "max_miss_m": CORRIDOR, "used_rollout_outcomes": False, "choices": choices}
    if output.exists() and read(output) != payload:
        raise ValueError(f"Frozen mode selection changed: {output}")
    write_json(output, payload)
    print({arm: sum(row["arm"] == arm for row in choices) for arm in BASELINES[1:]})


def evaluate(cohort, round_dir, plan_path, output):
    selected = {row["scene"]: row["arm"] for row in read(plan_path)["choices"]}
    cases = {row["scene"]: row for row in read(cohort / "cohort_testing.json")["scenes"]}
    rows = [row for row in read(round_dir / "collision_rows.json") if row["arm"] in BASELINES]
    rows.extend({**row, "arm": "mode_screen"} for row in list(rows) if selected[row["scene"]] == row["arm"])
    comparison = {str(delay): summarize(rows, (*BASELINES, "mode_screen"), cases, 8.0, delay)
                  for delay in (0, 0.5, 1.0)}
    quality = {}
    for key in ("15", "24"):
        quality[key] = {}
        for ref in BASELINES:
            effects, sources = [], []
            for row in read(round_dir / "matched_real_motion.json")["rows"]:
                window = row["windows"][key]
                chosen = selected[row["scene"] + ".pkl"]
                if window[chosen] is None or window[ref] is None:
                    continue
                effects.append(np.abs(np.asarray(window[chosen]) - window["real"])
                               - np.abs(np.asarray(window[ref]) - window["real"]))
                sources.append(row["source"])
            row = {"paired_windows": len(effects)}
            if effects:
                values = np.stack(effects)
                row["absolute_motion_error"] = {
                    name: {"delta": float(effect), "ci95": ci}
                    for name, effect, ci in zip(METRICS, np.median(values, axis=0), shard_ci(values, sources, statistic=np.median))
                }
            quality[key][ref] = row
    report = {"events": comparison, "matched_motion": quality}
    write_json(output, report)
    print(json.dumps(comparison["0.5"]["counts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--round", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.round:
        evaluate(args.cohort, args.round, args.plan, args.output)
    else:
        prepare(args.cohort, args.plan)
