"""Rescore frozen crossing replays under alternate corridor widths."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import measure, write_json
from crossing_paired_evidence import two_sided_sign_flip
from crossing_round_report import eligible
from geometry import CORRIDOR, make_merge


WIDTHS = (1.5, 2.0, 2.5, 3.0)
CHECKED_FIELDS = ("target_collision", "qualified_collision", "unrelated_collision",
                  "target_left_corridor", "first_collision_s")


def audit(cohort, round_dir):
    cases = [case for case in json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
             if case.get("candidate_vehicles")]
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    base = {(row["scene"], row["seed"], row["arm"]): row for row in
            json.loads((round_dir / "collision_rows.json").read_text(encoding="utf-8"))}
    rows = []
    candidate = plan["arms"][-1]
    for case in cases:
        scene = case["scene"]
        with (cohort / "maps" / scene).open("rb") as handle:
            crossing = make_merge(pickle.load(handle), case)
        for seed in plan["seeds"]:
            for arm in plan["arms"]:
                path = cohort / "trajectories" / f"{Path(scene).stem}_{seed}_{arm}.npz"
                original = base[scene, seed, arm]
                with np.load(path) as record:
                    tracks = {key: record[key] for key in ("ego", "actors", "visible")}
                contacts = {}
                for width in WIDTHS:
                    rescored = measure(crossing, tracks, corridor=width)
                    qualified = eligible(rescored, 8.0, 0.5)
                    if width == CORRIDOR and (qualified != eligible(original, 8.0, 0.5) or any(
                            original[key] != rescored[key] for key in CHECKED_FIELDS)):
                        raise ValueError(f"Registered outcome changed for {scene}, {seed}, {arm}")
                    contacts[str(width)] = qualified
                rows.append({"scene": scene, "source": case["source"], "seed": seed, "arm": arm,
                             "qualified_by_offset_m": contacts})
    grid = {(row["scene"], row["seed"], row["arm"]): row for row in rows}
    summary = {}
    for width in map(str, WIDTHS):
        counts = {arm: sum(row["qualified_by_offset_m"][width] for row in rows if row["arm"] == arm)
                  for arm in plan["arms"]}
        comparisons = {}
        for reference in plan["arms"][:-1]:
            by_recording = defaultdict(int)
            added = lost = 0
            for row in rows:
                if row["arm"] != candidate:
                    continue
                baseline = grid[row["scene"], row["seed"], reference]
                delta = int(row["qualified_by_offset_m"][width]) - int(baseline["qualified_by_offset_m"][width])
                by_recording[row["source"]] += delta
                added += delta == 1
                lost += delta == -1
            comparisons[reference] = {"added": added, "lost": lost,
                                      "recording_sign_flip_p_two_sided": two_sided_sign_flip(list(by_recording.values()))}
        summary[width] = {"qualified": counts, "comparisons": comparisons}
    return {"registered_offset_m": CORRIDOR, "candidate": candidate, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "crossing_corridor_width_sensitivity.json", report)
    print(json.dumps(report["summary"]))
