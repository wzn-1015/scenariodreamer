"""Audit whether the full vocabulary contains low-turn contact actions at shared states."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import DT, write_json
from collision_guidance import swept_footprint_cost
from crossing_action_support import feasible_actions
from geometry import GATE_OFFSET, make_merge
from motion_compare import trajectory_directory
from third_party_guard import clear_of_third_parties


ROOT = Path(__file__).resolve().parents[2]


def audit(cohort, round_dir):
    plan = json.loads((round_dir / "plan.json").read_text(encoding="utf-8-sig"))
    changes = json.loads((round_dir / "first_action_turn_support.json").read_bytes())
    cases = {row["scene"]: row for row in json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]}
    store = trajectory_directory(cohort, plan)
    reference = changes["reference"]
    if changes["candidate"] != plan["arms"][-1] or reference not in plan["arms"][:-1]:
        raise ValueError("The first-action audit does not match the frozen plan")
    with (ROOT / "metadata/k_disks_vocab_384_10Hz_seed42.pkl").open("rb") as file:
        vocabulary = np.asarray(pickle.load(file)["V"])
    rows = []
    for row in changes["rows"]:
        if not row["shared_simulator_prefix"]:
            continue
        scene = row["scene"]
        frame = round(row["first_target_change_s"] / DT)
        with (cohort / "maps" / scene).open("rb") as file:
            route = make_merge(pickle.load(file), cases[scene])
        with np.load(store / f"{Path(scene).stem}_{row['seed']}_{reference}.npz", allow_pickle=False) as replay:
            ego = replay["ego"][frame - 1]
            actors = replay["actors"]
            actor = actors[frame - 1, route.actor]
            ordinary = actors[frame, route.actor]
            visible = replay["visible"]
            others = visible[frame - 1] & visible[frame]
            others[route.actor] = False
            traffic = actors[frame, others]
        station, proposals, stations = feasible_actions(route, ego, actor, vocabulary)
        counts = {"route_feasible": 0, "clear_and_predicts_contact": 0, "also_low_turn": 0}
        if proposals is not None and len(proposals):
            gap = swept_footprint_cost(route, ego, station, proposals, stations, DT,
                                       -GATE_OFFSET - 8., -GATE_OFFSET + 8., .2, 1.6)
            contact = (gap == 0.) & clear_of_third_parties(proposals, traffic)
            yaw = (proposals[:, 4] - ordinary[4] + np.pi) % (2 * np.pi) - np.pi
            counts = {"route_feasible": len(proposals), "clear_and_predicts_contact": int(contact.sum()),
                      "also_low_turn": int((contact & (np.abs(yaw) <= .03)).sum())}
        rows.append({"scene": scene, "seed": row["seed"], "first_action_s": row["first_target_change_s"],
                     "outcome_change": row["qualified_delta"], **counts})
    summary = {}
    for name, group in (("all_first_changes", rows),
                        ("qualified_gains", [row for row in rows if row["outcome_change"] > 0])):
        summary[name] = {"recordings": len(group),
                         "at_least_one_clear_contact_action": sum(row["clear_and_predicts_contact"] > 0 for row in group),
                         "at_least_one_low_turn_contact_action": sum(row["also_low_turn"] > 0 for row in group)}
    return {"reference": reference, "candidate": changes["candidate"], "summary": summary, "rows": rows,
            "scope": "Offline vocabulary support using realized reference traffic, approximate route feasibility, "
                     "and no model top-k or likelihood constraint. It does not identify actions the policy could "
                     "actually shortlist or predict closed-loop event changes."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.cohort, args.round)
    write_json(args.round / "low_turn_action_support.json", report)
    print(json.dumps(report["summary"]))
