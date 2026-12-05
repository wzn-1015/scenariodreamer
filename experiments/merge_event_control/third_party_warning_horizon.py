"""Compare third-party alert horizons on the same fixed replay snapshots."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from collision_evaluation import DT, overlap_series, write_json
from collision_guidance import swept_footprint_cost
from motion_compare import trajectory_directory


HORIZONS = (.6, 1.2, 2.4)
LABEL_STEPS = 12
PATHLESS = SimpleNamespace(ego_path=SimpleNamespace(s_end=np.inf), actor_path=SimpleNamespace(s_end=np.inf))


def warns(target, traffic, horizon):
    if not len(traffic):
        return False
    gap = swept_footprint_cost(PATHLESS, target, 0., traffic, np.zeros(len(traffic)),
                               0., -np.inf, np.inf, 0., horizon)
    return bool((gap == 0.).any())


def audit(cohort, round_dir, arm):
    cases = json.loads((cohort / "cohort_testing.json").read_bytes())["scenes"]
    plan = json.loads((round_dir / "plan.json").read_bytes())
    if arm not in plan["arms"]:
        raise ValueError("Requested arm is absent from the frozen plan")
    store = trajectory_directory(cohort, plan)
    rows = []
    lead_times = {str(horizon): [] for horizon in HORIZONS}
    total_contacts = 0
    for case in cases:
        name = Path(case["scene"]).stem
        actor = case["candidate_vehicles"][0]["actor_index"]
        for seed in plan["seeds"]:
            with np.load(store / f"{name}_{seed}_{arm}.npz") as replay:
                traffic, visible = replay["actors"], replay["visible"]
            target = traffic[:, actor]
            other = np.arange(traffic.shape[1]) != actor
            # A contact may deactivate an agent on its last frame. Match the
            # primary evaluator for labels, while forecasting from visible poses.
            recent = visible | np.concatenate((visible[:1], visible[:-1]))
            eligibility = recent[:, actor, None] & recent[:, other]
            hits = np.flatnonzero(overlap_series(target, traffic[:, other], eligibility))
            first = int(hits[0]) if len(hits) else None
            total_contacts += first is not None
            first_alert = {}
            for frame in range(0, first if first is not None else len(target) - LABEL_STEPS, 2):
                if not visible[frame, actor]:
                    continue
                alarm = {str(hz): warns(target[frame], traffic[frame, other & visible[frame]], hz) for hz in HORIZONS}
                event = first is not None and first - frame <= LABEL_STEPS
                rows.append({"recording": case["source"], "seed": seed, "frame": frame,
                             "observed_contact_in_1_2s": event, "warns": alarm})
                if first is not None and first - frame <= round(max(HORIZONS) / DT):
                    for key, active in alarm.items():
                        if active:
                            first_alert.setdefault(key, frame)
            for key, frame in first_alert.items():
                lead_times[key].append((first - frame) * DT)
    positives = sum(row["observed_contact_in_1_2s"] for row in rows)
    summary = {}
    for horizon, leads in lead_times.items():
        tp = sum(row["warns"][horizon] and row["observed_contact_in_1_2s"] for row in rows)
        fp = sum(row["warns"][horizon] and not row["observed_contact_in_1_2s"] for row in rows)
        summary[horizon] = {"true_alerts": tp, "false_alerts": fp, "positive_windows": positives,
                            "negative_windows": len(rows) - positives, "contacts_with_alert": len(leads),
                            "median_alert_lead_s": float(np.median(leads)) if leads else None}
    return {"scope": "Fixed saved poses, constant-velocity boxes and the primary evaluator's visibility rule for all 1.2 s binary labels. Positive windows are temporally correlated. Censor final windows of contact-free replays if the full label horizon is unavailable.",
            "arm": arm, "windows": len(rows), "contacts": total_contacts, "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.cohort, args.round, args.arm)
    write_json(args.output, result)
    print(json.dumps({k: val for k, val in result.items() if k != "rows"}), flush=True)
