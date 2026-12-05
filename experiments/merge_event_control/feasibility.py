"""Retrospective check of requested first-arrival gaps against baseline timings."""

import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent / "waymo_test"
ACCELERATION = 2.5
SPEED_LIMIT = 20.0
MIN_GAP = 0.8


def earliest_arrival(distance, speed):
    speed = min(speed, SPEED_LIMIT)
    t_cap = (SPEED_LIMIT - speed) / ACCELERATION
    d_cap = speed * t_cap + 0.5 * ACCELERATION * t_cap ** 2
    if distance >= d_cap:
        return t_cap + (distance - d_cap) / SPEED_LIMIT
    return 2 * distance / (sqrt(speed ** 2 + 2 * ACCELERATION * distance) + speed)


def main():
    assert abs(earliest_arrival(10, 0) - sqrt(8)) < 1e-8
    assert earliest_arrival(40, 20) == 2
    rows = json.loads((HERE / "outcomes.json").read_text(encoding="utf-8"))
    baseline = [r for r in rows if r["two_upstream_branches"] and r["arm"] == "original"]
    checked = []
    for row in baseline:
        if row["ego_pass_s"] is None:
            continue
        station, _, _, speed = row["actor_initial"]
        eta = earliest_arrival(-station, speed)
        gap = row["ego_pass_s"] - eta
        checked.append({"scene": row["scene"], "seed": row["seed"], "ego_pass_s": row["ego_pass_s"],
                        "optimistic_actor_arrival_s": eta, "optimistic_lead_s": gap,
                        "reaches_requested_lead": gap >= MIN_GAP})
    document = {"scope": "retrospective; observed baseline ego arrival fixed; no yielding interactions",
                "assumed_acceleration_mps2": ACCELERATION, "assumed_speed_cap_mps": SPEED_LIMIT,
                "requested_minimum_lead_s": MIN_GAP,
                "baseline_cases": len(baseline), "baseline_ego_observed_at_gate": len(checked),
                "baseline_possible_short_route_censoring": sum(r["short_route_censoring"] for r in baseline),
                "reaches_requested_lead": sum(r["reaches_requested_lead"] for r in checked), "rows": checked}
    (HERE / "feasibility.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    print({k: v for k, v in document.items() if k != "rows"})


if __name__ == "__main__":
    main()
