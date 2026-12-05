"""Audit crossing risk-score ranking against continuous real trajectory windows."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from collision_evaluation import write_json
from collision_guidance import anchored_prediction, collision_cost
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from merge_proxy_audit import average_precision, footprint_distance
from motion_prior import ACCEL_SCALE


MODES = {"planar": (False, None), "planar_crossing_window": (False, "window"),
         "planar_continuous": (False, "continuous"), "road": (True, None), "eta": (True, "eta"),
         "footprint": (True, "footprint"), "transition": (True, "transition"), "occupancy": (True, "occupancy")}
PLANAR_SAMPLE_TIMES = {"planar_100ms": np.linspace(0.2, 2.6, 25), "planar_50ms": np.linspace(0.2, 2.6, 49)}
MODES.update({name: (False, None) for name in PLANAR_SAMPLE_TIMES})
ERROR_STEPS = np.array([4, 10, 24])
SCORE_STEPS = np.arange(2, 27, 2)


def decaying_acceleration_forecast(state, previous, max_step):
    """Keep the current direction and decay the last half-second speed trend."""
    speed = np.linalg.norm(state[2:4])
    if speed < 1e-8:
        return np.zeros((max_step, 2))
    history_speed = np.linalg.norm(previous[2:4])
    acceleration = np.clip((speed - history_speed) / 0.5, -ACCEL_SCALE, ACCEL_SCALE)
    speed_profile = np.maximum(speed + 0.5 * acceleration * -np.expm1(-np.arange(max_step + 1) * 0.2), 0)
    distances = np.cumsum((speed_profile[1:] + speed_profile[:-1]) * 0.05)
    return distances[:, None] * state[2:4] / speed


def acceleration_audit(crossing, ego, target, ego_station, target_station, previous):
    forecasts = [decaying_acceleration_forecast(state[0], prior, SCORE_STEPS[-1])
                 for state, prior in zip((ego, target), previous, strict=True)]
    ahead = [state[0, :2] + displacement for state, displacement in zip((ego, target), forecasts, strict=True)]
    inside = []
    for path, station, displacement in zip((crossing.ego_path, crossing.actor_path), (ego_station, target_station),
                                           forecasts, strict=True):
        future = station + np.linalg.norm(displacement[SCORE_STEPS - 1], axis=-1)
        inside.append((future >= -15) & (future <= min(10, path.s_end)))
    predicted = ahead[1] - ahead[0]
    cost = np.where(inside[0] & inside[1], np.minimum(np.linalg.norm(predicted[SCORE_STEPS - 1], axis=-1), 12), 12)
    actual = target[ERROR_STEPS, :2] - ego[ERROR_STEPS, :2]
    error = np.linalg.norm(predicted[ERROR_STEPS - 1] - actual, axis=-1)
    return 0.5 * float(cost.min()), error.tolist()


def relative_errors(crossing, ego, target, ego_station, actor_station):
    times = ERROR_STEPS * 0.1
    actual = target[ERROR_STEPS, :2] - ego[ERROR_STEPS, :2]
    forecasts = []
    for path, state, station in ((crossing.ego_path, ego[0], ego_station), (crossing.actor_path, target[0], actor_station)):
        speed = np.linalg.norm(state[2:4])
        anchored = anchored_prediction(path, state[None], np.array([station]), np.array([speed]), times)[0][0]
        forecasts.append(np.stack((state[:2] + state[2:4] * times[:, None],
                                   path.position(station + speed * times), anchored)))
    return dict(zip(("planar", "road", "transition"), np.linalg.norm(forecasts[1] - forecasts[0] - actual, axis=-1).tolist()))


def run(cohort, source, output):
    cases = json.loads((cohort / "cohort_testing.json").read_text(encoding="utf-8"))["scenes"]
    columns = ["x", "y", "vx", "vy", "psi_rad", "length", "width"]
    rows = []
    for case in cases:
        with (cohort / "maps" / case["scene"]).open("rb") as handle:
            crossing = make_merge(pickle.load(handle), case)
        data = pd.read_csv(source / "recorded_trackfiles" / case["site"] / case["recording"])
        ids = list(map(int, case["observed_track_ids"]))
        pair = [data.loc[data["track_id"].eq(track)].set_index("timestamp_ms") for track in ids]
        for offset_ms in (0, 400, 800):
            ticks = case["timestamp_ms"] + offset_ms + 100 * np.arange(25)
            ego, target = [track.reindex(ticks)[columns].to_numpy(dtype=float) for track in pair]
            if not np.isfinite(ego).all() or not np.isfinite(target).all():
                continue
            ego_s, ego_d, ego_align = crossing.ego_path.project(ego)
            actor_s, actor_d, actor_align = crossing.actor_path.project(target)
            if (max(ego_d[0], actor_d[0]) > CORRIDOR or min(ego_align[0], actor_align[0]) < 0.68 or
                    min(-ego_s[0] - GATE_OFFSET, -actor_s[0] - GATE_OFFSET) <= 0):
                continue
            within = ((np.abs(ego_s + GATE_OFFSET) <= 8) & (np.abs(actor_s + GATE_OFFSET) <= 8)
                      & (ego_d <= CORRIDOR) & (actor_d <= CORRIDOR) & (ego_align >= 0.68) & (actor_align >= 0.68))
            observed = float(footprint_distance(ego[within], target[within]).min()) if within.any() else None
            scores = {mode: float(collision_cost(crossing, ego[0], ego_s[0], target[:1], actor_s[:1],
                                                  np.empty((0, 8)), 0, road, proxy,
                                                  sample_times=PLANAR_SAMPLE_TIMES.get(mode))[0])
                      for mode, (road, proxy) in MODES.items()}
            previous = np.stack([track.reindex([ticks[0] - 500])[columns].to_numpy(dtype=float)[0] for track in pair])
            dynamics = None
            if np.isfinite(previous).all():
                cost, errors = acceleration_audit(crossing, ego, target, ego_s[0], actor_s[0], previous)
                dynamics = {"forecast_cost": cost, "relative_position_error_m": errors}
            rows.append({"scene": case["scene"], "source": case["source"], "offset_ms": offset_ms,
                         "clearance_m": observed, "forecast_cost": scores,
                         "relative_position_error_m": relative_errors(crossing, ego, target, ego_s[0], actor_s[0]),
                         "decaying_acceleration": dynamics})
    labels = np.array([row["clearance_m"] is not None and row["clearance_m"] <= 1 for row in rows])
    ap = {mode: average_precision(labels, -np.array([row["forecast_cost"][mode] for row in rows]))
          for mode in MODES} if labels.any() and not labels.all() else {}
    sources = {row["source"] for row in rows}
    errors = {mode: np.mean([np.mean([row["relative_position_error_m"][mode] for row in rows if row["source"] == source],
                                    axis=0) for source in sorted(sources)], axis=0).tolist()
              for mode in ("planar", "road", "transition")} if sources else {}
    report = {"windows": len(rows), "source_groups": len(sources), "near_contact_windows": int(labels.sum()),
              "average_precision": ap, "error_horizons_s": (ERROR_STEPS * 0.1).tolist(),
              "source_mean_relative_error_m": errors, "rows": rows}
    matched = [row for row in rows if row["decaying_acceleration"] is not None]
    matched_labels = np.array([row["clearance_m"] is not None and row["clearance_m"] <= 1 for row in matched])
    matched_sources = sorted({row["source"] for row in matched})
    report["history_matched"] = {"windows": len(matched), "source_groups": len(matched_sources),
                                 "near_contact_windows": int(matched_labels.sum())}
    if matched:
        group = [[row for row in matched if row["source"] == key] for key in matched_sources]
        for name, selector in (("planar", lambda r: r["relative_position_error_m"]["planar"]),
                               ("decaying_acceleration", lambda r: r["decaying_acceleration"]["relative_position_error_m"])):
            report["history_matched"].setdefault("source_mean_relative_error_m", {})[name] = np.mean(
                [np.mean([selector(row) for row in items], axis=0) for items in group], axis=0).tolist()
        if matched_labels.any() and not matched_labels.all():
            report["history_matched"]["average_precision"] = {
                "planar": average_precision(matched_labels, -np.array([r["forecast_cost"]["planar"] for r in matched])),
                "decaying_acceleration": average_precision(matched_labels, -np.array([
                    r["decaying_acceleration"]["forecast_cost"] for r in matched]))}
    write_json(output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.cohort, args.source, args.output)
