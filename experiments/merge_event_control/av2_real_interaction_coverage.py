"""Check if observed approach history helps identify real joint-zone exposure."""

import json

import numpy as np

from av2_matched_sim import load_scene
from av2_motion_fidelity import CACHE, ORIGIN, OUTPUT, SOURCE, STATE_COLUMNS
from collision_evaluation import DT, write_json
from geometry import CORRIDOR, GATE_OFFSET, Path as RoadPath


LO, HI = -10 - GATE_OFFSET, 15 - GATE_OFFSET
HISTORY = 5
HORIZON = 60


def forecast(path, states, horizon):
    xyz = states[:, :5]
    station, _, direction = path.project(xyz)
    now = station[-1]
    instantaneous = np.linalg.norm(xyz[-1, 2:4]) * max(0.1, direction[-1])
    measured = max(0.5, (now - station[0]) / (HISTORY * DT))

    def window(speed):
        return np.clip((np.array([LO, HI]) - now) / max(0.5, speed), 0, horizon * DT)

    return window(instantaneous), window(measured)


def label(paths, futures, allow_partial_positive=False):
    visible = np.logical_and.reduce([np.isfinite(future).all(axis=1) for future in futures])
    if not visible.any() or (not allow_partial_positive and not visible.all()):
        return None
    inside = []
    for path, future in zip(paths, futures):
        s, offset, direction = path.project(future[visible])
        inside.append((s >= LO) & (s <= HI) & (offset <= CORRIDOR) & (direction >= .68))
    observed_event = (inside[0] & inside[1]).any()
    return bool(observed_event) if observed_event or visible.all() else None


def scores(approaches):
    values = []
    for pair in zip(*approaches):
        overlap = min(w[1] for w in pair) - max(w[0] for w in pair)
        values.append(float(overlap))
    return values


def dataset(name):
    folder = SOURCE if name == "confirmation" else SOURCE.parent
    catalog = json.loads((folder / f"av2_{name}.json").read_text(encoding="utf-8"))
    rows = []
    for row in catalog["rows"]:
        pair = row["pair"]
        if not pair:
            continue
        scene = row["scene"]
        tracks, lanes = load_scene(CACHE.with_name(f"forecast_{name}"), scene)
        center = {x["id"]: np.array([(v["x"], v["y"]) for v in x["centerline"]]) for x in lanes.values()}
        paths = [RoadPath([center[pair[name]]], [center[pair["shared_lane"]]]) for name in ("lane_a", "lane_b")]
        histories, futures = [], []
        for key in ("track_a", "track_b"):
            record = tracks.loc[tracks["track_id"].eq(pair[key])].set_index("timestep")
            past = record.reindex(np.arange(ORIGIN - HISTORY, ORIGIN + 1))
            histories.append(past[STATE_COLUMNS].to_numpy(dtype=float) if past["observed"].eq(True).all() else None)
            futures.append(record.reindex(np.arange(ORIGIN, ORIGIN + HORIZON + 1))[STATE_COLUMNS].to_numpy(dtype=float))
        if any(history is None or not np.isfinite(history).all() for history in histories):
            rows.append({"scene": scene, "city": row["city"], "excluded": "incomplete_history"})
            continue
        outcome = label(paths, futures)
        sensitivity = {}
        for steps in (30, 45):
            value = label(paths, [future[:steps + 1] for future in futures], allow_partial_positive=True)
            if value is not None:
                sensitivity[str(steps)] = {"outcome": value,
                                           "scores": scores([forecast(path, history, steps)
                                                             for path, history in zip(paths, histories)])}
        if outcome is None:
            rows.append({"scene": scene, "city": row["city"], "excluded": "incomplete_future",
                         "sensitivity": sensitivity})
            continue
        rows.append({"scene": scene, "city": row["city"], "outcome": outcome,
                     "scores": scores([forecast(path, history, HORIZON) for path, history in zip(paths, histories)]),
                     "sensitivity": sensitivity})
    return rows


def ap(values, labels):
    order = np.argsort(-values, kind="stable")
    _, starts = np.unique(-values[order], return_index=True)
    positive = np.add.reduceat(labels[order].astype(int), starts)
    return float((positive.cumsum() / np.diff(np.r_[starts, len(labels)]).cumsum() @ positive) /
                 positive.sum()) if positive.sum() else None


def summarize(rows):
    eligible = [row for row in rows if "outcome" in row]
    labels = np.array([row["outcome"] for row in eligible])
    if not labels.any():
        return {"scenes": len(eligible), "positives": 0}
    values = np.array([row["scores"] for row in eligible])
    draws = np.random.default_rng(47).integers(0, len(labels), (10_000, len(labels)))
    delta = [ap(values[pick, 1], labels[pick]) - ap(values[pick, 0], labels[pick])
             for pick in draws if labels[pick].any()]
    return {"scenes": len(eligible), "positives": int(labels.sum()),
            "initial_velocity_ap": ap(values[:, 0], labels),
            "observed_history_ap": ap(values[:, 1], labels),
            "paired_ap_delta_ci95": np.quantile(delta, [.025, .975]).tolist()}


def main():
    results = {}
    for name in ("validation", "confirmation"):
        rows = dataset(name)
        results[name] = {"rows": rows, "summary": summarize(rows),
                         "partial_positive_sensitivity": {
                             steps: summarize([row["sensitivity"][steps] for row in rows
                                               if steps in row.get("sensitivity", {})])
                             for steps in ("30", "45")}}
    write_json(OUTPUT / "av2_real_interaction_coverage.json", results)
    print(json.dumps({key: {name: value[name] for name in ("summary", "partial_positive_sensitivity")}
                      for key, value in results.items()}), flush=True)


if __name__ == "__main__":
    main()
