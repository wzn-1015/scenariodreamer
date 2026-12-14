"""Describe smoke-only traces and matching recorded WOMD; no cross-method inference."""

from collections import defaultdict
import numpy as np

from analyze import distribution
from prepare import ACQUISITION, ARCHIVE, HERE, load, map_input, save
from map_adapter import Frame, evaluate, snapshot


def truth_metrics(ordinal, steps, record):
    _, source, original, frame, _ = map_input(record)
    initial = source["current_time_index"]
    matched = load(ARCHIVE/"candidate_cache"/source["scenario_id"]/"observed.json")["matched"]["rows"]
    ids = set(r["id"] for r in matched)
    fields = defaultdict(list)
    previous = {}
    prev_accel = {}
    clocks = source["timestamps_seconds"]
    for i in range(initial, min(len(clocks), initial+steps+1)):
        actors, ego = snapshot(source, i)
        selected = [r for r in actors if r["type"] == 1 and r["id"] in ids and
                    np.max(np.abs(frame.forward(r["world"])-frame.forward(ego["world"]))) < 32]
        local_frame = Frame(np.asarray(ego["world"]), frame.angle)
        fields["vehicle_counts"].append(len(selected))
        measured = evaluate(selected, original, local_frame, 32., None)
        new_accel = {}
        delta = clocks[i]-clocks[i-1] if i > initial else 0.
        for r in measured:
            k = r["id"]
            fields["speed"].append(r["speed"])
            if r["g0"] is not None:
                fields["centerline_distance"].append(r["g0"]["centerline_distance_m"])
                fields["lateral_offset"].append(r["g0"]["d_m"])
            if r["nearest_neighbor_m"] is not None:
                fields["nearest_neighbor"].append(r["nearest_neighbor_m"])
            if k in previous and delta>0:
                accel=(r["speed"]-previous[k]["speed"])/delta
                fields["acceleration"].append(accel)
                fields["yaw_rate"].append(float(np.angle(np.exp(1j*(r["yaw"]-previous[k]["yaw"])))/delta))
                new_accel[k]=accel
                if k in prev_accel:
                    fields["jerk"].append((accel-prev_accel[k])/delta)
        previous={r["id"]:r for r in measured}
        prev_accel=new_accel
    for key in ("speed","acceleration","jerk","yaw_rate","lateral_offset","centerline_distance","nearest_neighbor","vehicle_counts"):
        fields.setdefault(key, [])
    return {"ordinal":ordinal,"dynamics":dict(fields)}


def main():
    completed=[load(p) for p in (HERE/"trajectories"/"smoke").glob("*.json")]
    completed=[r for r in completed if r["status"]=="completed"]
    windows=sorted(set(r["ordinal"] for r in completed))
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    reference=[truth_metrics(j,max(r["steps"] for r in completed if r["ordinal"]==j),manifest[j]) for j in windows]
    save(HERE/"logs"/"smoke_dynamics_descriptive.json",
         {"scope":"Smoke diagnostics only, recorded tracks sampled after simulation. Real windows deduplicated; generated candidates and seeds pooled descriptively, inferential comparison prohibited.",
          "windows":windows, "rollouts":len(completed), "recorded_WOMD":distribution(reference),
          "generated":distribution([r["metrics"] for r in completed])})


if __name__=="__main__":
    main()
