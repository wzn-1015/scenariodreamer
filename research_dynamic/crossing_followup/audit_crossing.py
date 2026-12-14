"""Frozen crossing diagnostics and one-step action support."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pickle
import numpy as np

HERE = Path(__file__).resolve().parent
DYN, ROOT = HERE.parent, HERE.parents[1]
PILOT = DYN / "experiment_results/controller_complementarity"

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def observations(source):
    path = ROOT / source["recording"]
    assert sha(path) == source["raw_csv_sha256"]
    start = source["timestamp_ms"]
    ids = set(source["recording_frame_car_track_ids"]) - set(source["pair_track_ids"])
    tracks = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            tick = int(row["timestamp_ms"])
            if start <= tick <= start+7900 and row["track_id"] in ids and row["agent_type"]=="car":
                tracks[row["track_id"]].append((tick-start, float(row["vx"]), float(row["vy"])))
    samples = []
    for rows in tracks.values():
        states = np.asarray(sorted(rows))
        keep = np.diff(states[:,0]) == 100
        accel = np.linalg.norm(np.diff(states[:,1:],axis=0),axis=1)/.1
        samples.extend(zip(states[1:,0][keep],accel[keep]))
    return np.asarray(samples).reshape(-1,2)

def run():
    cfg = load(DYN/"EXPERIMENT_PROTOCOL.json")["thresholds"]
    limit = cfg["max_kinematic_accel_mps2"]
    lineage = {r["source"]:r for r in load(DYN/"audit/interaction_raw_lineage.json")}
    calls = sorted(PILOT.glob("E3_*.json"))
    assert len(calls)==24
    with (ROOT/"metadata/k_disks_vocab_384_10Hz_seed42.pkl").open("rb") as stream:
        vocab = np.asarray(pickle.load(stream)["V"],dtype=float)
    real, rows = {}, []
    for file in calls:
        m = load(file)
        trace = PILOT/m["trajectory"]
        assert sha(trace)==m["trajectory_sha256"]
        with np.load(trace) as a:
            states, active, obs, tokens = (a[k] for k in ("states","active","observable_transition","action_tokens"))
        valid = active[:-1]&active[1:]
        legacy = obs[:-1]&obs[1:]
        valid[:,[m["target_index"],-1]] = False
        legacy[:,[m["target_index"],-1]] = False
        dv = np.linalg.norm(np.diff(states[...,2:4],axis=0),axis=-1)/.1
        violations = np.argwhere(valid&(dv>limit))
        nxt = np.diff(states[...,:2],axis=0)/.1
        residual = np.linalg.norm(nxt-states[1:,:,2:4],axis=-1)
        supported, support_counts = 0,[]
        for j, actor in violations:
            c,s = np.cos(states[j,actor,4]), np.sin(states[j,actor,4])
            v = vocab[:,:2] @ np.array([[c,s],[-s,c]])/.1
            assert np.allclose(v[int(tokens[j,actor])],states[j+1,actor,2:4],atol=.001)
            good = np.linalg.norm(v-states[j,actor,2:4],axis=1)/.1<=limit
            good &= np.abs(vocab[:,2])/.1<=cfg["max_kinematic_yaw_rad_s"]
            good &= np.linalg.norm(v,axis=1)<=cfg["max_kinematic_speed_mps"]
            support_counts.append(int(good.sum()))
            supported += bool(good.any())
        source=m["source_key"]
        if source not in real:
            real[source]=observations(lineage[source])
        selected=real[source][real[source][:,0]<=(len(states)-1)*100,1]
        rows.append({"trial":file.stem,"source":source,"arm":m["arm"],"frames":len(states),
                     "real_background_steps":len(selected),"real_over":int((selected>limit).sum()),
                     "sim_background_steps":int(valid.sum()),"sim_over":len(violations),
                     "legacy_over":int((legacy&(dv>limit)).sum()),
                     "first_sim_frame":int(violations[0,0]+1) if len(violations) else None,
                     "max_sim_velocity_position_error":float(residual[valid].max()) if valid.any() else None,
                     "sim_max_accel":float(dv[valid].max()) if valid.any() else None,
                     "feasible_violations":supported,
                     "min_supported_tokens":min(support_counts) if support_counts else None})
    out = {"scope":"posthoc, original acceptance unchanged; no policy likelihoods; raw recording comparison by source and time span, not by tracked actor identity","rows":rows,
           "summary":{arm:{"trials":len(a),"sim_failure_trials":sum(x["sim_over"]>0 for x in a),
                           "real_failure_trials":sum(x["real_over"]>0 for x in a),
                           "first_frame_failures":sum(x["first_sim_frame"]==1 for x in a),
                           "sim_background_steps":sum(x["sim_background_steps"] for x in a),
                           "sim_violations":sum(x["sim_over"] for x in a),
                           "sim_violations_with_feasible_token":sum(x["feasible_violations"] for x in a)}
                      for arm in "AB" for a in [[x for x in rows if x["arm"]==arm]]}}
    (HERE/"audit_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out["summary"])

if __name__=="__main__":
    run()
