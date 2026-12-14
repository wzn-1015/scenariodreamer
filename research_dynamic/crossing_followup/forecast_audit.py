"""Compare untrained forecasting signals on historical recorded crossing trajectories."""
import csv
import json
from pathlib import Path
import numpy as np

from audit_crossing import DYN, ROOT, HERE, load, sha

DT=.1
FUTURE=np.arange(26)*DT

def point_occupancy(xy, size, yaw, point):
    offset = point-xy
    u=np.stack((np.cos(yaw),np.sin(yaw)),axis=-1)
    v=u[...,::-1]*[-1,1]
    return (np.abs((offset*u).sum(-1))<=size[...,0]/2)&(np.abs((offset*v).sum(-1))<=size[...,1]/2)

def gap_for(a,b):
    ra,rb=np.flatnonzero(a),np.flatnonzero(b)
    if not len(ra) or not len(rb):
        return None
    if (np.diff(ra)>1).any() or (np.diff(rb)>1).any():
        return None
    return max(0, int(max(ra[0],rb[0])-min(ra[-1],rb[-1])-1))*DT

def ttc_signal(states, xy):
    u=np.stack((np.cos(states[:,4]),np.sin(states[:,4])),axis=-1)
    v=u[:,::-1]*[-1,1]
    axes=np.vstack((u,v))
    radius=(np.abs(axes@u.T)*states[:,5]+np.abs(axes@v.T)*states[:,6]).sum(axis=1)/2
    collision=np.flatnonzero((np.abs((xy[0]-xy[1])@axes.T)<=radius).all(axis=1))
    return float(FUTURE[collision[0]]) if len(collision) else None

def frames_for(row):
    path=ROOT/row["recording"]
    assert sha(path)==row["raw_csv_sha256"]
    start=row["timestamp_ms"]
    actors={role:{} for role in row["pair_track_ids"]}
    with path.open(newline="",encoding="utf-8-sig") as stream:
        for line in csv.DictReader(stream):
            tick=int(line["timestamp_ms"])
            key=line["track_id"]
            if start<=tick<=start+7900 and key in actors:
                actors[key][tick]=[float(line[k]) for k in ("x","y","vx","vy","psi_rad","length","width")]
    return list(actors.values())

def roc_auc(out,key):
    scores=np.array([(-1e9 if v[key] is None else -v[key]) for v in out])
    yes=np.array([v["label"] for v in out],dtype=bool)
    if not yes.any() or yes.all(): return None
    d=scores[yes,None]-scores[None,~yes]
    return float(np.mean((d>0)+.5*(d==0)))

def run():
    lineage={r["source"]:r for r in load(DYN/"audit/interaction_raw_lineage.json")}
    sources=[]
    for case in load(DYN/"audit/pilot_lineage_v2.json")["cases"]:
        if case["event"]!="E3": continue
        key=case["source_key"]
        observed=frames_for(lineage[key])
        point=np.asarray(case["case"]["crossing_xy"])
        trials=[]
        for tick in sorted(set(observed[0])&set(observed[1])):
            if (tick-lineage[key]["timestamp_ms"])%500: continue
            ticks=[tick+int(round(j*1000)) for j in FUTURE]
            if not all(all(t in side for t in ticks) for side in observed): continue
            track=np.asarray([[side[t] for t in ticks] for side in observed])
            states=track[:,0]
            actual=point_occupancy(track[...,:2],track[...,5:7],track[...,4],point)
            forecast_xy=states[:,None,:2]+states[:,None,2:4]*FUTURE[None,:,None]
            pred=point_occupancy(forecast_xy,states[:,None,5:7],states[:,None,4],point)
            actual_gap=gap_for(*actual)
            trials.append({"tick":tick,"label":actual_gap is not None and actual_gap<=1.5,
                           "recorded_pet":actual_gap,"ttc":ttc_signal(states,forecast_xy),"occupancy":gap_for(*pred)})
        sources.append({"source":key,"windows":len(trials),"positive":sum(t["label"] for t in trials),
                        "ttc_auc":roc_auc(trials,"ttc"),"occupancy_auc":roc_auc(trials,"occupancy"),"trials":trials})
    assert len(sources)==6
    (HERE/"recorded_forecast_audit.json").write_text(json.dumps(
        {"scope":"observed future crossing occupancy within 2.5 s, proxy. Overlapping windows, historical sources, no action ranking or training; AUC per source only.",
         "results":sources},indent=2)+"\n",encoding="utf8")
    for s in sources:
        print(s["source"],s["windows"],s["positive"],s["ttc_auc"],s["occupancy_auc"])
if __name__=="__main__":
    run()
