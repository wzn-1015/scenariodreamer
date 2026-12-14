"""Reconstruct the stopped first action from fixed geometry without rerunning a simulator."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare import ACQUISITION, ARCHIVE, DT, HERE, load, map_input, save, sha, snapshot_input


def reconstruct(geo, start_xy, travel):
    route = geo["route_lane_indices"]
    g = geo["lanes"]
    lane_i = 0
    j = int(np.linalg.norm(g[route[lane_i]] - start_xy, axis=1).argmin())
    anchor = g[route[lane_i]][j].copy()
    previous = anchor.copy()
    remaining = travel
    while True:
        j += 1
        if j == len(g[route[lane_i]]):
            lane_i += 1
            if lane_i == len(route):
                return anchor, previous
            j = 1
        point = g[route[lane_i]][j]
        d = float(np.linalg.norm(point - previous))
        if d > remaining:
            return anchor, previous + (point - previous) * remaining/d
        remaining -= d
        previous = point


def main():
    failures = list((HERE/"failure_cases").glob("*.json"))
    assert len(failures) == 1
    f = load(failures[0])
    ordinal,sid,s,k = (f[key] for key in ("ordinal","scenario_id","seed","candidate_id"))
    source_row = load(ACQUISITION/"RECORD_MANIFEST.json")["records"][ordinal]
    geo,source,lanes,frame,road = map_input(source_row)
    candidate = load(ARCHIVE/"candidate_cache"/sid/f"{s}.json")["candidates"][k]
    native, error, ids = snapshot_input(candidate, geo, frame)
    trajectory = HERE/"trajectories"/"smoke"/(failures[0].stem+".npz")
    assert sha(trajectory) == f["trajectory_sha256"]
    with np.load(trajectory) as a:
        before, after = a["states"][:,-1]
        act = a["ego_plans"][0]
    assert np.array_equal(native["agents"][-1,0],before)
    anchor, prediction = reconstruct(geo,before[:2],np.linalg.norm(before[2:4])*DT)
    assert np.allclose(prediction,act[:2],atol=1e-12)
    assert np.array_equal(act[:2],after[:2])
    reference = lanes[road["reference_lane"]]
    projection = reference.project(frame.inverse(before[:2]))
    observed_ego = source["tracks"][source["sdc_track_index"]]["states"]
    i = source["current_time_index"]
    observed_delta = np.linalg.norm(np.array([observed_ego[i+1][q]-observed_ego[i][q] for q in ("center_x","center_y")]))
    sdc = {"current_time_index":i,"next_time_index":i+1,
           "elapsed_s":source["timestamps_seconds"][i+1]-source["timestamps_seconds"][i],
           "true_recorded_displacement_m":float(observed_delta),"scope":"post-hoc observed reference; not used by simulator"}
    values = {"initial_cache_se2_error_m":error,"initial_env_state_bitwise_equal":True,
              "generated_position_to_original_lane_distance_m":float(projection[2]),
              "snap_anchor_xy_m":anchor.tolist(),"snap_displacement_from_input_m":float(np.linalg.norm(anchor-before[:2])),
              "expected_forward_step_from_snap_m":float(np.linalg.norm(prediction-anchor)),
              "from_snap_planner_xy_m":prediction.tolist(),"logged_planner_xy_m":act[:2].tolist(),
              "planner_to_next_state_xy_error_m":float(np.max(np.abs(act[:2]-after[:2]))),
              "displacement_m":f["failure"]["displacement_m"], "state_budget_m":f["failure"]["observed_speed_budget_m"],
              "over_budget_m":f["failure"]["displacement_m"]-f["failure"]["observed_speed_budget_m"],
              "actual_nominal_travel_before_snap_m":float(np.linalg.norm(before[2:4])*DT),
              "sdc_observed_reference":sdc}
    save(HERE/"logs"/"stop_causal_diagnosis.json",values)
    (HERE/"figures").mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(6.8,5.4),layout="constrained")
    geom=frame.forward(reference.points)
    ax.plot(*geom.T,color="#587087",lw=2,label="Original reference lane")
    sampled=geo["lanes"][geo["route_lane_indices"][0]]
    ax.scatter(*sampled.T,color="#7395a7",s=24,label="IDM lane samples")
    ax.scatter(*before[:2],s=100,color="#104e62",marker="o",label="Archived start")
    ax.scatter(*anchor,s=85,color="#b6a046",marker="s",label="First-step snap point")
    ax.scatter(*after[:2],s=120,color="#9d2e55",marker="X",label="Executed pose")
    ax.plot([before[0],anchor[0],after[0]],[before[1],anchor[1],after[1]],ls="--",color="#9d2e55",lw=1)
    points=np.vstack((before[:2],after[:2],anchor))
    left=points.min(axis=0)-1.5
    right=points.max(axis=0)+1.5
    ax.set(xlim=(left[0],right[0]),ylim=(left[1],right[1]),aspect="equal",xlabel="Model-frame x (m)",ylabel="Model-frame y (m)",
           title=f"Native IDM first-step discontinuity\nRecord {ordinal}, seed {s}, candidate {k}")
    ax.grid(alpha=.2)
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(1.01,1))
    fig.savefig(HERE/"figures"/"ego_first_step_snap.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
