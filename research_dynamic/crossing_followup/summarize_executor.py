"""Compare continuous execution with the original and background-only arms."""
import csv
import json
from pathlib import Path
from summarize import counts, read, BASE, NEW

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def main():
    arms={}
    for arm in "ABCDEF":
        folder = BASE if arm in "AB" else NEW if arm in "CD" else HERE/"continuous_rollouts"
        records=[(read(p),p) for p in sorted(folder.glob(f"E3_*_{arm}.json"))]
        assert len(records)==12,(arm,len(records))
        arms[arm]=counts(records)
    gate = len(arms["E"]["joint_sources"])>=3 and arms["E"]["non_target_collisions"]<=arms["C"]["non_target_collisions"]
    out={"arms":arms,"ranking_eligibility":gate,"ranking_executed":False,"scope":"historical development, 6 source groups, 2 seeds per arm; causal executor ablation, not independent validation"}
    (HERE/"executor_summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    path=HERE/"results.csv"
    labels={"A":"原生","B":"原几何引导","C":"原生+背景可行","D":"几何引导+背景可行",
            "E":"原生+背景可行+连续自车","F":"几何引导+背景可行+连续自车"}
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        tab=csv.writer(stream)
        tab.writerow(["组","配置","回放","原始目标事件","联合合格","联合合格源","非目标接触","运动通过","道路代理通过"])
        for a,r in arms.items():
            tab.writerow([a,labels[a],r["trials"],r["target_event_success"],r["joint_proxy_success"],len(r["joint_sources"]),
                         r["non_target_collisions"],r["background_kinematic_valid"],r["road_valid_proxy"]])
    for a,r in arms.items():
        print(a,r["target_event_success"],r["joint_proxy_success"],r["non_target_collisions"],r["background_kinematic_valid"],len(r["joint_sources"]),r["guard_failure_counts"])
    print("Target rank gate:",gate)
if __name__=="__main__":
    main()
