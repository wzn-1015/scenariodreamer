"""Summarize target validity without rerunning any frozen parent arm."""
import csv
import json
from pathlib import Path
from summarize import counts, read

HERE=Path(__file__).resolve().parent
old=read(HERE/"executor_summary.json")
rows=[(read(x),x) for x in sorted((HERE/"target_feasible_rollouts").glob("E3_*_G.json"))]
assert len(rows)==12
new=counts(rows)
base=old["arms"]["E"]
ready=len(new["joint_sources"])>=3 and new["non_target_collisions"]<=base["non_target_collisions"]
out={"G":new,"E":base,"ranking_eligibility":ready,"ranking_executed":False}
(HERE/"target_feasible_summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
with (HERE/"results.csv").open(encoding="utf-8-sig",newline="") as f:
    prior=list(csv.reader(f))
with (HERE/"results.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerows([row for row in prior if row[0]!="G"])
    w.writerow(["G","E+目标车动作可行",new["trials"],new["target_event_success"],new["joint_proxy_success"],
                len(new["joint_sources"]),new["non_target_collisions"],new["background_kinematic_valid"],new["road_valid_proxy"]])
print(out)
