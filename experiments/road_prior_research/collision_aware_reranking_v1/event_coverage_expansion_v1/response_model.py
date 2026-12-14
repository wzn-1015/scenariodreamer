from pathlib import Path
from math import sqrt
import json,hashlib
Q=Path(__file__).resolve().parent/"e1_v2"
def predict(t,reactive):
    g=t["initial_gap_m"]
    u=t["initial_ego_speed_mps"]
    v=t["initial_target_speed_mps"]
    margins=[]
    for k in range(13):
        if reactive:
            demand=1+1.5*u+u*(u-v)/(2*sqrt(12))
            a=max(-8,min(8,2*(1-(u/15)**4-(demand/max(g,1))**2)))
        else:a=0 if k<10 else -3
        un=max(0,u+.1*a)
        vn=max(0,v-.5)
        g+=.05*(vn+v-un-u)
        v,u=vn,un
        if k>=2:margins.append(g-1.5*max(0,u-v))
    return dict(speed13=u,gap13=g,min_margin=min(margins))
if __name__=="__main__":
    plan=json.loads((Q/"plan.json").read_text())
    preds={}
    for task in plan["tasks"]:
        t=task["pool"]["candidates"][task["i"]]["e1_target"]
        preds[str(task["ordinal"])]={key:predict(t,b) for key,b in [("delay",False),("idm",True)]}
    out=dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),primary="absolute ego speed error at t=1.3s under brake arm",secondary="minimum TTC margin error over 0.3-1.3s when all frames on same route and gap positive",predictions=preds)
    f=Q/"predictions.json"
    if f.exists():assert json.loads(f.read_text())==out
    else:f.write_text(json.dumps(out,indent=2))
