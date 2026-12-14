from pathlib import Path
from collections import Counter
import json,statistics
p=Path(__file__).resolve().parent/"e1_v1"
data=json.loads((p/"audit.json").read_text())
assert len(data)==len({(x["mode"],x["sid"],x["seed"],x["cid"]) for x in data})==76
def summarize(rows):
    return {k:sum(x[k] is True for x in rows) for k in rows[0] if any(isinstance(x[k],bool) for x in rows)}
for mode in ["fresh","pulse","fixed"]:
    a=[x for x in data if x["mode"]==mode]
    print(mode,len(a),summarize(a),Counter(x["repeat"] for x in a),Counter(x["road"] for x in a))
    print("early",sum(x["steps"]<80 for x in a),"decel",statistics.median(x["decel13"] for x in a if x["decel13"] is not None))
    for x in a:
        if x["risk"] or x["event"]:
            print([x[k] for k in "ordinal seed cid score shortest first_brake last_brake first_risk ttc response brake_risk event kin".split()])
    for sel in ["score","shortest","first","M2","M5"]:
        b=[x for x in a if x[sel]]
        print(sel,len(b),[sum(x[k] is True for x in b) for k in ["brake","risk","risk13","event","valid","kin"]])
    print("predicted",[(x["ordinal"],x["cid"],x["ttc"],x["risk13"]) for x in a if x["initial_margin"]<=0])
    if mode!="fresh":
        print("changes",sum(x["changes"] for x in a),min(x["changes"] for x in a))
        print("decel range",min(x["decel13"] for x in a if x["decel13"]!=None),max(x["decel13"] for x in a if x["decel13"]!=None))
for k in ["brake","risk","event","kin","valid"]:
    print(k,Counter((next(y[k] for y in data if y["mode"]=="fresh" and (y["sid"],y["seed"],y["cid"])==(x["sid"],x["seed"],x["cid"])),x[k]) for x in data if x["mode"]=="pulse"))
