from fresh_audit import *
import closed_pilot as c
from scipy.stats import binomtest
rows=load(F/"all_runs.json")
records={x["record_index"]:x for x in load(F/"rows.json")}
results=[]
for o in sorted(set(x["o"] for x in rows)):
    group=[x for x in rows if x["o"]==o]
    length=min(x["steps"] for x in group)+1
    geo=c.map_input(records[o])[0]
    route=c.Route(geo["route"])
    for x in group:
        src=Path(load(F/"index"/(key(x)+".json"))["source"])
        j=load(src)["target"]["target"]
        with np.load(src.with_suffix(".npz")) as z:
            a=z["states"];v=z["visible"]
        gap,_,same,ttc,_=c.projected_claim(a[:,-1],a[:,j],v[:,j],route)
        speed=np.linalg.norm(a[:,:,2:4],axis=2)
        def metrics(t):
            e=False
            for k in range(t-3):
                if not (same[k:k+4].all() and gap[k]>0 and (speed[k,j]-speed[k+3,j])/(3*.1)>=3):continue
                end=min(t,k+11)
                contact=x["hit"] and end==len(a) and k<len(a)-1
                response=(np.diff(speed[k:end,-1])/.1<=-1).any()
                e|=bool(((ttc[k+1:end]<=1.5).any() or contact) and (response or contact))
            return bool(x["hit"] and t==len(a)),bool((ttc[:t]<=1.5).any()),e
        assert metrics(len(a))==(x["hit"],x["low_ttc"],x["event_yield"])
        hit,low,e=metrics(length)
        results.append(dict(o=o,arm=x["arm"],common=length-1,hit=hit,low=low,event=e))
table(F/"common.csv",results)
for arm in dict.fromkeys(x["arm"] for x in results):
    print(arm,[sum(x[k] for x in results if x["arm"]==arm) for k in ["hit","low","event"]])
