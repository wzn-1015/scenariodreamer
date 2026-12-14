from bounded_audit import *
import closed_pilot as c
from scipy.stats import binomtest
mass=F.parent/"mass_gated_eval"
rows=load(SOURCE/"all_runs.json")+load(F/"all_runs.json")+load(mass/"all_runs.json")
records={x["record_index"]:x for x in load(SOURCE/"rows.json")}
results=[]
for o in sorted(set(x["o"] for x in rows)):
    group=[x for x in rows if x["o"]==o]
    length=min(x["steps"] for x in group)+1
    geo=c.map_input(records[o])[0]
    route=c.Route(geo["route"])
    for x in group:
        src=Path(load((F if x["arm"].startswith("bounded_") else (mass if x["arm"].startswith("mass_") else SOURCE))/"index"/(key(x)+".json"))["source"])
        j=load(src)["target"]["target"]
        with np.load(src.with_suffix(".npz")) as z:
            a=z["states"];v=z["visible"]
        gap,_,same,ttc,_=c.projected_claim(a[:,-1],a[:,j],v[:,j],route)
        contacts=set()
        if x["hit"]:
            for ix,(state,visible) in enumerate(zip(a,v)):
                if not visible[j] or not visible[-1]:continue
                lead,ego=(Polygon(corners(*state[k,:2],*state[k,4:7])) for k in (j,-1))
                if lead.intersection(ego).area>plan["old"]["static_geometry_overlap_area_m2"]:contacts.add(ix)
            assert contacts
        contact_onsets=contacts-{ix+1 for ix in contacts}
        speed=np.linalg.norm(a[:,:,2:4],axis=2)
        def metrics(t):
            e=False
            for k in range(t-3):
                if not (same[k:k+4].all() and gap[k]>0 and (speed[k,j]-speed[k+3,j])/(3*.1)>=3):continue
                end=min(t,k+11)
                contact=any(k+1<=ix<end for ix in contact_onsets)
                response=(np.diff(speed[k:end,-1])/.1<=-1).any()
                e|=bool(((ttc[k+1:end]<=1.5).any() or contact) and (response or contact))
            return any(0<ix<t for ix in contact_onsets),bool((ttc[:t]<=1.5).any()),e
        assert metrics(len(a))==(x["hit"],x["low_ttc"],x["event_yield"])
        hit,low,e=metrics(length)
        results.append(dict(o=o,arm=x["arm"],common=length-1,hit=hit,low=low,event=e))
table(F/"common.csv",results)
for arm in dict.fromkeys(x["arm"] for x in results):
    print(arm,[sum(x[k] for x in results if x["arm"]==arm) for k in ["hit","low","event"]])


