from full_audit import F,P,plan,load,table,dump,pools,np,key
from collections import defaultdict,Counter
from scipy.stats import binomtest
from itertools import product
arms=["native","control","tilt","brake","long","extend"]
modes=["M"+str(i) for i in range(6)]
def summarize(group,rows):
    d=dict(method=group,n=len(rows),windows=len(set(x["sid"] for x in rows)),failed=sum(not x["measured"] for x in rows))
    for v in ["eligible","t0","dynamic","ego_dynamic","terminal_hit","kin","other","road","edge_supported","hit_yield","confirmed_hit","hit_unknown","event_yield","valid_yield","E1_unknown","low_ttc","both_edges"]:
        values=[x[v] for x in rows if x.get(v)!=None]
        d[v]=sum(values);d[v+"_n"]=len(values)
    for v in ["min_dist","jerk95","steps","wall_s"]:
        vals=[x[v] for x in rows if x.get(v)!=None]
        d[v+"_median"]=float(np.median(vals)) if vals else None
    return d
def stats(a,b,k):
    assert len(a)==len(b)
    groups=defaultdict(list);won=lost=0
    for x,y in zip(a,b):
        assert x['sid']==y['sid'] and x['s']==y['s']
        if x.get(k)==None or y.get(k)==None:continue
        delta=float(x[k])-float(y[k]);groups[x["sid"]].append(delta)
        won+=delta>0;lost+=delta<0
    vals=np.array([np.mean(v) for v in groups.values()])
    if not len(vals):return dict(windows=0,paired=0)
    rng=np.random.default_rng(plan["old"]["stats"]["seed"])
    mean=vals.mean()
    boot=vals[rng.integers(0,len(vals),(4000,len(vals)))].mean(1)
    signed=(rng.choice([-1,1],(4000,len(vals)))*vals).mean(1)
    p=(1+int(np.sum(abs(signed)>=abs(mean)-1e-12)))/4001
    return dict(windows=len(vals),paired=sum(map(len,groups.values())),only_a=won,only_b=lost,delta=mean,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=p,uninformative=bool(np.all(vals==0)))
def main():
    rows=load(F/"all_runs.json")
    assert len(rows)==796 and len({key(x) for x in rows})==796
    native={(x["sid"],x["s"],x["i"]):x for x in rows if x["arm"]=="native"}
    assert len(native)==576
    order=sorted((x["sid"],x["s"],x["i"]) for x in rows if x["arm"]=="control")
    assert set(order)=={k for k,x in native.items() if x["eligible"] and not x["static_overlap"]}
    groups={"native":[native[k] for k in order]}
    for arm in arms[1:]:
        index={(x['sid'],x['s'],x['i']):x for x in rows if x["arm"]==arm}
        assert set(index)==set(order)
        groups[arm]=[index[k] for k in order]
    groups.update({m:[native[sid,s,pools[sid,s]["methods"][m]["chosen_id"]] for sid,s in sorted(pools)] for m in modes})
    summaries={k:summarize(k,v) for k,v in groups.items()}
    summaries["all_native"]=summarize("all_native",list(native.values()))
    table(F/"summary.csv",list(summaries.values()));dump(F/"summary.json",summaries)
    table(F/"selectors.csv",[dict(selector=m,**x) for m in modes for x in groups[m]])
    pairs=[]
    for methods,keys in [([("M5",m) for m in modes[:-1]],["t0","dynamic","ego_dynamic","kin","road","edge_fraction","hit_yield","event_yield","valid_yield","other"]),([("extend","long"),("extend","tilt"),("long","brake"),("brake","control"),("control","native")],["hit_yield","confirmed_hit","event_yield","valid_yield","other","kin","road","low_ttc","min_dist","jerk95"])]:
        for k in keys:
            family=[dict(a=a,b=b,metric=k,**stats(groups[a],groups[b],k)) for a,b in methods]
            progressive=0
            for i,z in enumerate(sorted((z for z in family if 'p' in z),key=lambda z:z["p"])):
                progressive=min(1,max(progressive,(len(family)-i)*z["p"]));z["holm"]=progressive
            pairs.extend(family)
    table(F/"comparisons.csv",pairs);dump(F/"comparisons.json",pairs)
    windows=[]
    for arm in arms:
        for sid in sorted(set(x['sid'] for x in groups[arm])):
            sub=[x for x in groups[arm] if x['sid']==sid]
            windows.append(dict(sid=sid,o=sub[0]['o'],**summarize(arm,sub)))
    table(F/"by_window.csv",windows)
    print("failures",len([x for x in rows if not x['measured']]))
    for k,d in summaries.items():print(k,*[d[v] for v in ['n','hit_yield','event_yield','other','kin','road','road_n','confirmed_hit']])
if __name__=="__main__":main()
