from fresh_audit import *
from fresh_motion import motion
from scipy.stats import binomtest
from collections import Counter
import pickle
arms=load(F/"design.json")["arms"]
def analyze():
    for file,h in plan["files"].items():assert sha(Path(file))==h
    main()
    runs=load(F/"all_runs.json")
    cohorts=load(F/"cohort.json")
    assert len(runs)==len(arms)*len(pools)
    matrix={arm:[x for x in runs if x["arm"]==arm] for arm in arms}
    assert all([x["sid"] for x in entries]==[x["sid"] for x in matrix["native"]] for entries in matrix.values())
    assert all(x["measured"] and not x["t0"] and x["status"]=="completed" and not x["eval_error"] for x in runs)
    motion()
    summary=[];pairs=[]
    rng=np.random.default_rng(261219)
    n=len(pools);idx=rng.integers(n,size=(20000,n))
    for arm,m in matrix.items():
        vals={k:sum(bool(x[k]) for x in m) for k in ["hit","confirmed_hit","other","kin","event_yield","valid_yield","E1_unknown","both_edges","low_ttc","terminal_offroute","dynamic","ego_dynamic","terminal_hit"]}
        ci=binomtest(vals["hit"],n).proportion_ci()
        summary.append(dict(arm=arm,n=n,**vals,hit_pct=100*vals["hit"]/n,lo=100*ci.low,hi=100*ci.high,
            road_violation=sum(x["road"] is True for x in m),road_unknown=sum(x["road"] is None for x in m),
            hit_unknown=sum(x["hit_unknown"] for x in m),steps=sum(x["steps"] for x in m),median_steps=float(np.median([x["steps"] for x in m])),ttc_known=sum(x["ttc"] is not None for x in m),median_distance=float(np.median([x["min_dist"] for x in m if x["min_dist"] is not None]))))
    for k in ["hit","confirmed_hit","other","kin","event_yield","valid_yield","low_ttc"]:
        tests=[]
        for arm in arms[:-1]:
            d=np.array([int(bool(x[k]))-int(bool(y[k])) for x,y in zip(matrix["extend"],matrix[arm])])
            w,l=int(sum(d>0)),int(sum(d<0))
            lo,hi=np.percentile(d[idx].mean(1)*100,[2.5,97.5])
            tests.append(dict(metric=k,baseline=arm,wins=w,losses=l,diff_pp=d.mean()*100,lo=lo if w+l else None,hi=hi if w+l else None,p=binomtest(w,w+l).pvalue if w+l else 1.))
        adj=0
        for i,t in enumerate(sorted(tests,key=lambda x:x["p"])):
            adj=min(1,max(adj,t["p"]*(len(tests)-i)));t["holm"]=adj
        pairs.extend(tests)
    table(F/"summary.csv",summary);table(F/"paired.csv",pairs)
    table(F/"selection.csv",[dict(ordinal=z["o"],sid=z["sid"],reason=z["reason"],draws=len(z["batches"])*4,seed=z.get("pool",{}).get("seed"),candidate=z.get("i")) for z in cohorts])
    hist={}
    for split in ["train","val"]:
        names=set(pickle.loads((P.parents[3]/f"metadata/nocturne_{split}_filenames.pkl").read_bytes()))
        hist[split]=[z["o"] for z in cohorts if "pool" in z and f'tfrecord-00003-of-00150_{z["o"]}' in names]
    dump(F/"summary.json",dict(rows=len(cohorts),attempts=sum(len(z["batches"])*4 for z in cohorts),n=n,completed=len(runs),nocturne=hist,reasons=dict(Counter(z["reason"] for z in cohorts)),summary=summary,pairs=pairs))
    print(len(runs),"verified",hist)
if __name__=="__main__":analyze()
