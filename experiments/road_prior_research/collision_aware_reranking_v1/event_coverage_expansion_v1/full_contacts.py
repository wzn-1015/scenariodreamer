from full_stats import *
from full_audit import corners,Polygon
from pathlib import Path
from scipy.stats import beta
def main():
    runs=load(F/"all_runs.json");rows=[]
    for x in runs:
        if x["arm"]=="native" and not x.get("hit"):continue
        rec=load(F/"index"/(key(x)+".json"))
        with np.load(Path(rec["source"]).with_suffix(".npz")) as z:
            tr=z["states"];vis=z["visible"]
        j=pools[x["sid"],x["s"]]["candidates"][x["i"]]["e1_target"]["target"]
        result=dict(method=x["arm"],ordinal=x["o"],seed=x["s"],candidate=x["i"],observed_frames=int(vis[:,j].sum()),interpolated_hit=False,first_frame=None,area=None,rel_speed=None)
        for k in range(len(tr)):
            if not vis[k,j]:continue
            start=tr[k,[j,-1]]
            steps=5 if k+1<len(tr) and vis[k+1,j] else 1
            if steps==5:
                delta=tr[k+1,[j,-1]]-start
                delta[:,4]=np.angle(np.exp(1j*delta[:,4]))
            for l in range(steps):
                state=start if l==0 else start+l/5*delta
                a,b=state
                if np.linalg.norm(a[:2]-b[:2])>sum(np.linalg.norm(q[5:7])/2 for q in state):continue
                u,v=[Polygon(corners(*q[:2],*q[4:7])) for q in state]
                area=u.intersection(v).area
                if area>plan["old"]["static_geometry_overlap_area_m2"]:
                    result["interpolated_hit"]=True
                    if l==0 and result["first_frame"] is None:
                        result.update(first_frame=k,area=area,rel_speed=float(np.linalg.norm(a[2:4]-b[2:4])))
        assert (result["first_frame"]!=None)==x["hit"]
        rows.append(result)
    table(F/"contact_times.csv",rows);dump(F/"contact_times.json",rows)
    print([(x['method'],x['ordinal'],x['first_frame'],x['rel_speed']) for x in rows if x["interpolated_hit"]])
if __name__=="__main__":main()
