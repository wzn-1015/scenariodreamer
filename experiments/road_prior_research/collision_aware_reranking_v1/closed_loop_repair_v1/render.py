"""Render trace comparison and E1 pool distribution from saved results."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eligibility import HERE, OLD, read, static


def main():
    figures=HERE/"figures"
    figures.mkdir(exist_ok=True)
    tests=read(HERE/"logs"/"regression.json")["tests"]
    original=OLD/"trajectories"/"smoke"/"57060a0d9b45b9c_261215_0.npz"
    repair=HERE/tests[0]["trace_relative"]
    with np.load(original) as a,np.load(repair) as b:
        old=a["states"][:2,-1,:2]
        new=b["states"][:6,-1,:2]
    snap=np.asarray(read(OLD/"logs"/"stop_causal_diagnosis.json")["snap_anchor_xy_m"])
    fig,ax=plt.subplots(figsize=(8,4.9),layout="constrained")
    for points,c,label in ((np.vstack((old[0],snap,old[1])),"#a14766","Previous execution via snap point"),
                           (new,"#147a82","Continuous executor, first five steps")):
        ax.plot(points[:,1],points[:,0],".-",c=c,ms=8,label=label)
    ax.scatter(old[0,1],old[0,0],s=85,facecolor="white",edgecolor="#1f3650",zorder=4,label="Exact archived t0")
    ax.set(xlabel="Model-frame forward axis (m)",ylabel="Model-frame lateral axis (m)",
           title="Record 89 · frozen seed 261215 · candidate 0")
    ax.grid(alpha=.22)
    ax.legend(loc="best",frameon=False)
    fig.savefig(figures/"ego_continuity_comparison.png",dpi=180)
    plt.close(fig)
    pool=static()["pool_histogram"]
    fig,ax=plt.subplots(figsize=(7,4.3),layout="constrained")
    counts=[pool[str(i)] for i in range(5)]
    bars=ax.bar(range(5),counts,color=["#9ca9b5","#497792","#356580","#356580","#356580"])
    ax.bar_label(bars,padding=3)
    ax.set(xticks=range(5),xlabel="E1-eligible candidates per pool (K = 4)", ylabel="Number of pools",
           title="E1 eligibility in 144 development pools")
    ax.set_ylim(0,max(counts)*1.14)
    fig.savefig(figures/"e1_pool_counts.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
