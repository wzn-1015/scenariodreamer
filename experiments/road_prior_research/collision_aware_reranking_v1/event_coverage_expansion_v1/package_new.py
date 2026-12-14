from fresh_audit import *
from zipfile import ZipFile,ZIP_DEFLATED
a=load(F/"summary.json");m=load(F/"motion.json")
print(m["same_window"]["complete"],sum(x["steps"] for x in a["summary"]))
names=['CtRL-Sim','Motion constraint','RTG + guard','Route Top-32 + guard','Fixed braking','Fixed + guard','Extended + guard']
with (F/"tables.tex").open("w") as f:
    print(r"""% Requires booktabs
\begin{table*}
\centering
\caption{Matched closed-loop evaluation on 35 selected windows from 147 screened. Rates in percent. Contact is with the preassigned lead. Confirmed contacts were zero in all arms. JSD in bits uses 22 matched references.}
\begin{tabular}{lrrrrrrr}
\toprule
Method & Contact & Low TTC & E1 & Other overlap & Kin. pass & Acc. JSD & Jerk JSD \\
\midrule""",file=f)
    for name,z in zip(names,a["summary"]):
        d=m["same_window"]["results"][z["arm"]]
        print(" & ".join([name]+[f"{100*z[k]/35:.2f}" for k in ["hit","low_ttc","event_yield","other","kin"]]+[f"{d[k]['jsd']:.4f}" for k in ["acc","jerk"]])+r" \\",file=f)
    print(r"""\bottomrule
\end{tabular}
\end{table*}""",file=f)
files=[x for x in F.iterdir() if x.suffix in (".md",".json",".csv",".tex") and x.name!="rows.json"]+[F/"logs/runtime.json",P/"new_windows.py",P/"full_run.py"]+list(P.glob("fresh_*.py"))+[P/n for n in ["paired_e1.py","contact_e1.py","guard_e1.py","tilt_e1.py","edge_checks.py","motion_reference.py"]]+[P/"full_dev"/n for n in ["RESULTS_zh.md","tables.tex","all_runs.csv","summary.json","comparisons.csv"]]
for out,items in [("results.zip",files),("traces.zip",list((F/"trajectories/smoke").glob("*"))+list((F/"diag").glob("*.json")))]:
    with ZipFile(F/out,"w",ZIP_DEFLATED) as z:
        for x in items:z.write(x,x.relative_to(P))
    with ZipFile(F/out) as z:assert z.testzip() is None
    print(out,len(items),(F/out).stat().st_size)
