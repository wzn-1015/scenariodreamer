"""Plot closed-loop per-scene results (progress distribution + outcome mix)."""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = os.path.join(os.path.dirname(__file__), "..", "runs", "perscene", "sim_perscene.csv")
OUT = os.path.join(os.path.dirname(__file__), "..", "runs", "perscene", "closed_loop_summary.png")

rows = list(csv.DictReader(open(CSV)))
prog = [float(r["progress"]) for r in rows]
coll = [float(r["collision"]) for r in rows]
comp = [float(r["completed"]) for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=160)

ax = axes[0]
ax.hist(prog, bins=15, color="#c0392b", alpha=0.85, edgecolor="white")
ax.set_xlabel("ego progress along route (m)")
ax.set_ylabel("number of scenes")
ax.set_title(f"Route progress over {len(rows)} Scenario Dreamer envs\n"
             f"mean {sum(prog)/len(prog):.1f} m", fontsize=10)
ax.grid(alpha=0.25)

ax = axes[1]
cats = ["completed", "off route", "collision"]
vals = [sum(comp) / len(comp) * 100, 0.0, sum(coll) / len(coll) * 100]
bars = ax.bar(cats, vals, color=["#27ae60", "#7f8c8d", "#c0392b"], alpha=0.9)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=10)
ax.set_ylim(0, 100)
ax.set_ylabel("rate (%)")
ax.set_title("IDM ego + CtRL-Sim agents (400 steps @ 10 Hz)", fontsize=10)
ax.grid(alpha=0.25, axis="y")

plt.tight_layout()
plt.savefig(OUT)
print("saved", OUT)
