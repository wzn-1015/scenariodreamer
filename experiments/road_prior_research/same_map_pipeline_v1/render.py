"""Render the fixed pipeline and aligned scene panels without sampling again."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

from map_adapter import ACQUISITION, HERE, Frame, original_map, read_scenario


def architecture():
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 4.7))
    ax.axis("off")
    def box(x, y, w, title, tint):
        ax.add_patch(FancyBboxPatch((x, y), w, .82, boxstyle="round,pad=.08", ec=tint, fc="#f8fafb"))
        ax.text(x + w / 2, y + .41, title, ha="center", va="center", fontsize=10)
    def arrow(x, y, u, v):
        ax.annotate("", xy=(u, v), xytext=(x, y), arrowprops={"arrowstyle": "->", "color": "#475569"})
    box(.2, 2.05, 2.0, "One WOMD window\nOriginal map + current frame", "#2563a3")
    box(3.0, 3.05, 2.5, "Native lane graph + crop\nCurrent-frame object token count", "#2563a3")
    box(6.15, 3.05, 2.2, "Frozen AE and DiT\nNative lane-conditioned draw", "#2563a3")
    box(9.04, 3.05, 2.7, "Decode and invert SE(2)\nGenerated boxes in WOMD XY", "#2563a3")
    box(3.0, 1.13, 2.5, "Observed boxes + typed spans\nReference lane and Frenet frame", "#187467")
    box(7.42, 1.13, 3.4, "Common original-map evaluator\nG0 • G1 • G2 • G2-shuffle", "#187467")
    arrow(2.27, 2.52, 2.92, 3.33)
    arrow(2.27, 2.44, 2.92, 1.69)
    arrow(5.58, 3.46, 6.07, 3.46)
    arrow(8.43, 3.46, 8.96, 3.46)
    arrow(10.3, 2.96, 10.3, 2.03)
    arrow(5.58, 1.54, 7.34, 1.54)
    ax.text(.2, 4.37, "WOMD → Scenario Dreamer → same-map evaluation", fontsize=17, weight="bold")
    ax.text(.25, .46, "The generation branch uses the current frame for token count. Boundary semantics enter the evaluator.", fontsize=10)
    fig.savefig(HERE / "architecture.png", dpi=180)
    plt.close(fig)


def render(metrics):
    selection = json.loads((HERE / "SCENE_SELECTION.json").read_text(encoding="utf-8"))["selected"]
    manifest = json.loads((ACQUISITION / "RECORD_MANIFEST.json").read_text(encoding="utf-8"))
    scene = read_scenario(manifest["records"][selection["record_index"]])
    lanes, boundaries = original_map(scene)
    frame = Frame(np.array(metrics["model_frame_origin_world"]), metrics["model_rotation_rad"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.065, right=.98, top=.87, bottom=.18, wspace=.1)
    for ax, key, title in zip(axs, ("real", "generated"), ("Observed vehicles", "Frozen-model vehicles")):
        overlap_ids = {i for pair in metrics["footprint_overlaps"][key] for i in pair["ids"]}
        for k, lane in lanes.items():
            ax.plot(*frame.forward(lane.points).T, color="#213c60" if k == selection["reference_lane_id"] else "#b0b8c1",
                    linewidth=1.15 if k == selection["reference_lane_id"] else .7, zorder=1)
        for points, kind in boundaries.values():
            is_edge = kind.startswith("road_edge/")
            ax.plot(*frame.forward(points).T, color="#b35d29" if is_edge else "#ad9464",
                    linestyle="-" if is_edge else "--", linewidth=.95 if is_edge else .7, alpha=.78, zorder=2)
        for row in metrics[f"{key}_rows"]:
            valid = row["g1"] is not None
            color = "#117a7c" if valid else "#744cb5"
            overlap = row["id"] in overlap_ids
            ax.add_patch(Polygon(frame.forward(row["corners_world"]), closed=True, facecolor=color,
                                 edgecolor="#a92f4a" if overlap else "#0f172a",
                                 lw=1.7 if overlap or row["ego"] else .45, alpha=.86, zorder=3))
        ax.set(xlim=(-32, 32), ylim=(-32, 32), aspect="equal", xlabel="Model-frame x (m)",
               title=f"{title} · {metrics[key]['vehicles']} total, {metrics[key]['supported_boxes']} boundary-supported")
        ax.grid(alpha=.17)
    axs[0].set_ylabel("Model-frame y (m)")
    fig.suptitle(f"Same original WOMD map · {metrics['scenario_id']} · frame {metrics['frame']}",
                 fontsize=16, weight="bold", y=.95)
    legend = [
        Line2D([], [], color="#213c60", label="Reference centerline"),
        Line2D([], [], color="#b35d29", label="Road edge"),
        Line2D([], [], color="#ad9464", ls="--", label="Road line"),
        Line2D([], [], color="#117a7c", lw=5, label="Supported vehicle"),
        Line2D([], [], color="#744cb5", lw=5, label="Vehicle without scored boundary support"),
        Line2D([], [], color="#a92f4a", lw=1.7, label="Intersecting vehicle footprints"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, .025))
    fig.savefig(HERE / "real_vs_generated_scene.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    metrics_file = HERE / "smoke_metrics.json"
    if metrics_file.is_file():
        render(json.loads(metrics_file.read_text(encoding="utf-8")))
