"""Render the diagnostic figures and an HTML three-line results table."""

from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

from diagnostics import OUT, load
from map_adapter import ACQUISITION, Frame, original_map, read_scenario


def panels():
    archive = load(OUT / "archive_geometry.json")
    proto = load(OUT / "PILOT_PROTOCOL.json")
    manifest = load(ACQUISITION / "RECORD_MANIFEST.json")
    base = OUT / "runs" / "seed_recheck" / proto["seed_diagnostic"]["scenario_id"]
    observed = load(base / "observed.json")
    frame = Frame(np.array(observed["origin"]), observed["rotation"])
    lanes, boundaries = original_map(read_scenario(manifest["records"][4]))
    panels = [archive["real"]]
    panels.extend(load(base / f"{seed}.json")["metrics"] for seed in proto["pilot_seeds"])
    titles = ["Observed full crop", *map(str, proto["pilot_seeds"])]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, metrics, title in zip(axes, panels, titles):
        collided = {i for pair in metrics["collision_pairs"] for i in pair["ids"]}
        for lane in lanes.values():
            ax.plot(*frame.forward(lane.points).T, c="#98a7ad", lw=.55)
        for points, label in boundaries.values():
            ax.plot(*frame.forward(points).T, c="#af8c64", lw=.7, ls="-" if label.startswith("road_edge") else "--")
        for r in metrics["rows"]:
            hit = r["id"] in collided
            ax.add_patch(Polygon(r["corners_model"], facecolor="#cf5070" if hit else "#147c80", alpha=.84,
                                 edgecolor="#711c38" if hit else "#143a4a", lw=1.0 if hit else .4))
        ax.set(xlim=(-32, 32), ylim=(-32, 32), aspect="equal", xlabel="Ego frame x (m)",
               title=f"{title}\n{metrics['vehicle_count']} vehicles, {metrics['collision_pair_count']} overlapping pairs")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Ego frame y (m)")
    fig.suptitle("Same WOMD map and frame · documented seed recheck", fontsize=15, weight="bold")
    fig.legend(handles=[Line2D([], [], color="#cf5070", lw=5, label="Vehicle in a positive-area overlap")],
               loc="outside lower center", frameon=False)
    fig.savefig(OUT / "figures" / "seed_recheck.png", dpi=170)
    plt.close(fig)


def pilot_plot(summary):
    windows = summary["windows"]
    metric = np.array([[r["total_intersection_m2"] for r in w["generated"]] for w in windows])
    observed = np.array([w["observed_matched"]["total_intersection_m2"] for w in windows])
    fig, ax = plt.subplots(figsize=(9.8, 4.7), layout="constrained")
    x = np.arange(len(windows))
    for column, color, marker in zip(range(3), ["#22638c", "#9e416b", "#df8741"], ["o", "D", "^"]):
        ax.scatter(x + (column - 1) * .16, metric[:, column], c=color, marker=marker,
                   label=str(windows[0]["generated"][column]["seed"]), zorder=3)
    ax.scatter(x, observed, c="#222b39", marker="_", s=135, linewidths=2, label="Observed after admission")
    ax.set(xticks=x, xticklabels=[w["record_index"] for w in windows], xlabel="Original shard record index",
           ylabel="Total vehicle-footprint intersection (m²)", title="Same-map pilot · all 24 generated draws")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(OUT / "figures" / "pilot_intersection_area.png", dpi=180)
    plt.close(fig)


def worst_case():
    failures = [r for r in load(OUT / "failure_cases" / "index.json") if r["kind"] == "pilot" and r["collision_pairs"]]
    if not failures:
        return
    case = max(failures, key=lambda r: max(pair["area_geos_m2"] for pair in r["collision_pairs"]))
    pair = max(case["collision_pairs"], key=lambda p: p["area_geos_m2"])
    run = load(OUT / case["source"])
    vehicle = [r for r in run["metrics"]["rows"] if r["id"] in pair["ids"]]
    from shapely.geometry import Polygon as GeosPolygon
    inter = GeosPolygon(vehicle[0]["corners_model"]).intersection(GeosPolygon(vehicle[1]["corners_model"]))
    fig, ax = plt.subplots(figsize=(6.4, 5.3), layout="constrained")
    for r, color in zip(vehicle, ["#157e83", "#da774d"]):
        ax.add_patch(Polygon(r["corners_model"], facecolor=color, edgecolor=color, alpha=.53,
                             label=f"Token {r['id']}"))
        ax.scatter(*r["model_xy"], color=color, s=16, marker="x", zorder=5)
    ax.add_patch(Polygon(np.asarray(inter.exterior.coords), facecolor="#942344", alpha=.75, label="Intersection"))
    bounds = np.asarray([r["corners_model"] for r in vehicle]).reshape(-1, 2)
    ax.set(xlim=(bounds[:, 0].min() - .7, bounds[:, 0].max() + .7),
           ylim=(bounds[:, 1].min() - .7, bounds[:, 1].max() + .7), aspect="equal",
           title=f"Largest Pilot overlap · record {run['record_index']}, seed {run['seed']}\n"
                 f"Intersection {pair['area_geos_m2']:.3f} m²",
           xlabel="Ego-frame x (m)", ylabel="Ego-frame y (m)")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(OUT / "failure_cases" / "largest_overlap.png", dpi=170)
    plt.close(fig)


LABELS = {
    "vehicle_count": "车辆数",
    "collision_scenario": "场景交叠率",
    "collision_pair_rate": "无序车对交叠比例",
    "official_circle_implicated_fraction": "官方圆代理涉事车辆比例",
    "total_intersection_m2": "总交叠面积（m²）",
    "maximum_intersection_m2": "最大单对面积（m²）",
    "minimum_vehicle_gap_m": "场景最小车身间距（m）",
    "centerline_distance_m": "中心线距离（m）",
    "absolute_lateral_offset_m": "绝对横偏（m）",
    "absolute_heading_deviation_rad": "绝对航向偏差（rad）",
    "left_clearance_m": "左净距（m）",
    "right_clearance_m": "右净距（m）",
    "footprint_boundary_clearance_m": "车身较小侧净距（m）",
    "nearest_neighbor_m": "最近邻中心距离（m）",
    "nearest_vehicle_footprint_gap_m": "最近车身间距（m）",
    "front_vehicle_gap_m": "前车净间距（m）",
    "length_m": "车长（m）", "width_m": "车宽（m）", "speed_mps": "速度（m/s）",
    "boundary_support_fraction": "双侧边界覆盖率",
    "crossing_among_supported": "有支持车身的跨线比例",
    "within_strip_area_fraction": "有支持车身的带内面积占比",
}


def render_table():
    outcomes = load(OUT / "paired_bootstrap.json")["primary"]
    body = []
    for key, label in LABELS.items():
        r = outcomes[key]
        numerical = [r["observed_mean"], r["generated_mean"], r["difference"]]
        ci = r["paired_ci95"]
        values = [escape(label), str(r["paired_windows"]), *["NA" if x is None else f"{x:.4f}" for x in numerical],
                  "NA" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"]
        body.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>同图 Pilot 结果</title>
<style>body{font:16px system-ui,sans-serif;margin:40px;color:#162538}table{border-collapse:collapse;border-block:2px solid;text-align:right}thead{border-bottom:1px solid}th,td{padding:7px 16px}th:first-child,td:first-child{text-align:left}caption{text-align:left;padding:0 0 12px;font-size:20px;font-weight:600}p{max-width:780px;color:#475569}</style>
<table><caption>同图 Pilot 与原生筛选口径真车的配对比较</caption>
<thead><tr><th>指标</th><th>窗口数</th><th>真实</th><th>生成</th><th>生成−真实</th><th>配对 95% CI</th></tr></thead>
<tbody>""" + "\n".join(body) + """</tbody></table>
<p>先在同一窗口内平均三个种子的生成指标，再以窗口为单位平均并配对重抽 10,000 次。比例显示为 0–1。边界缺失、车道不确定和缺前车时对应指标为 NA。</p></html>"""
    (OUT / "three_line_table.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    (OUT / "figures").mkdir(exist_ok=True)
    panels()
    pilot_plot(load(OUT / "summary.json"))
    worst_case()
    render_table()
