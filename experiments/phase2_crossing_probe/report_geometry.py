"""Report paired uncertainty for the frozen LDM output-screening pilot."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import binomtest

from audit_generated import BASELINE, OFFICIAL, SEED, mh
from probe_model import HERE, ROOT, load_scene


METRICS = {
    "nearest_dist_jsd": (0, 50, 1, 10),
    "lat_dev_jsd": (0, 1.5, 0.1, 10),
    "ang_dev_jsd": (-200, 200, 5, 100),
    "length_jsd": (0, 25, 0.1, 100),
    "width_jsd": (0, 5, 0.1, 100),
    "speed_jsd": (0, 50, 1, 100),
}


def summarize_scene(scene):
    vehicles = scene["vehicles"]
    lanes = mh.resample_lanes(scene["lanes"], num_points=100)
    onroad = mh.get_onroad_vehicles(vehicles, lanes)
    values = (mh.get_nearest_dists(vehicles) if len(vehicles) > 1 else [],
              mh.get_lateral_devs(onroad, lanes) if len(onroad) else [],
              mh.get_angular_devs(onroad, lanes) if len(onroad) else [],
              mh.get_lengths(vehicles), mh.get_widths(vehicles), mh.get_speeds(vehicles))
    histograms = {}
    for (key, (low, high, step, _)), value in zip(METRICS.items(), values):
        histograms[key] = np.histogram(np.clip(value, low, high), bins=np.arange(low, high + step, step))[0]
    connection_errors = np.array([np.linalg.norm(scene["lanes"][a, -1] - scene["lanes"][b, 0])
                                  for a, b in scene["G"].edges()])
    return histograms, {
        "collision_rate": (round(mh.compute_collision_rate([scene]) * len(vehicles)), len(vehicles)),
        "route_length_mean": (mh.compute_route_length([scene])[0], 1),
        "endpoint_dist_mean": (connection_errors.sum(), len(connection_errors)),
    }


def main():
    folder = HERE / "phase3_geometry_pilot"
    pilot = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    groups = list(zip(*pilot["paired_files"]))
    reference = pilot["reference_waymo_test_files"]
    rng = np.random.default_rng(SEED)
    n = len(reference)
    w = rng.multinomial(n, np.full(n, 1 / n), size=10_000).astype(np.float32)
    weights = np.vstack((np.ones(n, dtype=np.float32), w))
    test = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    data = []
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        for files, root, dataset in ((groups[0], OFFICIAL, "waymo"), (groups[1], OFFICIAL, "waymo"),
                                     (reference, test, "waymo_gt")):
            data.append([summarize_scene(mh.convert_data_to_unified_format(load_scene(root / name), dataset))
                         for name in files])
    results = {}
    for key, (_, _, _, multiplier) in METRICS.items():
        count = [weights @ np.stack([row[0][key] for row in group]).astype(np.float32) for group in data]
        values = [multiplier * jensenshannon(arm, count[2], axis=1) ** 2 for arm in count[:2]]
        results[key] = values
    for key, multiplier in (("collision_rate", 100), ("route_length_mean", 1), ("endpoint_dist_mean", 1)):
        samples = [weights @ np.array([row[1][key] for row in group]) for group in data[:2]]
        results[key] = [multiplier * sample[:, 0] / sample[:, 1] for sample in samples]

    lines = [
        "# Phase 3 · 官方 LDM 缓存的几何筛选",
        "",
        f"固定种子 {SEED}。从 50,000 个官方初态中预抽 {pilot['pool']:,} 个，分成独立候选半池。"
        f"按车道数、参与者数及地图类别精确匹配，共 {n} 对。几何组要求至少一个二维中心线横穿。"
        "真实性以相同的 Waymo 测试参考度量，区间为按配对场景重采样的 95% bootstrap。",
        "",
        "| 指标 | 原版抽样 | 几何筛选 | 筛选 − 原版（95% CI） |",
        "|---|---:|---:|---:|",
    ]
    uncertainty = {}
    for key, values in results.items():
        control, selected = values
        np.testing.assert_allclose([control[0], selected[0]],
                                   [pilot["control"][key], pilot["conditioned"][key]], rtol=1e-5)
        delta = selected - control
        lo, hi = np.quantile(delta[1:], [.025, .975])
        uncertainty[key] = {"delta": float(delta[0]), "ci95": [float(lo), float(hi)]}
        lines.append(f"| {key} | {control[0]:.4f} | {selected[0]:.4f} | {delta[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    lo, hi = pilot["coverage_delta_ci95"]
    lines.extend([
        "", f"含交叉场景由 {pilot['control']['crossing_coverage']:.2%} 到 "
        f"{pilot['conditioned']['crossing_coverage']:.2%}，配对增量区间 {lo * 100:.2f}–{hi * 100:.2f} 个百分点。"
        "几何门槛在原版匹配池中已经接近饱和。初态车辆重叠率以车辆为分母。",
        "", "## 200 m IDM 原版回放的探索性分层", "",
        "| 路线车道与其他车道的二维横穿 | 场景 | 碰撞 | 场景碰撞率（精确 95% CI） |",
        "|---|---:|---:|---:|",
    ])
    for key, label in (("no_route_crossing", "无"), ("route_crossing", "有")):
        row = pilot["rollout_strata"][key]
        interval = binomtest(row["collisions"], row["scenes"]).proportion_ci()
        lines.append(f"| {label} | {row['scenes']} | {row['collisions']} | "
                     f"{row['collision_rate']:.2%} [{interval.low:.2%}, {interval.high:.2%}] |")
    lines.extend([
        "", "此处按既有回放分层，组间暴露数严重不平衡。结果仅用于提出下一条可验证假设。",
        "应检验新增道路中与指定路线相关的交叉条件，再用统一闭环协议检验碰撞和真实性。",
        "", "[候选、匹配和原始指标](results.json) · [配对区间](uncertainty.json)",
        "[原版 IDM 逐场景记录](../../../runs/baseline_20261201/idm_seed0_scenes.csv)",
    ])
    (folder / "uncertainty.json").write_text(json.dumps(uncertainty, indent=2) + "\n", encoding="utf-8")
    (folder / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(uncertainty, indent=2), flush=True)


if __name__ == "__main__":
    main()
