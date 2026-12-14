"""Compute independent, original-record-cluster intervals for differences in tails."""

import csv
import json
from pathlib import Path

import numpy as np

from diagnose import cluster, save_html, table


HERE = Path(__file__).resolve().parent
READOUTS = {
    "centerline_m": .95, "lateral_offset_m": .95, "footprint_left_extent_m": .95,
    "footprint_right_extent_m": .95, "same_polyline_front_gap_m": .05,
}


def bootstrap(rows, key, q, source_name, seed):
    groups, group_index = np.unique([source_name(row["source"]) for row in rows], return_inverse=True)
    has_value = np.array([bool(row[key]) for row in rows])
    values = np.array([float(row[key]) for row in rows if row[key]])
    order = np.argsort(values)
    values, ordered_groups = values[order], group_index[has_value][order]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    samples = []
    for w in np.array_split(weights, 20):
        cumulative = np.cumsum(w[:, ordered_groups], axis=1)
        rank = q * (cumulative[:, -1] - 1)
        assert np.all(rank >= 0)
        rank_floor = np.floor(rank).astype(int)
        li = (cumulative <= rank_floor[:, None]).sum(axis=1)
        ui = (cumulative <= np.ceil(rank).astype(int)[:, None]).sum(axis=1)
        mix = rank - rank_floor
        samples.extend(values[li] * (1 - mix) + values[ui] * mix)
    return float(np.quantile(values, q)), np.asarray(samples)


def main():
    arms = {"official": [], "real": []}
    with (HERE / "vehicle_observations.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] in arms:
                arms[row["arm"]].append(row)
    metrics = {}
    for key, q in READOUTS.items():
        gen, g_boot = bootstrap(arms["official"], key, q, str, 8230)
        ref, r_boot = bootstrap(arms["real"], key, q, cluster, 8231)
        metrics[key] = {"quantile": q, "official": gen, "reference": ref, "difference_m": gen - ref,
                        "difference_ci95_m": np.quantile(g_boot - r_boot, [.025, .975]).tolist()}
    (HERE / "tail_intervals.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    panels = []
    table(panels, "官方生成减真实，独立原始场景重采样", ("指标", "分位", "差 m", "点态 95% CI m"),
          ((m, d["quantile"], f'{d["difference_m"]:.3f}',
            f'[{d["difference_ci95_m"][0]:.3f}, {d["difference_ci95_m"][1]:.3f}]')
           for m, d in metrics.items()))
    save_html(HERE / "tail_three_line.html", "尾部分位差", panels)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
