"""Build the historical evidence index and three-line tables from archived outputs."""

import hashlib
import html
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "experiments"
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(out, title, columns, rows):
    def cells(tag, values):
        return "<tr>" + "".join(
            f"<{tag}>{html.escape(str(value))}</{tag}>" for value in values
        ) + "</tr>"

    out.append(f"<h2>{html.escape(title)}</h2><table><thead>")
    out.append(cells("th", columns) + "</thead><tbody>")
    out.extend(cells("td", row) for row in rows)
    out.append("</tbody></table>")


def save_html(path, title, tables):
    start = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>{title}</title><style>
body{{font:15px system-ui;margin:2rem;color:#20252a}}
table{{border-collapse:collapse;border-block:2px solid;margin:1rem 0 2rem}}
thead{{border-bottom:1px solid}} th,td{{padding:.35rem .65rem;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
</style><h1>{title}</h1>"""
    path.write_text(start + "\n".join(tables) + "</html>", encoding="utf-8")


def main():
    index, panels = {}, []

    def include(path):
        name = path.relative_to(ROOT).as_posix()
        content = path.read_bytes()
        record = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        if path.suffix == ".json":
            record["data"] = read(path)
        index[name] = record
        return record.get("data")

    for suffix in ("geometry", "vehicle_residual", "scalar_matched", "posterior", "latent_calibration"):
        folder = EXP / f"road_prior_{suffix}"
        result = include(folder / "summary.json")
        completion = include(folder / "completion.json")
        assert completion["complete"] and completion["paired_sources_per_seed"] == 500
        arms = tuple(next(iter(result.values())))
        table(panels, f"{suffix} · 500 开发源 × 3 固定训练种子",
              ("指标", *arms), (
                  (metric, *(f'{values[arm]["mean"]:.7g} ± {values[arm]["std_between_training_seeds"]:.3g}'
                             for arm in arms))
                  for metric, values in result.items()
              ))
        for file in sorted(folder.glob("*.json")):
            if file.name not in {"summary.json", "completion.json"}:
                include(file)
        include(folder / "three_line_table.html")
        for path in sorted((folder / "training").glob("*.json")):
            include(path)
        for path in sorted(folder.glob("*.log")):
            include(path)
        for seed in range(3):
            seed_dir = folder / f"static_seed{seed}"
            manifest = include(seed_dir / "scene_manifest.json")
            assert len({row["scene"] for row in manifest["sources"]}) == 500
            assert len(include(seed_dir / "reference_manifest.json")) == 500
            for name in ("protocol.json", "static_metrics.json", "supplementary_road_metrics.json"):
                include(seed_dir / name)
        intervals = index[(folder / "road_paired_intervals.json").relative_to(ROOT).as_posix()]["data"]
        table(panels, f"{suffix} · 道路配对区间", ("对比", "归档区间"),
              ((key, json.dumps(value, ensure_ascii=False)) for key, value in intervals["contrasts"].items()))

    baseline = ROOT / "runs/autodl_baseline/cloud-results"
    for name in ("baseline_static_metrics.json", "official_closed_loop.json", "vector_static_metrics.json",
                 "vector_static_uncertainty.json", "vector_training.json", "road_prior_three_line_table.html"):
        result = include(baseline / name)
        if result is not None:
            table(panels, f"历史云端归档 · {name}", ("字段", "值"), result.items())
    for name in ("takeover_summary.json", "takeover_three_line_table.html", "response_drift_seed0.json"):
        include(RESEARCH / name)
    include(RESEARCH / "equal_step_training.log")
    for folder in sorted(RESEARCH.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(("bounded_", "equal_", "generated_", "lateral_")):
            continue
        for pattern in ("completion.json", "three_line_table.html", "*intervals.json", "protocol.json",
                        "results.json", "seed[0-2].json"):
            for path in folder.glob(pattern):
                include(path)
    for name in ("road_prior_full_eval", "road_prior_generation_eval", "road_prior_l2o",
                 "road_prior_l2o_v2", "road_prior_l2o_v3", "road_prior_l2o_placement"):
        for pattern in ("protocol.json", "*metrics.json", "results.json", "baseline*.json",
                        "*uncertainty.json", "progress.json"):
            for path in (EXP / name).glob(pattern):
                include(path)

    takeover = read(RESEARCH / "takeover_summary.json")
    fixed_arms = tuple(next(iter(takeover["static"].values())))
    table(panels, "固定步数 · 64 开发验证源", ("指标", *fixed_arms),
          ((metric, *(values[arm] for arm in fixed_arms)) for metric, values in takeover["static"].items()))
    table(panels, "固定训练 1000 步 · 32 场景共享扰动", ("指标", "读数"),
          takeover["response"]["summary"].items())
    table(panels, "64 场景限幅投影配对区间", ("字段", "读数"), takeover["projection_intervals"].items())
    spacing = read(RESEARCH / "lateral_spacing_validation/completion.json")
    arms = tuple(spacing["arms"])
    table(panels, "横偏、间距、受限潜变量 · 64 开发验证源",
          ("指标", *arms), ((metric, *(f"{spacing['arms'][arm][metric]:.7g}" for arm in arms))
                            for metric in spacing["arms"]["official"]))
    spacing_ci = read(RESEARCH / "lateral_spacing_validation/paired_intervals.json")["arms"]
    table(panels, "横偏、间距与潜变量 · 64 场景的配对区间", ("方法", "区间及连续间距"),
          spacing_ci.items())
    sparse = read(RESEARCH / "lateral_sparse_validation/completion.json")
    arms = tuple(sparse["arms"])
    table(panels, "每场最多处理两车 · 64 开发验证源", ("指标", *arms),
          ((metric, *(sparse["arms"][arm][metric] for arm in arms))
           for metric in sparse["arms"]["official"]))
    table(panels, "每场最多处理两车 · 配对区间", ("对照", "中心线距离差区间"),
          sparse["recovered_road_delta_ci95_m"].items())
    print("Archived files", len(index))
    (HERE / "historical_evidence.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    save_html(HERE / "historical_three_line.html", "历史实验三线表", panels)


if __name__ == "__main__":
    main()
