"""Estimate paired scene-bootstrap intervals for the static collision rates."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    scenes = json.loads((HERE / "overlaps_by_scene.json").read_text(encoding="utf-8"))
    assert scenes and len(scenes) == len({row["scene"] for row in scenes})
    rng = np.random.default_rng(3248)
    indices = rng.integers(len(scenes), size=(10000, len(scenes)))
    rates = {}
    observed = {}
    for arm in ("official", "replace", "finetune", "insert"):
        overlap = np.array([scene[arm]["overlaps"] for scene in scenes])
        vehicles = np.array([scene[arm]["vehicles"] for scene in scenes])
        assert ((0 <= overlap) & (overlap <= vehicles)).all()
        observed[arm] = 100 * overlap.sum() / vehicles.sum()
        rates[arm] = 100 * overlap[indices].sum(axis=1) / vehicles[indices].sum(axis=1)
    comparisons = {}
    for a, b in (("replace", "official"), ("insert", "official"), ("insert", "finetune")):
        comparisons[f"{a}_minus_{b}"] = {"delta_pp": float(observed[a] - observed[b]),
                                        "paired_scene_ci95_pp": np.quantile(rates[a] - rates[b], [0.025, 0.975]).tolist()}
    (HERE / "collision_uncertainty.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    path = HERE / "RESULTS.md"
    current = path.read_text(encoding="utf-8").split("\n## 碰撞率差值")[0]
    lines = ["", "## 碰撞率差值", "",
             "百分比之差以百分点表示。区间来自 1 万次场景级配对重采样，仅反映这一批样本的抽样不确定性。",
             "", "| 比较 | 差值（百分点） | 95%区间 |", "|---|---:|---:|"]
    for name, value in comparisons.items():
        lo, hi = value["paired_scene_ci95_pp"]
        lines.append(f"| {name} | {value['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    path.write_text(current + "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(comparisons), flush=True)


if __name__ == "__main__":
    main()
