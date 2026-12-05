"""Plot an influential recorded and simulated merge under two navigation rules."""

import argparse
import json
from pathlib import Path
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from av2_forecast_audit import ORIGIN, choose_pair
from av2_matched_sim import STEPS, load_scene


def observed(tracks, track_id):
    track = tracks.loc[tracks["track_id"].eq(track_id)].set_index("timestep")
    return track.loc[range(ORIGIN, ORIGIN + STEPS + 1), ["position_x", "position_y"]].to_numpy()


def simulation(folder, scene):
    manifest = json.loads((folder / "cohort_testing.json").read_text(encoding="utf-8"))
    case = next(record for record in manifest["scenes"] if record["source"] == scene)
    vehicle = case["candidate_vehicles"][0]["actor_index"]
    with np.load(folder / "trajectories" / f"{scene}_0_original.npz") as record:
        if len(record["ego"]) <= STEPS or not record["visible"][:STEPS + 1, vehicle].all():
            raise ValueError(f"{scene} does not have a complete paired simulation window")
        paths = [record["ego"][:STEPS + 1, :2], record["actors"][:STEPS + 1, vehicle, :2]]
    with (folder / "maps" / case["scene"]).open("rb") as handle:
        navigation = pickle.load(handle)["route"]
    return paths, navigation


def plot(cache, baseline, alternative, scene, output):
    tracks, lanes = load_scene(cache, scene)
    pair, roads = choose_pair(tracks, lanes)
    real = [observed(tracks, key) for key in pair[-2:]]
    default_sim, default_route = simulation(baseline, scene)
    alt_sim, alt_route = simulation(alternative, scene)
    first_states = np.array([path[0] for path in real])
    for rollout in (default_sim, alt_sim):
        np.testing.assert_allclose(first_states, [path[0] for path in rollout], atol=1e-4, rtol=0)
    base = first_states[0]
    motion = np.concatenate([*real, *default_sim, *alt_sim]) - base
    lower, upper = motion.min(axis=0) - 5, motion.max(axis=0) + 5
    colors = ("#25598A", "#A95918")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.65), sharex=True, sharey=True, layout="constrained")
    settings = [
        ("A  Recorded traffic", real, None),
        ("B  Original navigation", default_sim, default_route),
        ("C  Alternative navigation", alt_sim, alt_route),
    ]
    for ax, (label, trajectories, navigation) in zip(axes, settings):
        for lane in lanes.values():
            if lane["lane_type"] != "VEHICLE" or not lane["centerline"]:
                continue
            line = np.array([(point["x"], point["y"]) for point in lane["centerline"]]) - base
            ax.plot(*line.T, color="#D2D8DC", linewidth=0.85)
        for road in roads:
            stations = np.linspace(road.s_start[0], road.s_end, 150)
            ax.plot(*(road.position(stations) - base).T, color="#7C8890", linewidth=1.1, linestyle="--")
        if navigation is not None:
            ax.plot(*(navigation - base).T, color="#007C72", linewidth=1.35, linestyle=":")
        for color, path in zip(colors, trajectories):
            xy = path - base
            ax.plot(*xy.T, color=color, linewidth=2.5, solid_capstyle="round", zorder=3)
            ax.scatter(*xy[0], s=30, marker="o", facecolor="white", edgecolor=color, zorder=4)
            ax.scatter(*xy[-1], s=28, marker="s", color=color, zorder=4)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal", xlabel="Relative x (m)")
        ax.set_title(label, loc="left", weight="semibold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative y (m)")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "baseline", "alternative"):
        parser.add_argument(field, type=Path)
    parser.add_argument("scene")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.cache, args.baseline, args.alternative, args.scene, args.output)
