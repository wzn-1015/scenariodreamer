"""Compare unequal cohorts using the Scenario Dreamer agent JSD definitions."""

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils import metrics_helpers as mh


FEATURES = (
    ("nearest_dist_jsd", 0, 50, 1, 10),
    ("lat_dev_jsd", 0, 1.5, 0.1, 10),
    ("ang_dev_jsd", -200, 200, 5, 100),
    ("length_jsd", 0, 25, 0.1, 100),
    ("width_jsd", 0, 5, 0.1, 100),
    ("speed_jsd", 0, 50, 1, 100),
)


def scene_features(data):
    vehicles = data["vehicles"]
    empty = np.empty(0)
    nearest = mh.get_nearest_dists(vehicles) if len(vehicles) > 1 else empty
    lat = ang = empty
    if len(vehicles) and len(data["lanes"]):
        lanes = mh.resample_lanes(data["lanes"], num_points=100)
        onroad = mh.get_onroad_vehicles(vehicles, lanes)
        if len(onroad):
            lat = mh.get_lateral_devs(onroad, lanes)
            ang = mh.get_angular_devs(onroad, lanes)
    return nearest, lat, ang, mh.get_lengths(vehicles), mh.get_widths(vehicles), mh.get_speeds(vehicles)


def compare(generated, reference):
    """Return legacy-scaled JSD and coverage with no index-based pairing."""
    sides = [[scene_features(scene) for scene in cohort] for cohort in (generated, reference)]
    if not all(sides):
        raise ValueError("Both cohorts must contain at least one scene")
    metrics = {}
    for j, (key, lo, hi, width, scale) in enumerate(FEATURES):
        values = [np.concatenate([scene[j][np.isfinite(scene[j])] for scene in cohort]) for cohort in sides]
        a, b = values
        metrics[key] = {
            "value": float(mh.jsd(a, b, lo, hi, width) * scale) if len(a) and len(b) else None,
            "vehicles": [len(a), len(b)],
            "contributing_scenes": [sum(bool(np.isfinite(scene[j]).any()) for scene in side) for side in sides],
        }
    return {"scenes": [len(side) for side in sides], "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-development", action="store_true", required=True)
    parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    experiment = root / "experiments/road_prior_geometry/static_seed0"
    reference = []
    for name in json.loads((experiment / "reference_manifest.json").read_text())[:18]:
        path = root / "scenario_dreamer_ae_preprocess_waymo/test" / name
        with path.open("rb") as stream:
            reference.append(mh.convert_data_to_unified_format(pickle.load(stream), "waymo"))
    a, b = reference[:6], reference[6:]
    expected = mh.compute_jsd_metrics(a, b[:6])
    equal = compare(a, b[:6])
    assert np.allclose(expected, [m["value"] for m in equal["metrics"].values()], rtol=0, atol=1e-12)
    unequal = compare(a, b)
    permuted = compare(a[::-1], b[::-1])
    assert unequal == permuted
    assert unequal["scenes"] == [6, 12]
    print(json.dumps({"equal_size_matches_legacy": True, "permutation_invariant": True,
                      "unequal_size": unequal}, indent=2))


if __name__ == "__main__":
    main()
