"""Verify GPUDrive JSON inputs against the frozen AV2 crossing snapshots."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from collision_evaluation import write_json


ROOT = Path(__file__).resolve().parents[2]
CONVERTER = ROOT / "data_processing/waymo/convert_pickles_to_jsons.py"
CHECKPOINT = ROOT / "metadata/gpudrive_checkpoint/pretrained.pt"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def xy(points):
    out = np.asarray([(p["x"], p["y"]) for p in points])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite converted coordinates")
    return out


def verify_scene(snapshot, converted, case):
    agents = snapshot["agents"]
    ego = int(snapshot.get("ego_index", len(agents) - 1))
    order = [ego, *(i for i in range(len(agents)) if i != ego)]
    actor = case["candidate_vehicles"][0]["actor_index"]
    if (ego != case["source_ego_index"] or actor == ego or len(converted["objects"]) != len(order)
            or converted["ego_idx"] != ego or converted["metadata"]["sdc_track_index"] != 0):
        raise ValueError("GPUDrive input does not preserve the registered ego and target identities")
    for index, (source_index, obj) in enumerate(zip(order, converted["objects"], strict=True)):
        states = agents[source_index]
        valid = states[:, 7].astype(bool)
        if obj["id"] != index or bool(obj["mark_as_expert"]) != (source_index != ego):
            raise ValueError("GPUDrive actor order or controller assignment is inconsistent")
        np.testing.assert_array_equal(obj["valid"], valid)
        np.testing.assert_array_equal(xy(obj["position"]), states[:, :2])
        np.testing.assert_array_equal(xy(obj["velocity"]), states[:, 2:4])
        np.testing.assert_array_equal(obj["heading"], states[:, 4])
        np.testing.assert_array_equal([obj["length"], obj["width"]], states[valid][0, 5:7])
    np.testing.assert_array_equal(xy(converted["route"]), snapshot["route"][:, :2])
    lanes = [road for road in converted["roads"] if road["type"] == "lane"]
    for lane, road in zip(snapshot["lanes"], lanes, strict=True):
        np.testing.assert_array_equal(xy(road["geometry"]), lane[:, :2])
    edges = [xy(road["geometry"]) for road in converted["roads"] if road["type"] == "road_edge"]
    if len(edges) != 2 or any(edge.shape != snapshot["route"][:, :2].shape for edge in edges):
        raise ValueError("The converter did not produce both synthetic route edges")
    return len(agents)


def verify(cohort):
    manifest_path = cohort / "cohort_testing.json"
    manifest = json.loads(manifest_path.read_bytes())
    cases = manifest["scenes"]
    expected = {Path(case["scene"]).with_suffix(".json").name for case in cases}
    found = {path.name for path in (cohort / "maps_rl").glob("*.json")}
    if not expected or len(expected) != len(cases) or found != expected:
        raise ValueError("The converted GPUDrive filenames do not match the frozen subset")
    files = {}
    agents = 0
    for case in cases:
        name = case["scene"]
        snapshot_path = cohort / "maps" / name
        snapshot_id = digest(snapshot_path)
        if manifest.get("map_sha256") and manifest["map_sha256"].get(name) != snapshot_id:
            raise ValueError(f"The source snapshot has changed: {name}")
        converted_path = cohort / "maps_rl" / Path(name).with_suffix(".json").name
        with snapshot_path.open("rb") as handle:
            snapshot = pickle.load(handle)
        with converted_path.open(encoding="utf-8") as handle:
            converted = json.load(handle)
        try:
            agents += verify_scene(snapshot, converted, case)
        except (ValueError, AssertionError) as error:
            raise ValueError(f"Invalid GPUDrive conversion for {name}") from error
        files[converted_path.name] = {"snapshot_sha256": snapshot_id,
                                      "gpudrive_json_sha256": digest(converted_path)}
    return {"cohort_size": len(cases), "objects_verified": agents,
            "cohort_sha256": digest(manifest_path), "planner_checkpoint_sha256": digest(CHECKPOINT),
            "converter_sha256": digest(CONVERTER),
            "road_edges": "Synthetic lateral route offsets used by the repository converter. "
                          "Realism should be evaluated using the original AV2 map.",
            "scene_files": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.cohort)
    write_json(args.output, report)
    print(f"Verified {report['cohort_size']} snapshots and {report['objects_verified']} objects.")
