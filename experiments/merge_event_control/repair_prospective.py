"""Replace an ambiguous route while preserving the original pair, seed, and records."""

import json
import pickle
from pathlib import Path

from geometry import make_merge
from prepare_prospective import OUT, atomic_write, find_pair
from rollout import ROOT


def simple(merge):
    return len(merge.ego_nodes) == len(set(merge.ego_nodes)) and len(merge.actor_nodes) == len(set(merge.actor_nodes))


def main():
    manifest = OUT / "cohort_testing.json"
    backup = OUT / "cohort_before_route_repair.json"
    if backup.exists():
        raise FileExistsError("The route repair was already recorded")
    original = manifest.read_bytes()
    document = json.loads(original)
    maps = OUT / "maps"
    source = ROOT / "scenario_dreamer_ae_preprocess_waymo/test"
    replacements = []
    for index, before in enumerate(document["scenes"]):
        name = before["scene"]
        data = pickle.loads((maps / name).read_bytes())
        if simple(make_merge(data, before)):
            continue
        found = find_pair(pickle.loads((source / name).read_bytes()))
        if found is None:
            raise RuntimeError(f"No corrected route for {name}")
        environment, after = found
        for field in ("source_ego_index", "source_target_index"):
            if before[field] != after[field]:
                raise RuntimeError(f"Repair would change the vehicle pair for {name}")
        if before["candidate_vehicles"][0]["merge_node"] != after["candidate_vehicles"][0]["merge_node"]:
            raise RuntimeError(f"Repair would change the shared merge lane for {name}")
        assert simple(make_merge(environment, after))
        replacement = Path(name).stem + "_simple.pkl"
        after.update(scene=replacement, source=before["source"], seed_scene=name, route_repaired=True)
        document["scenes"][index] = after
        replacements.append((replacement, environment))
    if not replacements:
        raise RuntimeError("No ambiguous map route was present")
    atomic_write(backup, original)
    for name, environment in replacements:
        atomic_write(maps / name, pickle.dumps(environment))
        print(name, flush=True)
    document["route_repairs"] = [name for name, _ in replacements]
    atomic_write(manifest, json.dumps(document, indent=2).encode())


if __name__ == "__main__":
    main()
