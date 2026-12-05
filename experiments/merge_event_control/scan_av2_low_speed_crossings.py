"""Screen unused AV2 recordings for low-speed transverse crossing coverage."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from av2_crossing_capacity import approachable, recorded_pair
from av2_matched_sim import load_scene
from av2_recorded_crossings import recorded_pairs
from collision_evaluation import HERE, write_json


def scan(roster, output, observed_anchors):
    sources = sorted(HERE.glob("av2_*/cohort_testing.json"))
    catalogs = [*sources, roster, HERE / "av2_crossing_capacity.py", HERE / "av2_recorded_crossings.py", Path(__file__)]
    input_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in catalogs}
    used = {str(case["source"]) for path in sources for case in json.loads(path.read_bytes())["scenes"]}
    plan = json.loads(roster.read_bytes())
    cache = Path(plan["cache"])
    if len(plan["scanned"]) != len(set(plan["scanned"])):
        raise ValueError("Duplicate scenario identifiers in source roster")
    to_scan = sorted(set(plan["scanned"]) - used)
    rows = []
    rejects = Counter()
    steps = np.arange(81)
    for index, scene in enumerate(to_scan, 1):
        tracks, lanes = load_scene(cache, scene)
        if observed_anchors:
            rows.extend(recorded_pairs(scene, tracks, lanes, slow_approach=True, keep_all_anchors=True))
        else:
            pairs, rejections = approachable(tracks, lanes, follow_successor=True, slow_approach=True)
            rejects.update(rejections)
            for pair in pairs:
                observed = recorded_pair(tracks, pair, steps)
                if all(time is not None for time in observed["first_near_center_s"]):
                    rows.append({"scene": scene, "crossing": pair, "observed": observed})
        if index % 100 == 0:
            print(f"{index}/{len(to_scan)} recordings checked, {len(rows)} observed pairs", flush=True)
    report = {"scanned": to_scan, "input_sha256": input_hashes, "source_count": len(to_scan),
              "cache": str(cache), "pair_rejections": rejects, "recorded_path_pairs": len(rows),
              "anchor_selection": "recorded passage lead" if observed_anchors else "fixed AV2 origin",
              "recorded_path_scenes": len({row["scene"] for row in rows}), "rows": rows}
    if output.exists():
        raise FileExistsError(output)
    write_json(output, report)
    print(f"{report['recorded_path_scenes']} eligible recordings from {len(to_scan)} checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observed-anchors", action="store_true")
    args = parser.parse_args()
    scan(args.roster, args.output, args.observed_anchors)
