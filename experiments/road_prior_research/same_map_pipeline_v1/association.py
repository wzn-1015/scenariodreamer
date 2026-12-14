"""Detect intersecting map crops by shared centerline segments in the source frame."""

from collections import Counter, defaultdict
from itertools import combinations
import json

import numpy as np

from map_adapter import ACQUISITION, original_map, read_scenario
from select_scene import save


def main():
    audit = json.loads((ACQUISITION / "RECORD_MANIFEST.json").read_text(encoding="utf-8"))
    index = defaultdict(dict)
    scenes = {}
    for row in audit["records"]:
        ordinal = row["record_index"]
        scene = read_scenario(row)
        scenes[ordinal] = scene["scenario_id"]
        lanes, _ = original_map(scene)
        for lane_id, lane in lanes.items():
            xyz = np.rint(lane.points * 10).astype(np.int64)
            for a, b in zip(xyz[:-1], xyz[1:]):
                delta = b - a
                if np.linalg.norm(delta) < 5:
                    continue
                key = tuple(sorted((tuple(a), tuple(b))))
                index[key].setdefault(ordinal, set()).add(lane_id)
    shared_segments = Counter()
    shared_lanes = defaultdict(lambda: (set(), set()))
    for locations in index.values():
        for i, j in combinations(sorted(locations), 2):
            shared_segments[i, j] += 1
            left, right = shared_lanes[i, j]
            left.update(locations[i])
            right.update(locations[j])
    flagged = []
    for (i, j), n in sorted(shared_segments.items()):
        left, right = shared_lanes[i, j]
        if n >= 10 and min(len(left), len(right)) >= 3:
            flagged.append({"record_indices": [i, j], "scenario_ids": [scenes[i], scenes[j]],
                            "distinct_shared_segments": n, "lane_counts": [len(left), len(right)]})
    save("association_audit.json", {
        "windows": len(scenes),
        "possible_pairs": len(scenes) * (len(scenes) - 1) // 2,
        "pairs_with_at_least_one_shared_segment": len(shared_segments),
        "rule": "Round original XY to 0.1 m, ignore segments shorter than 0.5 m after rounding; unordered endpoints; >=10 shared distinct segments spanning >=3 lanes per window",
        "flagged_pairs": flagged,
        "prior_two_moving_track_overlap_pairs": 0,
        "parent_log_independence": None,
    })
    print(f"Map-crop audit: {len(shared_segments)} possible pairs, {len(flagged)} meet the map criterion.")


if __name__ == "__main__":
    main()
