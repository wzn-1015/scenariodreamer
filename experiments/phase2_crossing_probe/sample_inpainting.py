"""Test output-level crossing conditioning on fresh official LDM completions."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
import shutil
import sys
import time

import numpy as np

from audit_generated import crossing_hits, paired_ci
from probe_model import HERE, ROOT
from utils.sim_env_helpers import check_scene_validity_inpainting, sample_route

sys.path.insert(0, str(ROOT / "runs/baseline_20261201"))
import reproduce as official


def phenotype(sample, seed):
    mask = np.asarray(sample["lane_mask"], dtype=bool)
    hits = crossing_hits(sample)
    new_hits = [hit for hit in hits if not (mask[hit["lane_a"]] and mask[hit["lane_b"]])]
    crossings = {(hit["lane_a"], hit["lane_b"]) for hit in new_hits}
    validity = [bool(check) for check in check_scene_validity_inpainting(sample, "waymo")]
    random.seed(seed)
    route, found = sample_route(sample, "waymo") if all(validity) else (None, False)
    route_crossing = bool(found) and any(
        np.linalg.norm(route - [hit["x"], hit["y"]], axis=1).min() <= 0.75 for hit in new_hits)
    return {"satisfies": bool(crossings), "crossing_pairs": len(crossings),
            "valid": all(validity) and bool(found), "validity_checks": validity,
            "route_found": bool(found), "route_crossing": route_crossing,
            "lanes_generated": int((~mask).sum()), "agents": int(sample["num_agents"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--output", type=Path, default=HERE / "phase3_inpainting_pilot")
    parser.add_argument("--replay", action="store_true", help="Use the archived model outputs.")
    args = parser.parse_args()
    start = time.monotonic()
    source = ROOT / "checkpoints/scenario_dreamer_ldm_large_waymo/partial_sim_envs"
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    if manifest.exists():
        files = json.loads(manifest.read_text(encoding="utf-8"))
        if len(files) != args.count:
            parser.error("Existing pilot cohort has a different size. Choose a new --output.")
    else:
        files = sorted(path.name for path in random.Random(73).sample(sorted(source.glob("*.pkl")), args.count))
        manifest.write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    results = {Path(file).stem: [] for file in files}
    archive = args.output / "candidates.pkl"
    if args.replay:
        with archive.open("rb") as f:
            generated = pickle.load(f)
        assert len(generated) == args.candidates
    else:
        for file in files:
            shutil.copyfile(source / file, inputs / file)
        cfg = official.config(["dataset_name=waymo", "model_name=ldm", "ldm.model.num_l2l_blocks=3",
                               "ldm.eval.run_name=scenario_dreamer_ldm_large_waymo"])
        model = official.load_inference_ldm(cfg)
        generated = {}
        for candidate in range(args.candidates):
            official.setup_torch(args.seed + candidate)
            generated[candidate] = model.generate(
                mode="inpainting", num_samples=args.count, batch_size=args.batch_size,
                conditioning_path=inputs.as_posix(), return_samples=True)
            print(f"Completed draw {candidate + 1}/{args.candidates}, {time.monotonic() - start:.1f}s", flush=True)
        with archive.open("wb") as f:
            pickle.dump(generated, f, protocol=pickle.HIGHEST_PROTOCOL)

    for candidate, samples in generated.items():
        assert set(samples) == set(results)
        for key, sample in samples.items():
            route_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
            results[key].append({"draw": candidate, **phenotype(sample, route_seed)})

    rows = []
    for key, choices in results.items():
        viable = [row for row in choices if row["valid"]]
        if not viable:
            rows.append({"prefix": key, "draws": choices, "native": None,
                         "geometry_selection": None, "route_selection": None})
            continue
        baseline = viable[0]
        selected = next((row for row in viable if row["satisfies"]), baseline)
        route_selection = next((row for row in viable if row["route_crossing"]), baseline)
        rows.append({"prefix": key, "draws": choices, "native": baseline,
                     "geometry_selection": selected, "route_selection": route_selection})

    valid = [row for row in rows if row["native"] is not None]
    result = {"seed": args.seed, "prefixes": len(rows), "draws_per_prefix": args.candidates,
              "prefixes_with_valid_draw": len(valid), "seconds": time.monotonic() - start, "scenes": rows}
    if valid:
        native = [row["native"]["satisfies"] for row in valid]
        selected = [row["geometry_selection"]["satisfies"] for row in valid]
        native_route = [row["native"]["route_crossing"] for row in valid]
        selected_route = [row["route_selection"]["route_crossing"] for row in valid]
        result.update({"native_satisfying": sum(native), "geometry_satisfying": sum(selected),
                       "satisfaction_delta_ci95": paired_ci(native, selected),
                       "native_route_satisfying": sum(native_route),
                       "route_gate_satisfying": sum(selected_route),
                       "route_gate_delta_ci95": paired_ci(native_route, selected_route)})
    official.OUT = args.output
    official.save("results.json", result)
    print({k: v for k, v in result.items() if k != "scenes"}, flush=True)


if __name__ == "__main__":
    main()
