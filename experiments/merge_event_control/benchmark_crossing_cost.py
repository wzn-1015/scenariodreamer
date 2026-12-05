"""Time the score for identical 32-action batches in an interleaved CPU run."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from collision_evaluation import write_json
from collision_guidance import collision_cost


def benchmark():
    rng = np.random.default_rng(47)
    route = SimpleNamespace(ego_path=SimpleNamespace(s_end=23.), actor_path=SimpleNamespace(s_end=28.))
    ego = np.array([0., 0., 3., 0., 0., 4.7, 1.9, 1.5])
    groups = []
    for _ in range(64):
        candidate = np.zeros((32, 8))
        candidate[:, :2] = rng.uniform(-5., 5., (32, 2))
        candidate[:, 2:4] = rng.uniform(-6., 6., (32, 2))
        candidate[:, 5:7] = (4.6, 1.9)
        traffic = np.zeros((16, 8))
        traffic[:, :2] = rng.uniform(-20., 20., (16, 2))
        traffic[:, 2:4] = rng.uniform(-6., 6., (16, 2))
        traffic[:, 5:7] = (4.6, 1.9)
        stations = rng.uniform(-14., 6., 32)
        groups.append((candidate, stations, traffic))
    modes = {"200ms": None, "100ms": "dense", "continuous": "continuous", "swept_footprint": "swept"}

    def batch(mode):
        for candidate, stations, traffic in groups:
            collision_cost(route, ego, -6., candidate, stations, traffic, .1, False, mode)

    for mode in modes.values():
        batch(mode)
    elapsed = {name: [] for name in modes}
    trials = 25
    for _ in range(trials):
        for idx in rng.permutation(len(modes)):
            name = list(modes)[idx]
            start = perf_counter_ns()
            batch(modes[name])
            elapsed[name].append((perf_counter_ns() - start) / 1000 / len(groups))
    return {"input": "Fixed synthetic states; scoring kernel on CPU, paired interleaved batches",
            "candidates_per_step": 32, "other_agents_per_step": 16,
            "distinct_input_sets": len(groups), "batches": trials, "numpy": np.__version__,
            "python": platform.python_version(),
            "median_us_per_candidate_batch": {name: float(np.median(values)) for name, values in elapsed.items()},
            "paired_median_overhead_us": {name: float(np.median(np.array(values) - elapsed["200ms"]))
                                         for name, values in elapsed.items() if name != "200ms"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark()
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
