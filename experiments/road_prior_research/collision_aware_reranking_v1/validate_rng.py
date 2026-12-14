"""Expand the stored Python/NumPy RNG fingerprints into verified full states."""

import random
import numpy as np

from trace import OUT, digest, save, load

names = ("native_a1", "native_a2", "native_b1", "det_a1", "det_a2", "det_b1")
random.seed(261213)
np.random.seed(261213)
python_state = random.getstate()
numpy_state = np.random.get_state()
states = list(zip(("python", "numpy"), (python_state, numpy_state)))
matches = []
for name in names:
    with np.load(OUT / "logs" / f"{name}.npz") as data:
        checks = {k: bool(np.array_equal(data[k], digest(state)))
                  for prefix in ("00_pre_ae", "06_pre_sample", "16_post_sample") for kind, state in states
                  for k in (f"{prefix}_rng_{kind}",)}
        assert all(checks.values())
        matches.append({"run": name, "state_digest_matches_seeded_full_state": checks})
save(OUT / "logs" / "verified_global_rng.json",
     {"seed": 261213, "python_state": python_state, "numpy_state": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
      "snapshot_validation": matches, "torch_cpu_cuda_states": "per-run NPZ arrays", "explicit_native_generators": 0})
