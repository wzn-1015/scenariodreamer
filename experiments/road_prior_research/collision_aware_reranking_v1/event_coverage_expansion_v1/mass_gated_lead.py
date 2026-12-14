"""Gate a simulated lead override by the usable mass of the action prior."""
from contextlib import contextmanager

import numpy as np

from bounded_lead import lead_control
from run import stable_seed


@contextmanager
def mass_gated_control(env, target, scene, seed, route_points, _adaptive):
    behavior = env.behaviour_model
    repaired_predict = behavior.predict
    repaired_token = None

    def remember(motion, data, correspondence):
        nonlocal repaired_token
        result = repaired_predict(motion, data, correspondence)
        repaired_token = result["agent_next_action"][target]
        return result

    behavior.predict = remember
    try:
        with lead_control(env, target, scene, seed, route_points, adaptive=True) as diagnostics:
            guided_predict = behavior.predict

            def gate(motion, data, correspondence):
                count = len(diagnostics)
                result = guided_predict(motion, data, correspondence)
                if len(diagnostics) != count:
                    row = diagnostics[-1]
                    rng = np.random.default_rng(stable_seed(scene, seed, env.t, "prior-mass-gate"))
                    accepted = bool(rng.random() < row["retained_mass"])
                    row["applied"] = accepted
                    if not accepted:
                        result["agent_next_action"][target] = repaired_token
                        row["changed"] = False
                return result

            behavior.predict = gate
            try:
                yield diagnostics
            finally:
                behavior.predict = guided_predict
    finally:
        behavior.predict = repaired_predict
