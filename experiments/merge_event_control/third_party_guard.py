"""Check whether candidate tokens forecast short-term contact with non-target traffic."""

import numpy as np

from utils.collision_helpers import batched_collision_checker


BOX = [0, 1, 4, 5, 6]


def clear_of_third_parties(candidates, obstacles, horizon_s=0.6):
    """Test four footprint samples from the post-token pose, starting at its timestamp."""
    times = np.linspace(0.0, horizon_s, 4)
    target = np.repeat(candidates[:, None, BOX], len(times), axis=1)
    other = np.repeat(obstacles[:, None, BOX], len(times), axis=1)
    target[:, :, :2] += candidates[:, None, 2:4] * times[None, :, None]
    other[:, :, :2] += obstacles[:, None, 2:4] * times[None, :, None]
    clearance = np.ones(len(candidates), dtype=bool)
    target_radius = np.hypot(candidates[:, 5], candidates[:, 6]) / 2
    other_radius = np.hypot(obstacles[:, 5], obstacles[:, 6]) / 2
    for obstacle, radius in zip(other, other_radius):
        close = np.linalg.norm(target[:, :, :2] - obstacle[None, :, :2], axis=-1)
        possible = np.flatnonzero(clearance & (close <= target_radius[:, None] + radius + 1e-6).any(axis=1))
        if len(possible):
            hits = batched_collision_checker(obstacle[None], target[possible]).any(axis=1)
            clearance[possible[hits]] = False
    return clearance
