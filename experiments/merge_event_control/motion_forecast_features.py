"""Shared local-frame features and frozen linear residual inference."""

import numpy as np


def kinematic_features(history, dt):
    xy = history[:, :2] - history[-1, :2]
    yaw = history[:, 4] - history[-1, 4]
    c, s = np.cos(history[-1, 4]), np.sin(history[-1, 4])
    local = np.array([[c, -s], [s, c]])
    velocities = history[:, 2:4] @ local
    inputs = np.concatenate(((xy @ local).ravel(), velocities.ravel(), np.sin(yaw), np.cos(yaw)))
    turn_rate = np.arctan2(np.sin(yaw[-1] - yaw[0]), np.cos(yaw[-1] - yaw[0])) / (dt * (len(history) - 1))
    return inputs, local, velocities[-1], turn_rate


def constant_turn_endpoint(velocity, turn, elapsed):
    phase = turn * elapsed
    along = elapsed * np.sinc(phase / np.pi)
    across = 2 * np.sin(phase / 2) ** 2 / turn if abs(turn) > 1e-8 else 0.0
    return np.array([along * velocity[0] - across * velocity[1],
                     across * velocity[0] + along * velocity[1]])


def apply_motion_residual(nominal, features, weights):
    scaled = (features - weights["center"]) / weights["scale"]
    return nominal + scaled @ np.asarray(weights["coefficients"]) + weights["offset"]
