"""Observed-motion regularizer for an isolated simulation ablation."""

import numpy as np

from utils.k_disks_helpers import forward_k_disks
from motion_forecast_features import apply_motion_residual, constant_turn_endpoint, kinematic_features


STRIDE = 5
ACCEL_SCALE = 3.11
JERK_SCALE = 7.26


def longitudinal_penalty(speed, history, actor, dt, *, accel_scale=ACCEL_SCALE, jerk_scale=JERK_SCALE):
    """Penalize excursions beyond reference scales at a half-second interval."""
    if len(history) < STRIDE or history[-STRIDE][actor, 7] != 1:
        return np.zeros_like(speed)
    period = STRIDE * dt
    anchor = np.linalg.norm(history[-STRIDE][actor, 2:4])
    acceleration = (speed - anchor) / period
    penalty = np.maximum(np.abs(acceleration) / accel_scale - 1, 0)
    if len(history) >= 2 * STRIDE and history[-2 * STRIDE][actor, 7] == 1:
        earlier = np.linalg.norm(history[-2 * STRIDE][actor, 2:4])
        past_acceleration = (anchor - earlier) / period
        jerk = (acceleration - past_acceleration) / period
        penalty += np.maximum(np.abs(jerk) / jerk_scale - 1, 0)
    return penalty


def pick_within_motion_envelope(scores, penalty, feasible):
    """If any feasible proposal is within the envelope, prefer that subset."""
    within = feasible & (penalty == 0)
    return int(np.argmax(np.where(within, scores, -np.inf) if within.any() else scores))


def recent_visible_states(history, actor):
    """Return consecutive observed states covering the last half-second."""
    if len(history) <= STRIDE:
        return None
    states = np.stack([frame[actor] for frame in history[-(STRIDE + 1):]])
    return states if np.all(states[:, 7] == 1) else None


def heading_deviation(candidate_heading, states, dt):
    turns = (np.diff(states[:, 4]) + np.pi) % (2 * np.pi) - np.pi
    heading_center = states[-1, 4] + np.median(turns)
    deviation = (candidate_heading - heading_center + np.pi) % (2 * np.pi) - np.pi
    return np.abs(deviation) / (0.3 * dt)


def turn_rank_penalty(candidate_heading, history, actor, dt):
    """Prefer heading changes consistent with the recent measured turn rate."""
    states = recent_visible_states(history, actor)
    return np.zeros_like(candidate_heading) if states is None else heading_deviation(candidate_heading, states, dt)


def temporal_rank_penalty(candidate_speed, candidate_heading, history, actor, dt):
    """Compare candidate motion with a causal half-second speed and turn forecast."""
    states = recent_visible_states(history, actor)
    if states is None:
        return np.zeros_like(candidate_speed)
    historic_speed = np.linalg.norm(states[:, 2:4], axis=1)
    speed_center = float(np.median(historic_speed))
    return (np.abs(candidate_speed - speed_center) / (STRIDE * dt * ACCEL_SCALE)
            + heading_deviation(candidate_heading, states, dt))


def sequence_motion_penalty(candidates, history, actor, vocab, dt, weights=None):
    """Score short motion continuations around a causal reference trajectory."""
    if len(history) <= STRIDE:
        return np.zeros(len(candidates))
    past = np.stack([frame[actor] for frame in history[-(STRIDE + 1):]])
    if np.any(past[:, 7] != 1):
        return np.zeros(len(candidates))

    def wrap(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    reference_speed = np.median(np.linalg.norm(past[:, 2:4], axis=1))
    reference_turn = np.median(wrap(np.diff(past[:, 4])))
    steps = np.arange(1, 5)
    headings = past[-1, 4] + steps * reference_turn
    midpoint = headings - reference_turn / 2
    displacement = np.column_stack((np.cos(midpoint), np.sin(midpoint))) * reference_speed * dt
    positions = past[-1, :2] + np.cumsum(displacement, axis=0)
    step_speeds = np.full(len(steps), reference_speed)
    if weights is not None:
        design, frame, velocity, turn = kinematic_features(past, dt)
        duration = steps[-1] * dt
        target = apply_motion_residual(constant_turn_endpoint(velocity, turn, duration), design, weights)
        initial_velocity = past[-1, 2:4]
        acceleration = 2 * (target @ frame.T - duration * initial_velocity) / duration**2
        acceleration *= min(1., ACCEL_SCALE / max(np.linalg.norm(acceleration), 1e-8))
        elapsed = (steps * dt)[:, None]
        positions = past[-1, :2] + elapsed * initial_velocity + .5 * elapsed**2 * acceleration
        step_speeds = np.linalg.norm(initial_velocity + elapsed * acceleration, axis=1)
        reference_speed = step_speeds.mean()
    speeds = np.linalg.norm(vocab[:, :2], axis=1) / dt
    token_distance = np.abs(speeds - reference_speed) * dt + .5 * np.abs(wrap(vocab[:, 2] - reference_turn))
    tokens = np.argsort(token_distance, kind="stable")[:16]

    def error(states, newer_speed, previous_speed, step):
        position_error = np.linalg.norm(states[..., :2] - positions[step], axis=-1)
        heading_error = np.abs(wrap(states[..., 4] - headings[step]))
        return (position_error + .5 * heading_error + .04 * np.abs(newer_speed - step_speeds[step])
                + .02 * np.abs(newer_speed - previous_speed))

    speed = np.linalg.norm(candidates[:, None, 2:4], axis=-1)
    frontier = candidates[:, None]
    score = error(frontier, speed, np.linalg.norm(past[-1, 2:4]), 0)
    for step in range(1, len(steps)):
        width = frontier.shape[1]
        count = len(candidates)
        expanded = np.repeat(frontier.reshape(-1, frontier.shape[-1]), len(tokens), axis=0)
        moves = np.tile(tokens, width * count)
        child = forward_k_disks(expanded, moves, vocab, dt, np.ones(len(moves)))
        child = child.reshape(count, width * len(tokens), -1)
        child_speed = np.linalg.norm(child[..., 2:4], axis=-1)
        score = np.repeat(score, len(tokens), axis=1) + error(
            child, child_speed, np.repeat(speed, len(tokens), axis=1), step)
        keep = np.argsort(score, axis=1, kind="stable")[:, :2]
        rows = np.arange(count)[:, None]
        frontier, speed, score = child[rows, keep], child_speed[rows, keep], score[rows, keep]
    return score[:, 0] / (len(steps) * .15)
