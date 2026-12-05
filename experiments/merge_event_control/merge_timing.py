"""Finite lane-station profiles and first-passage objectives for merge generation."""

import numpy as np


DT = 0.2
TIMES = np.arange(61) * DT
PROFILE_ACCELS = np.array([-2.5, -1.75, -1.0, -0.5, 0.0, 0.5, 1.0, 1.75, 2.5])
V_MAX = 20.0
EVENT_BAND = (0.8, 2.8)


def profiles(station, speed, accelerations, times=TIMES):
    s = np.atleast_1d(station)[:, None, None]
    v = np.clip(np.atleast_1d(speed), 0, V_MAX)[:, None, None]
    a = np.asarray(accelerations)[None, :, None]
    rolling = np.broadcast_to(times, (len(s), a.shape[1], len(times))).copy()
    limits = np.where(a > 0, V_MAX - v, -v)
    max_t = np.divide(limits, a, out=np.full(np.broadcast_shapes(limits.shape, a.shape), np.inf), where=a != 0)
    rolling = np.minimum(rolling, max_t)
    return s + v * rolling + 0.5 * a * rolling ** 2 + (times - rolling) * (v + a * rolling)


def arrival(sequence, times=TIMES):
    arrived = sequence >= 0
    upper = arrived.argmax(axis=-1)
    lower = np.maximum(upper - 1, 0)
    a = np.take_along_axis(sequence, lower[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(sequence, upper[..., None], axis=-1)[..., 0]
    fraction = np.divide(-a, b - a, out=np.zeros_like(a), where=b > a)
    return np.where(arrived.any(axis=-1), times[lower] + fraction * (times[upper] - times[lower]), np.inf)


def directional_support(gaps):
    low, high = EVENT_BAND
    return {"behind": bool(((gaps >= low) & (gaps <= high)).any()),
            "ahead": bool(((gaps <= -low) & (gaps >= -high)).any())}


def responsive_ego(merge, ego, actor, a, traffic, times=TIMES):
    """Approximate the fixed ego policy independently for each target profile."""
    initial = float(merge.ego_path.project(ego)[0][0])
    ego_stations = np.empty_like(a)
    ego_stations[:, 0] = initial
    speed = np.full(len(a), min(np.linalg.norm(ego[2:4]), 17.0))
    actor_speed = np.maximum(0.0, np.diff(a, axis=1) / DT)
    s, d, h = merge.ego_path.project(traffic) if len(traffic) else (np.array([]), np.array([]), np.array([]))
    route_valid = (d <= 1.8) & (h >= 0.82)
    s = s[route_valid]
    nearby = traffic[route_valid]
    other_v = np.linalg.norm(nearby[:, 2:4], axis=1)
    half_lengths = (ego[5] + np.r_[actor[5], nearby[:, 5]]) / 2.0
    for i in range(1, len(times)):
        time = times[i - 1]
        occupied = a[:, i - 1] >= -5.0
        lead_station = np.column_stack((np.where(occupied, a[:, i - 1], np.inf),
                                       np.broadcast_to(s + other_v * time, (len(a), len(s)))))
        lead_velocity = np.column_stack((actor_speed[:, i - 1], np.broadcast_to(other_v, (len(a), len(s)))))
        current = ego_stations[:, i - 1]
        gap = lead_station - current[:, None] - half_lengths
        valid = (lead_station > current[:, None]) & (lead_station < merge.ego_path.s_end)
        gap[~valid] = np.inf
        idx = gap.argmin(axis=1)
        gap = gap[np.arange(len(a)), idx]
        leading_speed = lead_velocity[np.arange(len(a)), idx]
        desired = 1.0 + np.maximum(0.0, speed * 1.5 + speed * (speed - leading_speed) / (2 * np.sqrt(12.0)))
        accel = np.clip(2.0 * (1 - (speed / 15.0)**4 - (desired / np.maximum(gap, 1.0))**2), -6.0, 2.0)
        ego_stations[:, i] = current + speed * DT
        speed = np.maximum(0.0, speed + DT * accel)
    return ego_stations


def forecast(merge, ego, actor, traffic):
    """Predict initial support without reading any saved trajectory or realized passage times."""
    e_s = float(merge.ego_path.project(ego)[0][0])
    a_s = float(merge.actor_path.project(actor)[0][0])
    e_v = float(np.linalg.norm(ego[2:4]))
    a_v = float(np.linalg.norm(actor[2:4]))
    ego_cv = -e_s / max(0.1, e_v)
    actor_cv = -a_s / max(0.1, a_v)
    e = profiles(e_s, e_v, [-0.6, 0.0, 0.6])[0]
    a = profiles(a_s, a_v, PROFILE_ACCELS)[0]
    raw_e, raw_a = arrival(e), arrival(a)
    gaps = np.where(np.isfinite(raw_a), raw_a, 99)[:, None] - np.where(np.isfinite(raw_e), raw_e, 99)
    valid = np.isfinite(raw_a)[:, None] & np.isfinite(raw_e)
    kinematic = directional_support(gaps[valid])
    e_xy = merge.ego_path.position(e)
    a_xy = merge.actor_path.position(a)
    active = ((e <= merge.ego_path.s_end) & (e >= -45))[None] & (
        (a <= merge.actor_path.s_end) & (a >= -45))[:, None]
    clearance = (ego[6] + actor[6]) * 0.5 + 0.45
    near = np.linalg.norm(a_xy[:, None] - e_xy[None], axis=-1)
    allowed = valid & (~((near < clearance) & active).any(axis=-1))
    min_tail = np.nanmax(np.clip(a_v + 2.5 * 0.8, 0, V_MAX)) * 0.8 + 3
    allowed &= merge.actor_path.s_end >= min_tail
    no_obstacles = np.ones(len(a), dtype=bool)
    if len(traffic):
        # Only penalize short, locally observable traffic conflicts. Beyond that,
        # extrapolating a moving neighbor would dominate the feasibility label.
        xy = traffic[:, None, :2] + traffic[:, None, 2:4] * TIMES[None, :11, None]
        clearance = (actor[6] + traffic[:, 6]) * 0.5 + 0.25
        nearby = np.linalg.norm(a_xy[:, None, :11] - xy[None], axis=-1)
        no_obstacles = ~((nearby < clearance[None, :, None]).any(axis=(1, 2)))
        allowed &= no_obstacles[:, None]
    interacting_ego = responsive_ego(merge, ego, actor, a, traffic)
    interacting_time = arrival(interacting_ego)
    interacting_gap = np.where(np.isfinite(raw_a), raw_a, 99) - np.where(np.isfinite(interacting_time), interacting_time, 99)
    joint_xy = merge.ego_path.position(interacting_ego)
    joint_clear = np.linalg.norm(a_xy - joint_xy, axis=-1)
    joint_active = (a <= merge.actor_path.s_end) & (interacting_ego <= merge.ego_path.s_end)
    pair_radius = (ego[6] + actor[6]) * 0.5 + 0.45
    joint_valid = (np.isfinite(raw_a) & np.isfinite(interacting_time) & no_obstacles &
                   (~((joint_clear < pair_radius) & joint_active).any(axis=-1)))
    response_cv = interacting_time[np.flatnonzero(PROFILE_ACCELS == 0)[0]]
    return {"constant_velocity": directional_support(np.array([actor_cv - ego_cv])),
            "kinematic": kinematic, "route_interval": directional_support(gaps[allowed]),
            "ego_response": directional_support(interacting_gap[joint_valid]),
            "ego_cv_pass_s": float(ego_cv),
            "ego_response_pass_s": float(response_cv) if np.isfinite(response_cv) else None,
            "valid_profiles": int(allowed.sum())}


def scheduled_cost(merge, s, speed, ego, ego_s, ego_accel, ego_pass, target_gap, obstacles, responsive_actor=None):
    """Score actions by their predicted first passage and simultaneous route occupancy."""
    times = TIMES[:41]
    a = profiles(s, speed, PROFILE_ACCELS, times)
    ego_speed = np.linalg.norm(ego[2:4])
    if responsive_actor is not None and ego_pass is None:
        e = responsive_ego(merge, ego, responsive_actor, a.reshape(-1, len(times)), obstacles, times).reshape(a.shape)
    else:
        e = profiles(ego_s, ego_speed, [np.clip(ego_accel, -0.8, 0.8)], times)[0, 0]
    predicted_ego = arrival(e, times) if ego_pass is None else ego_pass
    predicted_ego = np.where(np.isfinite(predicted_ego), predicted_ego, max(0.0, -ego_s / max(1.0, ego_speed)))
    desired = np.maximum(0.3, predicted_ego + target_gap)
    actor_time = arrival(a, times)
    progress = np.minimum(0.0, a[:, :, -1])
    residual = times[-1] - progress / np.maximum(speed[:, None], 1.0)
    error = np.abs(np.where(np.isfinite(actor_time), actor_time, residual) - desired)
    e_xy = merge.ego_path.position(e)
    a_xy = merge.actor_path.position(a)
    support = (a <= merge.actor_path.s_end) & (e <= merge.ego_path.s_end)
    radius = max(3.3, ego[5] * 0.6)
    difference = np.linalg.norm(a_xy - e_xy, axis=-1)
    collision = (np.maximum(radius - difference, 0.0) * support).max(axis=-1)
    if len(obstacles):
        local = times[:8]
        xy = obstacles[:, None, :2] + obstacles[:, None, 2:4] * local[None, :, None]
        dr = np.linalg.norm(a_xy[:, :, None, :8] - xy[None, None], axis=-1)
        collision += np.maximum(obstacles[None, None, :, 5, None] * 0.6 + 1.25 - dr, 0).max(axis=(2, 3))
    return np.min(error + 3.3 * collision + 0.08 * np.abs(PROFILE_ACCELS), axis=1)


def verify():
    trace = profiles(-12.0, 4.0, [-2.0, 0.0, 2.0])
    np.testing.assert_allclose(arrival(trace)[0, 1], 3.0)
    assert np.isinf(arrival(trace)[0, 0])
    assert 1.8 < arrival(trace)[0, 2] < 2.1
    np.testing.assert_allclose(profiles(-50.0, 20.0, [2.5])[0, 0], -50.0 + 20.0 * TIMES)
