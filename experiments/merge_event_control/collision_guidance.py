"""Target-specific CtRL-Sim baseline and a paired map-forecast ablation."""

from contextlib import contextmanager

import numpy as np

from geometry import GATE_OFFSET


@contextmanager
def target_return_tilt(behavior, target_id):
    """Apply the repository's -10 reward tilt only to the designated vehicle."""
    original = behavior.process_predicted_rtg
    counts = {'target_rtg_calls': 0, 'target_tilt': -10}

    def tilted(rtg_logits, token_index, data, motion, tensor_id, veh_id, is_tilted=False):
        if veh_id != target_id:
            return original(rtg_logits, token_index, data, motion, tensor_id, veh_id, is_tilted)
        prior = behavior.tilt
        try:
            behavior.tilt = counts['target_tilt']
            counts['target_rtg_calls'] += 1
            return original(rtg_logits, token_index, data, motion, tensor_id, veh_id, is_tilted=True)
        finally:
            behavior.tilt = prior

    behavior.process_predicted_rtg = tilted
    try:
        yield counts
    finally:
        behavior.process_predicted_rtg = original


def route_heading(path, station):
    delta = path.position(station + 0.25) - path.position(station - 0.25)
    return delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8)


def anchored_prediction(path, states, stations, speed, times):
    """Preserve the observed position and velocity before converging to the lane."""
    ahead = stations[:, None] + speed[:, None] * times
    tangent = route_heading(path, ahead)
    velocity = speed[:, None] * route_heading(path, stations)
    tau = 0.5
    offset = (states[:, :2] - path.position(stations))[:, None]
    residual = (states[:, 2:4] - velocity)[:, None]
    time = times[None, :, None]
    decay = np.exp(-time / tau)
    correction = residual + offset / tau
    position = path.position(ahead) + decay * (offset + correction * time)
    velocity = speed[:, None, None] * tangent + decay * (residual - correction * time / tau)
    magnitude = np.linalg.norm(velocity, axis=-1, keepdims=True)
    direction = np.where(magnitude > 1e-8, velocity / np.maximum(magnitude, 1e-8), tangent)
    return position, direction


def footprint_gap(ego, candidates, ego_xy, target_xy, ego_dir, target_dir):
    """Largest separating-axis gap between the predicted oriented rectangles."""
    ego_dir = np.broadcast_to(ego_dir, target_xy.shape)
    ego_side = np.stack((-ego_dir[..., 1], ego_dir[..., 0]), axis=-1)
    target_side = np.stack((-target_dir[..., 1], target_dir[..., 0]), axis=-1)
    axes = np.stack((ego_dir, ego_side, target_dir, target_side), axis=-2)
    relative = target_xy - ego_xy
    sep = np.abs(np.einsum("...kd,...d->...k", axes, relative))
    for direction, extent in ((ego_dir, ego[5]), (ego_side, ego[6]),
                              (target_dir, candidates[:, None, 5]), (target_side, candidates[:, None, 6])):
        sep -= 0.5 * np.asarray(extent)[..., None] * np.abs(np.einsum("...kd,...d->...k", axes, direction))
    return sep.max(axis=-1).clip(min=0)


def crossing_occupancy_gap(ego_stations, target_stations, ego_length, target_lengths):
    """Longitudinal clearance to jointly straddling the fixed route crossing."""
    ego_gap = np.maximum(np.abs(ego_stations + GATE_OFFSET) - ego_length / 2, 0)
    target_gap = np.maximum(np.abs(target_stations + GATE_OFFSET) - target_lengths[:, None] / 2, 0)
    return np.hypot(ego_gap, target_gap)


def station_time_interval(station, speed, lower, upper):
    """Return the time interval in which a forward constant-speed forecast is on the scored route."""
    moving = speed > 1e-8
    inside = (station >= lower) & (station <= upper)
    divisor = np.where(moving, speed, 1)
    entry = np.where(moving, (lower - station) / divisor, np.where(inside, -np.inf, np.inf))
    exit_time = np.where(moving, (upper - station) / divisor, np.where(inside, np.inf, -np.inf))
    return entry, exit_time


def simultaneous_time_interval(merge, ego, ego_station, candidates, stations, dt, lower, upper, start, end):
    ego_speed = np.linalg.norm(ego[2:4])
    target_speed = np.linalg.norm(candidates[:, 2:4], axis=1)
    ego_entry, ego_exit = station_time_interval(ego_station + ego_speed * dt, ego_speed,
                                               lower, min(upper, merge.ego_path.s_end))
    actor_entry, actor_exit = station_time_interval(stations, target_speed,
                                                   lower, min(upper, merge.actor_path.s_end))
    entry = np.maximum(np.maximum(ego_entry, actor_entry), start)
    exit_time = np.minimum(np.minimum(ego_exit, actor_exit), end)
    return entry, exit_time


def continuous_planar_cost(merge, ego, ego_station, candidates, stations, dt, lower, upper, start, end):
    """Minimize squared center distance over the simultaneous feasible time interval."""
    entry, exit_time = simultaneous_time_interval(merge, ego, ego_station, candidates, stations, dt,
                                                 lower, upper, start, end)
    feasible = entry <= exit_time
    displacement = candidates[:, :2] - (ego[:2] + dt * ego[2:4])
    velocity = candidates[:, 2:4] - ego[2:4]
    speed_squared = np.sum(velocity * velocity, axis=1)
    closest_time = np.divide(-np.sum(displacement * velocity, axis=1), speed_squared,
                             out=np.full(len(candidates), start), where=speed_squared > 1e-10)
    closest_time = np.where(feasible, np.minimum(np.maximum(closest_time, entry), exit_time), start)
    distance = np.linalg.norm(displacement + closest_time[:, None] * velocity, axis=1)
    return np.where(feasible, np.minimum(distance, 12.0), 12.0)


def swept_axis_constraints(ego, candidates, dt):
    """Return affine inequalities that must all be nonpositive for the boxes to overlap."""
    headings = np.column_stack((np.full(len(candidates), ego[4]), candidates[:, 4]))
    directions = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
    sides = np.stack((-directions[..., 1], directions[..., 0]), axis=-1)
    axes = np.stack((directions[:, 0], sides[:, 0], directions[:, 1], sides[:, 1]), axis=1)
    extents = 0.5 * np.column_stack((np.full(len(candidates), ego[5]), np.full(len(candidates), ego[6]),
                                    candidates[:, 5], candidates[:, 6]))
    radii = np.sum(np.abs(axes @ axes.transpose(0, 2, 1)) * extents[:, None], axis=-1)
    displacement = candidates[:, :2] - (ego[:2] + dt * ego[2:4])
    velocity = candidates[:, 2:4] - ego[2:4]
    intercept = np.einsum("nkd,nd->nk", axes, displacement)
    slope = np.einsum("nkd,nd->nk", axes, velocity)
    offset = np.concatenate((intercept - radii, -intercept - radii), axis=1)
    rate = np.concatenate((slope, -slope), axis=1)
    return offset, rate


def swept_first_overlap(merge, ego, ego_station, candidates, stations, dt, lower, upper, start, end):
    """Find the first predicted contact inside the shared time interval for each action."""
    entry, exit_time = simultaneous_time_interval(merge, ego, ego_station, candidates, stations, dt,
                                                 lower, upper, start, end)
    offset, rate = swept_axis_constraints(ego, candidates, dt)
    bound = np.divide(-offset, rate, out=np.zeros_like(offset), where=rate != 0)
    earliest = np.maximum(entry, np.max(np.where(rate < 0, bound, -np.inf), axis=1))
    latest = np.minimum(exit_time, np.min(np.where(rate > 0, bound, np.inf), axis=1))
    disjoint = ((rate == 0) & (offset > 0)).any(axis=1)
    return np.where(~disjoint & (earliest <= latest), earliest, np.nan)


def swept_footprint_cost(merge, ego, ego_station, candidates, stations, dt, lower, upper, start, end):
    """Minimize the fixed-heading separating-axis gap over the shared time interval."""
    entry, exit_time = simultaneous_time_interval(merge, ego, ego_station, candidates, stations, dt,
                                                 lower, upper, start, end)
    feasible = entry <= exit_time
    entry, exit_time = np.where(feasible, entry, start), np.where(feasible, exit_time, start)
    offset, rate = swept_axis_constraints(ego, candidates, dt)

    # A maximum of affine functions is piecewise linear. An endpoint or a line
    # intersection attains its minimum over a closed interval.
    left, right = np.triu_indices(8, k=1)
    rate_diff = rate[:, left] - rate[:, right]
    crossings = np.divide(offset[:, right] - offset[:, left], rate_diff,
                          out=np.broadcast_to(entry[:, None], rate_diff.shape).copy(), where=np.abs(rate_diff) > 1e-10)
    times = np.column_stack((entry, exit_time, np.clip(crossings, entry[:, None], exit_time[:, None])))
    signed_gap = (offset[:, None] + rate[:, None] * times[..., None]).max(axis=-1).min(axis=-1)
    return np.where(feasible, np.clip(signed_gap, 0, 12), 12.0)


def collision_cost(merge, ego, ego_station, candidates, stations, obstacles, dt, road_forecast, crossing_score=None,
                   *, sample_times=None, feasible_actions=None, include_planar_reference=False):
    """Score closeness at the same future time with a shared feasibility screen."""
    baseline_times = 0.2 * np.arange(1, 14)
    if crossing_score == "dense":
        sample_times = np.linspace(0.2, 2.6, 25)
    times = baseline_times if sample_times is None else sample_times
    ego_speed = np.linalg.norm(ego[2:4])
    target_speed = np.linalg.norm(candidates[:, 2:4], axis=1)
    ego_stations = ego_station + ego_speed * (times + dt)
    target_stations = stations[:, None] + target_speed[:, None] * times
    if road_forecast:
        ego_xy = merge.ego_path.position(ego_stations)
        target_xy = merge.actor_path.position(target_stations)
    else:
        ego_xy = ego[:2] + ego[2:4] * (times + dt)[:, None]
        target_xy = candidates[:, None, :2] + candidates[:, None, 2:4] * times[None, :, None]
    # The station origin is GATE_OFFSET downstream of the actual crossing.
    lower, upper = ((-GATE_OFFSET - 8, -GATE_OFFSET + 8) if crossing_score == "window" else (-15, 10))
    ego_near = (ego_stations >= lower) & (ego_stations <= min(upper, merge.ego_path.s_end))
    target_near = (target_stations >= lower) & (target_stations <= min(upper, merge.actor_path.s_end))
    if crossing_score == "transition":
        ego_points, ego_directions = anchored_prediction(
            merge.ego_path, ego[None], np.array([ego_station]), np.array([ego_speed]), times + dt)
        ego_xy, ego_direction = ego_points[0], ego_directions[0]
        target_xy, target_direction = anchored_prediction(merge.actor_path, candidates, stations, target_speed, times)
        distance = footprint_gap(ego, candidates, ego_xy, target_xy, ego_direction, target_direction)
    elif crossing_score == "footprint":
        distance = footprint_gap(ego, candidates, ego_xy, target_xy, route_heading(merge.ego_path, ego_stations),
                                 route_heading(merge.actor_path, target_stations))
    elif crossing_score == "occupancy":
        distance = crossing_occupancy_gap(ego_stations, target_stations, ego[5], candidates[:, 5])
    else:
        distance = np.linalg.norm(target_xy - ego_xy[None], axis=-1)
    target_cost = np.where(ego_near & target_near, np.minimum(distance, 12.0), 12.0).min(axis=1)
    planar_target_cost = target_cost
    if crossing_score == "continuous":
        target_cost = continuous_planar_cost(merge, ego, ego_station, candidates, stations, dt,
                                             lower, upper, times[0], times[-1])
    elif crossing_score == "swept":
        target_cost = swept_footprint_cost(merge, ego, ego_station, candidates, stations, dt,
                                          lower, upper, times[0], times[-1])
    elif crossing_score in {"eta", "eta_gated_planar"}:
        ego_eta = (-GATE_OFFSET - ego_station) / max(ego_speed, 0.2) - dt
        actor_eta = (-GATE_OFFSET - stations) / np.maximum(target_speed, 0.2)
        eligible = (ego_eta >= 0) & (ego_eta <= times[-1]) & (actor_eta >= 0) & (actor_eta <= times[-1])
        eta_cost = np.where(eligible, np.minimum(5 * np.abs(ego_eta - actor_eta), 12), 12)
        if crossing_score == "eta" or np.ptp(eta_cost[feasible_actions]) > 1e-9:
            target_cost = eta_cost
    elif crossing_score == "eta_null":
        target_cost = np.full(len(candidates), 12.0)
    background_cost = np.zeros(len(candidates))
    if len(obstacles):
        background_target = target_xy
        if sample_times is not None:
            background_target = candidates[:, None, :2] + candidates[:, None, 2:4] * baseline_times[None, :, None]
            if road_forecast:
                background_target = merge.actor_path.position(stations[:, None] + target_speed[:, None] * baseline_times)
        xy = obstacles[:, None, :2] + obstacles[:, None, 2:4] * baseline_times[None, :, None]
        distance = np.linalg.norm(background_target[:, None] - xy[None], axis=-1)
        clearance = 0.5 * obstacles[:, 5] + 2.1
        background_cost = np.maximum(clearance[None, :, None] - distance, 0).max(axis=(1, 2))
    cost = 0.5 * target_cost + 0.9 * background_cost
    if include_planar_reference:
        return cost, 0.5 * planar_target_cost + 0.9 * background_cost
    return cost
