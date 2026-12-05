"""Closed-loop timing control for the background vehicle on the converging branch."""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from collision_guidance import collision_cost, swept_footprint_cost
from geometry import CORRIDOR, GATE_OFFSET, make_merge
from merge_timing import scheduled_cost
from motion_prior import (ACCEL_SCALE, STRIDE, longitudinal_penalty, pick_within_motion_envelope,
                          sequence_motion_penalty, temporal_rank_penalty, turn_rank_penalty)
from rollout import DT, stable_seed
from third_party_guard import clear_of_third_parties
from utils.collision_helpers import batched_collision_checker
from utils.k_disks_helpers import forward_k_disks


TOP_K = 32
HEADING_PROPOSALS = 8
GAP = 1.6
FORECAST_COST_MARGIN = 1.3
# Rounded P90 from observed_lateral_motion_calibration.json.
LATERAL_CORNER_SPEED_SCALE = 0.61
STARTUP_TURN_RATE_LIMIT = 0.30
MOTION_WEIGHTS = {"risk_route_motion": 1.0, "risk_route_motion_strong": 4.0}
LEARNED_MOTION_WEIGHTS = (Path(__file__).resolve().parent / "waymo_collision_holdout"
                          / "rounds/reference_motion_audit/av2_short_motion_weights.json")
LOCAL_MOTION_CALIBRATION = (Path(__file__).resolve().parent / "interaction_crossing_lower_speed"
                            / "development/target_motion_calibration_2_4s.json")
BOX = [0, 1, 4, 5, 6]
PROFILES = np.array([-2.4, -1.2, 0.0, 1.2, 2.4])


def timing_cost(station, speed, acceleration, remaining_time, lookahead):
    # Start each prediction at the pose the candidate would actually execute.
    horizon = np.clip(remaining_time, 0.25, 3.0)
    expected_speed = np.clip(-station / max(remaining_time, 0.25), 1.5, 16.0)
    if not lookahead:
        return np.abs(speed - expected_speed) + 0.06 * np.abs(acceleration)
    # Search bounded acceleration profiles along the branch at 0.1 s intervals.
    # These are predictions used for scoring. Only the sampled real token is executed.
    intervals = np.clip(horizon - DT * np.arange(30), 0, DT)
    t = np.r_[0, np.cumsum(intervals)]
    desired_progress = np.minimum(-station, expected_speed * horizon)
    end_accel = PROFILES[None, :, None]
    decay = np.exp(-t[None, None, :] / 0.45)
    v = speed[:, None, None] + end_accel * t + (acceleration[:, None, None] - end_accel) * 0.45 * (1 - decay)
    v = np.clip(v, 1.0, 20.0)
    progress = np.sum(0.5 * (v[:, :, :-1] + v[:, :, 1:]) * intervals, axis=-1)
    cost = (np.abs(progress - desired_progress[:, None]) / max(horizon, 0.5) +
            0.22 * np.abs(v[:, :, -1] - expected_speed[:, None]) +
            0.12 * np.abs(acceleration[:, None] - PROFILES) + 0.10 * np.abs(PROFILES))
    return np.min(cost, axis=1)


def exclude_overlaps(candidates, safe, obstacles):
    distance = np.linalg.norm(candidates[:, None, :2] - obstacles[None, :, :2], axis=-1)
    extents = np.linalg.norm(candidates[:, 5:7], axis=-1)[:, None] + np.linalg.norm(obstacles[:, 5:7], axis=-1)
    for j in np.flatnonzero(np.any((distance <= 0.5 * extents) & safe[:, None], axis=0)):
        near = np.flatnonzero(safe & (distance[:, j] <= 0.5 * extents[:, j]))
        if len(near):
            collision = batched_collision_checker(obstacles[j, BOX][None, None], candidates[near][:, None, BOX])
            safe[near[collision[:, 0].astype(bool)]] = False


def heading_proposals(tokens, weights, prior, vocabulary, history, actor_index, *, startup=False):
    """Reserve part of the candidate budget for heading-compatible motion."""
    actor = history[-1][actor_index]
    if startup:
        delta = (vocabulary[:, 2] - vocabulary[tokens[0], 2] + np.pi) % (2 * np.pi) - np.pi
        penalty = np.abs(delta) / (STARTUP_TURN_RATE_LIMIT * DT)
    else:
        penalty = turn_rank_penalty(actor[4] + vocabulary[:, 2], history, actor_index, DT)
    if not np.any(penalty):
        return tokens, weights, ()
    speed = np.linalg.norm(vocabulary[:, :2], axis=1) / DT
    nearby_speed = np.abs(speed - np.linalg.norm(actor[2:4])) <= 1.5
    base_tokens = tokens[:-HEADING_PROPOSALS]
    nearby_speed[base_tokens] = False
    if nearby_speed.sum() < HEADING_PROPOSALS:
        return tokens, weights, ()
    logits = prior.cpu().double().numpy()
    scores = np.where(nearby_speed, logits - penalty, -np.inf)
    selected = np.argsort(-scores, kind="stable")[:HEADING_PROPOSALS]
    newly_added = selected[~np.isin(selected, tokens)]
    if not len(newly_added):
        return tokens, weights, ()
    proposed = np.concatenate((base_tokens, selected))
    return proposed, logits[proposed], newly_added


def anticipate(merge, ego, ego_s, ego_acceleration, s, lateral, speed, previous_speed, remaining, obstacles,
               phase_aware=False, obstacle_horizon=1.2):
    """Plan a small continuous branch-speed envelope for every executable token."""
    times = np.arange(1, 17) * 0.2
    accel = np.array([-2.5, -1.25, 0.0, 1.25, 2.5])
    velocities = np.clip(speed[:, None, None] + accel[None, :, None] * times, 0, 20)
    average = (velocities + np.concatenate((np.broadcast_to(speed[:, None, None], (*velocities.shape[:2], 1)),
                                            velocities[:, :, :-1]), axis=2)) * 0.5
    positions = s[:, None, None] + np.cumsum(average * 0.2, axis=-1)
    ego_speed = np.linalg.norm(ego[2:4])
    ego_velocity = np.maximum(0.0, ego_speed + ego_acceleration * times)
    ego_position = ego_s + np.cumsum(ego_velocity * 0.2)
    actor_xy = merge.actor_path.position(positions)
    ego_xy = merge.ego_path.position(ego_position)
    pair_dist = np.linalg.norm(actor_xy - ego_xy, axis=-1)
    pair_penalty = np.maximum(4.8 - pair_dist, 0)
    if phase_aware:
        known = (positions <= merge.actor_path.s_end) & (ego_position <= merge.ego_path.s_end)
        pair_penalty *= known
        ego_at_merge = (ego_position >= -5.0) & (ego_position <= 3.0)
        target_at_merge = (positions >= -5.0) & (positions <= 3.0)
        pair_penalty += 0.9 * (ego_at_merge & target_at_merge)
    near_times = min(len(times), max(1, int(round(obstacle_horizon / 0.2))))
    other_penalty = np.zeros(pair_penalty.shape[:2])
    if len(obstacles):
        obstacles = obstacles[np.linalg.norm(obstacles[:, :2] - merge.actor_path.position(s[0]), axis=1) < 25]
    if len(obstacles):
        points = obstacles[:, None, :2] + obstacles[:, None, 2:4] * times[:near_times, None]
        distances = np.linalg.norm(actor_xy[:, :, None, :near_times] - points[None, None, :, :, :], axis=-1)
        clearance = (obstacles[:, 5] * 0.5 + 2.1)[None, None, :, None]
        other_penalty = np.maximum(clearance - distances, 0).max(axis=(2, 3))
    step = int(np.clip(np.rint(remaining / 0.2) - 1, 0, len(times) - 1))
    desired_position = np.maximum(s + np.clip(-s / max(remaining, 0.3), 0, 15) * times[step], s)
    desired_position = np.minimum(desired_position, 0.0)
    timing = np.abs(positions[:, :, step] - desired_position[:, None]) / max(0.6, times[step])
    timing += 0.10 * np.abs(accel)[None]
    stabilizer = 0.35 * np.abs(speed - previous_speed) + 0.35 * lateral
    return np.min(timing + 2.4 * pair_penalty.max(axis=-1) + 1.9 * other_penalty, axis=1) + stabilizer


@contextmanager
def steer(env, case, seed, arm, *, observe_proposals=None):
    proposal_arms = {
        "risk_distance_corridor_heading_proposals": "risk_distance_corridor_lookahead",
        "crossing_swept_qualified_window_heading_proposals": "crossing_swept_qualified_window_opportunity_guard",
    }
    startup_proposal_arms = {
        "risk_distance_corridor_startup_proposals": "risk_distance_corridor_lookahead",
        "crossing_swept_qualified_window_startup_proposals": "crossing_swept_qualified_window_opportunity_guard",
    }
    startup_arms = {
        "crossing_swept_short_startup_turn_guard": "crossing_swept_short_opportunity_guard",
        "crossing_swept_qualified_window_startup_turn_guard": "crossing_swept_qualified_window_opportunity_guard",
    }
    startup_rank_arms = {
        "crossing_swept_short_startup_turn_rank": "crossing_swept_short_opportunity_guard",
    }
    use_heading_proposals = arm in proposal_arms
    use_startup_proposals = arm in startup_proposal_arms
    constrain_startup_turn = arm in startup_arms
    rank_startup_turn = arm in startup_rank_arms
    arm = proposal_arms.get(arm, startup_proposal_arms.get(arm, startup_arms.get(arm, startup_rank_arms.get(arm, arm))))
    supported = {"one_step", "multi_step", "multi_ahead", "envelope", "envelope_ahead",
                 "branch_proposals", "branch_proposals_ahead", "phase", "phase_ahead", "nearest",
                 "schedule", "schedule_ahead", "track", "track_ahead", "reactive", "reactive_ahead",
                 "envelope_long_obstacles", "envelope_long_obstacles_ahead", "risk_distance", "risk_distance_corridor_lookahead",
                 "risk_distance_corridor_motion", "risk_distance_corridor_motion_calibrated", "risk_route",
                 "risk_route_guard", "risk_route_uncertainty", "risk_route_motion_envelope",
                 "risk_route_motion_temporal", "risk_route_motion_sequence",
                 "risk_route_motion_learned", "risk_route_correlated_sampling",
                 "risk_route_corridor_lookahead", "crossing_eta", "crossing_eta_guard", "crossing_eta_null", "crossing_footprint",
                 "crossing_transition", "crossing_transition_guard", "crossing_window_guard",
                 "crossing_continuous_guard", "crossing_dense_guard", "crossing_swept_guard", "crossing_prior_turn_guard",
                 "crossing_eta_gated_planar_guard", "crossing_eta_speed_guard",
                 "crossing_swept_third_party_guard", "crossing_swept_opportunity_guard",
                 "crossing_swept_short_opportunity_guard", "crossing_swept_prior_opportunity_guard",
                 "crossing_swept_recovery_opportunity_guard", "crossing_swept_lateral_opportunity_guard",
                 "crossing_swept_turn_opportunity_guard",
                 "crossing_swept_qualified_window_opportunity_guard",
                 "crossing_swept_turn_recovery_opportunity_guard"} | MOTION_WEIGHTS.keys()
    if arm not in supported:
        raise ValueError(f"Invalid merge control arm {arm}")
    merge = make_merge(env.scenario_dict, case)
    if arm == "nearest" and merge.nearest != merge.actor:
        nearest_state = env.data_dict["agent"][-1][merge.nearest]
        ranked = []
        for path in (merge.ego_path, merge.actor_path):
            station, distance, cosine = (float(x[0]) for x in path.project(nearest_state))
            if distance <= CORRIDOR and cosine >= 0.68 and station < -0.5:
                ranked.append((distance, path))
        if not ranked:
            yield {"nearest_incompatible": 1}
            return
        merge = replace(merge, actor=merge.nearest, actor_path=min(ranked, key=lambda x: x[0])[1])
    background = merge.actor
    use_branch_proposals = arm.startswith("branch_proposals")
    phase_aware = arm.startswith("phase")
    reacting = arm.startswith("reactive")
    geometric_proposals = arm.startswith("track")
    motion_weight = MOTION_WEIGHTS.get(arm, 0.0)
    motion_envelope = arm == "risk_route_motion_envelope"
    temporal_rank = arm == "risk_route_motion_temporal"
    learned_sequence = arm == "risk_route_motion_learned"
    correlated_sampling = arm == "risk_route_correlated_sampling"
    calibrated_replacement = arm == "risk_distance_corridor_motion_calibrated"
    regularize_replacement = calibrated_replacement or arm == "risk_distance_corridor_motion"
    replacement_scales = {}
    if calibrated_replacement:
        calibration = json.loads(LOCAL_MOTION_CALIBRATION.read_text(encoding="utf-8"))["summary"]
        replacement_scales = {"accel_scale": calibration["abs_accel_p95_m_s2"]["median"],
                              "jerk_scale": calibration["abs_jerk_p95_m_s3"]["median"]}
        if any(not np.isfinite(v) or v <= 0 for v in replacement_scales.values()):
            raise ValueError("Local motion penalty scales must be finite and positive")
    preserve_turn = arm == "crossing_prior_turn_guard"
    constrain_speed = arm == "crossing_eta_speed_guard"
    recover_third_parties = arm == "crossing_swept_third_party_guard"
    recover_after_opportunity = arm == "crossing_swept_recovery_opportunity_guard"
    constrain_overlap_prior = arm == "crossing_swept_prior_opportunity_guard"
    preserve_lateral_motion = arm == "crossing_swept_lateral_opportunity_guard"
    preserve_turn_history = arm == "crossing_swept_turn_opportunity_guard"
    recover_turn = arm == "crossing_swept_turn_recovery_opportunity_guard"
    qualified_overlap_window = recover_turn or arm == "crossing_swept_qualified_window_opportunity_guard"
    prefer_new_overlap = any((recover_after_opportunity, constrain_overlap_prior, preserve_lateral_motion,
                              preserve_turn_history, qualified_overlap_window)) or arm in {
        "crossing_swept_opportunity_guard", "crossing_swept_short_opportunity_guard",
    }
    overlap_horizon = 2.6 if arm == "crossing_swept_opportunity_guard" else 1.6
    overlap_window = (-GATE_OFFSET - 8., -GATE_OFFSET + 8.) if qualified_overlap_window else (-15., 10.)
    corridor_lookahead = regularize_replacement or preserve_turn or constrain_speed or recover_third_parties or prefer_new_overlap or arm in {"risk_distance_corridor_lookahead", "risk_route_corridor_lookahead",
                                                           "crossing_eta_guard", "crossing_transition_guard",
                                                           "crossing_window_guard", "crossing_continuous_guard",
                                                           "crossing_dense_guard", "crossing_swept_guard", "crossing_eta_gated_planar_guard"}
    road_forecast = not (regularize_replacement or preserve_turn or constrain_speed or recover_third_parties or prefer_new_overlap) and arm not in {"risk_distance", "risk_distance_corridor_lookahead",
                                                               "crossing_window_guard", "crossing_continuous_guard",
                                                               "crossing_dense_guard", "crossing_swept_guard", "crossing_eta_gated_planar_guard"}
    sequence_rank = arm == "risk_route_motion_sequence" or learned_sequence
    sequence_weights = json.loads(LEARNED_MOTION_WEIGHTS.read_text(encoding="utf-8"))["4"] if learned_sequence else None
    use_motion = bool(motion_weight) or motion_envelope or temporal_rank or sequence_rank or preserve_turn
    collision_objective = use_motion or regularize_replacement or constrain_speed or recover_third_parties or prefer_new_overlap or arm in {
        "risk_distance", "risk_distance_corridor_lookahead", "risk_route", "risk_route_guard", "risk_route_uncertainty",
        "risk_route_correlated_sampling",
        "risk_route_corridor_lookahead", "crossing_eta", "crossing_eta_guard", "crossing_eta_null", "crossing_footprint",
        "crossing_transition", "crossing_transition_guard", "crossing_window_guard", "crossing_continuous_guard",
        "crossing_dense_guard", "crossing_swept_guard", "crossing_eta_gated_planar_guard",
    }
    guard_third_parties = recover_third_parties or arm == "risk_route_guard"
    preserve_nominal = arm == "risk_route_uncertainty"
    use_schedule = arm.startswith("schedule") or geometric_proposals or reacting
    use_envelope = (arm.startswith("envelope") or use_branch_proposals or phase_aware or use_schedule
                    or arm == "nearest" or collision_objective)
    desired_gap = -GAP if arm.endswith("ahead") else GAP
    behavior = env.behaviour_model
    original = behavior.predict
    calls = []
    hook = behavior.model.register_forward_hook(lambda _m, _i, out: calls.append(out["action_preds"].detach()))
    release = None
    previous_noise = None
    previous_noise_step = None
    last_overlap_override_step = None
    target_was_changed = False
    stats = dict(guided=0, changed=0, no_feasible_token=0, not_in_context=0, favorable_candidates=0,
                 rank_sum=0, selected_favorable=0, max_k=TOP_K)
    if use_branch_proposals or geometric_proposals:
        stats.update(proposed_outside_top_k=0, selected_outside_top_k=0, recovered_feasible_steps=0)
    if phase_aware:
        stats["kept_prior_action"] = 0
    if guard_third_parties:
        stats.update(guard_filtered_steps=0, guard_no_clear_steps=0)
    if recover_third_parties or recover_after_opportunity:
        stats.update(recovery_checked_steps=0, recovery_risky_steps=0, recovery_changed_steps=0)
    if recover_after_opportunity:
        stats.update(in_corridor_recovery_risky_steps=0, in_corridor_recovery_changed_steps=0)
    if prefer_new_overlap:
        stats.update(overlap_opportunity_steps=0, overlap_override_steps=0)
    if constrain_overlap_prior:
        stats.update(overlap_prior_rejected_steps=0)
    if preserve_lateral_motion:
        stats.update(overlap_lateral_reranked_steps=0)
    if preserve_turn_history:
        stats.update(overlap_turn_reranked_steps=0)
    if use_heading_proposals or use_startup_proposals:
        stats.update(heading_proposal_swaps=0, heading_proposal_selected_steps=0)
    if constrain_startup_turn:
        stats.update(startup_turn_filtered_candidates=0, startup_turn_blocked_steps=0)
    if rank_startup_turn:
        stats.update(startup_turn_ranked_steps=0, startup_turn_reranked_steps=0)
    if recover_turn:
        stats.update(turn_recovery_steps=0, turn_recovery_changed_steps=0)
    if preserve_nominal:
        stats.update(nominal_feasible_steps=0, kept_nominal_uncertain=0)
    if corridor_lookahead:
        stats.update(corridor_filtered_steps=0, corridor_no_clear_steps=0)
    if use_motion:
        stats.update(motion_penalty_active_steps=0, motion_penalty_changed_choices=0)
    if constrain_speed:
        stats.update(planar_speed_restriction_steps=0, planar_speed_restriction_changed_choices=0)
    if regularize_replacement:
        stats.update(corridor_replacements=0, corridor_motion_changed_choices=0)

    def predict(motion_datas, data, correspondences):
        nonlocal release, previous_noise, previous_noise_step, target_was_changed, last_overlap_override_step
        calls.clear()
        result = original(motion_datas, data, correspondences)
        state = data["agent"][-1]
        actor = state[background]
        ego_s, ego_d, ego_cos = (float(x[0]) for x in merge.ego_path.project(env.ego_state))
        time = env.t * DT
        if release is None and ego_s >= 0 and ego_d <= CORRIDOR and ego_cos >= 0.68:
            previous_s = merge.ego_path.project(data["ego"][-1])[0][0]
            release = time - DT * ego_s / (ego_s - previous_s) if previous_s < 0 else time
        if not env.agent_active[background] or env.left_scene[background] or actor[7] != 1:
            return result
        station, offset, cosine = (float(x[0]) for x in merge.actor_path.project(actor))
        outside_crossing = station > 3 or (release is None and (ego_d > 3 or ego_s < -48))
        opportunity_was_used = recover_after_opportunity and stats["overlap_override_steps"] > 0
        recover_outside = (recover_third_parties and target_was_changed) or (opportunity_was_used and station > 3)
        if outside_crossing and not recover_outside:
            return result
        repeats = 2 if behavior.predict_rtgs else 1
        if len(calls) != repeats * len(motion_datas):
            raise RuntimeError("Unexpected number of CtRL-Sim model forwards")
        for i, key in enumerate(motion_datas):
            match = np.flatnonzero(np.asarray(correspondences[key]) == background)
            if not len(match):
                continue
            if len(match) != 1 or match[0] == 0:
                raise RuntimeError("Invalid background vehicle mapping")
            logits = calls[(i + 1) * repeats - 1]
            t = min(behavior.t, logits.shape[2] - 1)
            prior = logits[0, int(match[0]), t] / behavior.action_temperature
            if observe_proposals is not None:
                observe_proposals(env.t, actor.copy(), prior.detach().cpu().numpy().copy(),
                                  int(result["agent_next_action"][background]))
            proposal_budget = len(prior) if geometric_proposals else (128 if use_branch_proposals else TOP_K)
            weights, tokens = torch.topk(prior, proposal_budget)
            weights = weights.cpu().double().numpy()
            tokens = tokens.cpu().numpy()
            vocabulary = env.ctrl_sim_dset.V
            proposal_active = use_heading_proposals or (use_startup_proposals and env.t <= STRIDE)
            if proposal_active:
                tokens, weights, extra_proposals = heading_proposals(
                    tokens, weights, prior, vocabulary, data["agent"], background, startup=use_startup_proposals)
                stats["heading_proposal_swaps"] += len(extra_proposals)
            prior_pick = int(result["agent_next_action"][background])
            if (phase_aware or outside_crossing) and prior_pick not in tokens:
                tokens[-1], weights[-1] = prior_pick, prior[prior_pick].item()
            candidate = forward_k_disks(np.repeat(actor[None], len(tokens), axis=0), tokens,
                                        vocabulary, DT, np.ones(len(tokens)))
            s, d, alignment = merge.actor_path.project(candidate)
            base_speed = np.linalg.norm(actor[2:4])
            speed = np.linalg.norm(candidate[:, 2:4], axis=1)
            acceleration = np.clip((speed - base_speed) / DT, -4.0, 4.0)
            yaw_change = np.abs(np.angle(np.exp(1j * (candidate[:, 4] - actor[4]))))
            safe = ((s >= station - 0.15) & (d <= max(CORRIDOR, offset + 0.05)) &
                    (alignment >= min(0.68, cosine - 0.01)) & (yaw_change <= 0.14) &
                    (speed <= 24) & (np.abs(speed - base_speed) <= 1.5))
            other = env.agent_active & ~env.left_scene
            other[background] = False
            future = forward_k_disks(state[other], result["agent_next_action"][other],
                                     vocabulary, DT, np.ones(other.sum()))
            obstacles = np.vstack((env.ego_state, future))
            if outside_crossing:
                nominal = int(np.flatnonzero(tokens == prior_pick)[0])
                stats["recovery_checked_steps"] += 1
                clear = clear_of_third_parties(candidate, future)
                if clear[nominal]:
                    return result
                stats["recovery_risky_steps"] += 1
                # Downstream lane geometry may be unavailable. Keep bounded
                # changes to the current motion and check immediate occupancy.
                direction = np.array([np.cos(actor[4]), np.sin(actor[4])])
                forward = (candidate[:, :2] - actor[:2]) @ direction >= -0.15
                feasible = clear & forward & (yaw_change <= 0.14) & (speed <= 24) & (abs(speed - base_speed) <= 1.5)
                exclude_overlaps(candidate, feasible, obstacles)
                if feasible.any():
                    replacement = int(np.argmax(np.where(feasible, weights, -np.inf)))
                    result["agent_next_action"][background] = int(tokens[replacement])
                    stats["recovery_changed_steps"] += 1
                return result
            exclude_overlaps(candidate, safe, obstacles)
            ranks = np.arange(len(tokens))
            if geometric_proposals:
                forward_point = merge.actor_path.position(s + np.clip(speed * 0.25, 1.0, 4.0))
                direction = forward_point - candidate[:, :2]
                heading = np.column_stack((np.cos(candidate[:, 4]), np.sin(candidate[:, 4])))
                quality = np.sum(heading * direction, axis=1) / np.maximum(1e-6, np.linalg.norm(direction, axis=1))
                priority = 3.5 * d + 5 * (1 - quality) + 0.5 * np.abs(speed - base_speed)
                allowed = np.argsort(np.where(safe, priority, np.inf), kind="stable")
                prior_ranks = ranks[:TOP_K // 2]
                supplemental = allowed[allowed >= TOP_K // 2][:TOP_K // 2]
                ranks = np.r_[prior_ranks, supplemental]
                stats["proposed_outside_top_k"] += int((ranks >= TOP_K).sum())
                stats["recovered_feasible_steps"] += int(not safe[:TOP_K].any() and safe[ranks].any())
                capped = np.maximum(weights - weights[0], -4.0)
                weights, tokens, s, d, alignment, speed, acceleration, safe, candidate = (
                    array[ranks] for array in (capped, tokens, s, d, alignment, speed, acceleration, safe, candidate))
            elif use_branch_proposals:
                # Preserve half for the prior, then fill the same 32 slots from a broader prior pool.
                # The expensive multi-agent forecast runs on the same budget as the envelope arm.
                geometry_gain = 8.0 * ((offset - d) + 2.0 * (alignment - cosine))
                proposal_order = np.argsort(-(weights + geometry_gain), kind="stable")
                in_prior = ranks < TOP_K // 2
                feasible_extra = proposal_order[~in_prior[proposal_order] & safe[proposal_order]]
                reserve = proposal_order[~in_prior[proposal_order] & ~safe[proposal_order]]
                ranks = np.r_[ranks[in_prior], np.r_[feasible_extra, reserve][:TOP_K // 2]]
                stats["proposed_outside_top_k"] += int((ranks >= TOP_K).sum())
                stats["recovered_feasible_steps"] += int(not safe[:TOP_K].any() and safe[ranks].any())
                weights, tokens, s, d, alignment, speed, acceleration, safe = (
                    array[ranks] for array in (weights, tokens, s, d, alignment, speed, acceleration, safe))
            if not safe.any():
                stats["no_feasible_token"] += 1
                return result
            pre_corridor = None
            if corridor_lookahead:
                projected = candidate.copy()
                projected[:, :2] += projected[:, 2:4] * 0.4
                _, future_offset, _ = merge.actor_path.project(projected)
                stays_in_corridor = future_offset <= CORRIDOR
                if (safe & stays_in_corridor).any():
                    filtered = (safe & ~stays_in_corridor).any()
                    stats["corridor_filtered_steps"] += int(filtered)
                    if regularize_replacement and filtered:
                        pre_corridor = safe.copy()
                    safe &= stays_in_corridor
                else:
                    stats["corridor_no_clear_steps"] += 1
            if guard_third_parties:
                clear = clear_of_third_parties(candidate, future)
                if (safe & clear).any():
                    stats["guard_filtered_steps"] += int((safe & ~clear).any())
                    safe &= clear
                else:
                    stats["guard_no_clear_steps"] += 1
            ego_speed = np.linalg.norm(env.ego_state[2:4])
            past_ego_speed = np.linalg.norm(data["ego"][-1][0, 2:4])
            ego_accel = float(np.clip((ego_speed - past_ego_speed) / DT, -1.2, 1.2))
            eta_speed = max(ego_speed, 2.0)
            if use_envelope:
                eta_speed = max(ego_speed + 0.45 * ego_accel, 2.0)
            ego_eta = np.clip(-ego_s / eta_speed, 0, 10) if release is None else release - time
            remaining = ego_eta + desired_gap
            if collision_objective:
                crossing_score = arm.removeprefix("crossing_").removesuffix("_guard") if arm.startswith("crossing_") else None
                if constrain_speed:
                    crossing_score = "eta_gated_planar"
                if recover_third_parties:
                    crossing_score = "swept"
                if prefer_new_overlap:
                    crossing_score = None
                cost = collision_cost(merge, env.ego_state, ego_s, candidate, s, future, DT,
                                      road_forecast=road_forecast, crossing_score=crossing_score,
                                      feasible_actions=safe, include_planar_reference=constrain_speed)
                speed_cost = 0.6 * np.abs(speed - base_speed)
                if constrain_speed:
                    cost, planar_cost = cost
                    planar_cost += speed_cost
                cost += speed_cost
            elif station >= -0.35:
                # Finish clearing the merge after the entry decision is settled.
                cost = np.abs(speed - max(3.0, min(ego_speed, 10.0)))
            elif use_schedule:
                past_gate = None if release is None else release - time
                cost = scheduled_cost(merge, s, speed, env.ego_state, ego_s, ego_accel, past_gate, desired_gap, future,
                                      responsive_actor=actor if reacting else None)
            elif not use_envelope:
                cost = timing_cost(s, speed, acceleration, remaining, lookahead=arm != "one_step")
            else:
                cost = anticipate(merge, env.ego_state, ego_s, ego_accel, s, d, speed, base_speed, remaining,
                                  future, phase_aware=phase_aware,
                                  obstacle_horizon=3.2 if arm.startswith("envelope_long_obstacles") else 1.2)
            geometry = d + 4.5 * (1 - alignment)
            if use_schedule:
                # Prefer a pose whose current heading will still align beyond the next timestamp.
                path_ahead = merge.actor_path.position(s + np.clip(speed * 0.3, 1.0, 4.0))
                direction = path_ahead - candidate[:, :2]
                heading = np.column_stack((np.cos(candidate[:, 4]), np.sin(candidate[:, 4])))
                quality = np.sum(heading * direction, axis=1) / np.maximum(1e-6, np.linalg.norm(direction, axis=1))
                geometry += 2.0 * (1 - quality)
            favorable = safe & (cost <= 1.0)
            scores = weights - 4.0 * cost - (10.0 if use_envelope else 6.0) * geometry
            adjusted = np.where(safe, scores, -np.inf)
            rng = np.random.default_rng(stable_seed(case.get("seed_scene", case["scene"]), seed, env.t, "merge-token"))
            if phase_aware:
                original_index = int(np.flatnonzero(tokens == prior_pick)[0])
                choice = int(np.argmax(adjusted))
                improv = (cost[original_index] + 2.5 * geometry[original_index]) - (cost[choice] + 2.5 * geometry[choice])
                if safe[original_index] and (improv <= 0.18 or station >= -0.35):
                    choice = original_index
                stats["kept_prior_action"] += int(choice == original_index)
            elif use_schedule or collision_objective:
                gumbel = rng.gumbel(size=len(vocabulary))
                if correlated_sampling:
                    from scipy.special import ndtr, ndtri

                    noise = ndtri(np.clip(np.exp(-np.exp(-gumbel)), 1e-12, 1 - 1e-12))
                    if previous_noise is not None:
                        persistence = np.exp(-(env.t - previous_noise_step) * DT / 0.3)
                        noise = persistence * previous_noise + np.sqrt(1 - persistence**2) * noise
                        quantiles = np.clip(ndtr(noise), 1e-12, 1 - 1e-12)
                        gumbel = -np.log(-np.log(quantiles))
                    previous_noise, previous_noise_step = noise, env.t
                sampled = adjusted + gumbel[tokens]
                choice = int(np.argmax(sampled))
                if prefer_new_overlap:
                    gap = swept_footprint_cost(merge, env.ego_state, ego_s, candidate, s, DT,
                                               *overlap_window, .2, overlap_horizon)
                    new_overlap = safe & (gap == 0.)
                    if not new_overlap[choice] and new_overlap.any():
                        stats["overlap_opportunity_steps"] += 1
                        clear = clear_of_third_parties(candidate, future)
                        feasible_opportunity = new_overlap & clear
                        if constrain_overlap_prior:
                            within_prior = weights >= weights[choice] - np.log(2.0)
                            stats["overlap_prior_rejected_steps"] += int(
                                feasible_opportunity.any() and not (feasible_opportunity & within_prior).any())
                            feasible_opportunity &= within_prior
                        if constrain_startup_turn and env.t <= STRIDE:
                            yaw_difference = (candidate[:, 4] - candidate[choice, 4] + np.pi) % (2 * np.pi) - np.pi
                            within_turn = np.abs(yaw_difference) <= STARTUP_TURN_RATE_LIMIT * DT
                            stats["startup_turn_filtered_candidates"] += int((feasible_opportunity & ~within_turn).sum())
                            stats["startup_turn_blocked_steps"] += int(
                                feasible_opportunity.any() and not (feasible_opportunity & within_turn).any())
                            feasible_opportunity &= within_turn
                        if feasible_opportunity.any():
                            opportunity_scores = np.where(feasible_opportunity, sampled, -np.inf)
                            alternative = int(np.argmax(opportunity_scores))
                            if rank_startup_turn and env.t <= STRIDE:
                                yaw_delta = (candidate[:, 4] - candidate[choice, 4] + np.pi) % (2 * np.pi) - np.pi
                                penalty = np.abs(yaw_delta) / (STARTUP_TURN_RATE_LIMIT * DT)
                                reranked = int(np.argmax(opportunity_scores - penalty))
                                stats["startup_turn_ranked_steps"] += 1
                                stats["startup_turn_reranked_steps"] += int(reranked != alternative)
                                alternative = reranked
                            if preserve_lateral_motion:
                                normal = np.array([-np.sin(actor[4]), np.cos(actor[4])])
                                lateral_delta = np.abs((candidate[:, 2:4] - candidate[choice, 2:4]) @ normal)
                                yaw_delta = candidate[:, 4] - candidate[choice, 4]
                                corner_delta = lateral_delta + 0.5 * actor[5] * np.abs(np.sin(yaw_delta)) / DT
                                reranked = int(np.argmax(opportunity_scores - corner_delta / LATERAL_CORNER_SPEED_SCALE))
                                stats["overlap_lateral_reranked_steps"] += int(reranked != alternative)
                                alternative = reranked
                            if preserve_turn_history:
                                deviation = turn_rank_penalty(candidate[:, 4], data["agent"], background, DT)
                                excess = np.maximum(deviation - deviation[choice], 0.0)
                                reranked = int(np.argmax(opportunity_scores - excess))
                                stats["overlap_turn_reranked_steps"] += int(reranked != alternative)
                                alternative = reranked
                            choice = alternative
                            stats["overlap_override_steps"] += 1
                            last_overlap_override_step = env.t
                    if (recover_turn and last_overlap_override_step is not None
                            and 0 < env.t - last_overlap_override_step <= STRIDE):
                        clear = clear_of_third_parties(candidate, future)
                        if clear[choice]:
                            same_contact = new_overlap == new_overlap[choice]
                            similar_speed = np.abs(speed - speed[choice]) <= ACCEL_SCALE * DT
                            feasible_recovery = safe & clear & same_contact & similar_speed
                            penalty = turn_rank_penalty(candidate[:, 4], data["agent"], background, DT)
                            recovered = int(np.argmax(np.where(feasible_recovery, sampled - penalty, -np.inf)))
                            stats["turn_recovery_steps"] += 1
                            stats["turn_recovery_changed_steps"] += int(recovered != choice)
                            choice = recovered
                if opportunity_was_used:
                    clear = clear_of_third_parties(candidate, future)
                    if not clear[choice]:
                        stats["in_corridor_recovery_risky_steps"] += 1
                        clear_and_safe = clear & safe
                        if clear_and_safe.any():
                            choice = int(np.argmax(np.where(clear_and_safe, sampled, -np.inf)))
                            stats["in_corridor_recovery_changed_steps"] += 1
                if constrain_speed:
                    planar_scores = weights - 4.0 * planar_cost - 10.0 * geometry + gumbel[tokens]
                    planar_choice = int(np.argmax(np.where(safe, planar_scores, -np.inf)))
                    within = safe & (np.abs(speed - speed[planar_choice]) <= ACCEL_SCALE * DT)
                    alternative = int(np.argmax(np.where(within, sampled, -np.inf)))
                    stats["planar_speed_restriction_steps"] += int(np.any(safe & ~within))
                    stats["planar_speed_restriction_changed_choices"] += int(choice != alternative)
                    choice = alternative
                if pre_corridor is not None:
                    unfiltered = int(np.argmax(np.where(pre_corridor, scores + gumbel[tokens], -np.inf)))
                    if not safe[unfiltered]:
                        penalty = longitudinal_penalty(speed, data["agent"], background, DT, **replacement_scales)
                        alternative = int(np.argmax(sampled - penalty))
                        stats["corridor_replacements"] += 1
                        stats["corridor_motion_changed_choices"] += int(choice != alternative)
                        choice = alternative
                if use_motion:
                    if sequence_rank:
                        penalty = sequence_motion_penalty(candidate, data["agent"], background, vocabulary, DT,
                                                           weights=sequence_weights)
                        alternative = int(np.argmax(sampled - penalty))
                    elif temporal_rank:
                        penalty = temporal_rank_penalty(speed, candidate[:, 4], data["agent"], background, DT)
                        alternative = int(np.argmax(sampled - penalty))
                    elif preserve_turn:
                        penalty = turn_rank_penalty(candidate[:, 4], data["agent"], background, DT)
                        alternative = int(np.argmax(sampled - penalty))
                    else:
                        penalty = longitudinal_penalty(speed, data["agent"], background, DT)
                        alternative = (pick_within_motion_envelope(sampled, penalty, safe) if motion_envelope
                                       else int(np.argmax(sampled - motion_weight * penalty)))
                    stats["motion_penalty_active_steps"] += int((safe & (penalty > 0)).any())
                    stats["motion_penalty_changed_choices"] += int(choice != alternative)
                    choice = alternative
            else:
                choice = int(np.argmax(adjusted + rng.gumbel(size=len(tokens))))
            if preserve_nominal:
                nominal = np.flatnonzero(safe & (tokens == prior_pick))
                if len(nominal):
                    reference = int(nominal[0])
                    stats["nominal_feasible_steps"] += 1
                    if cost[reference] - cost[choice] <= FORECAST_COST_MARGIN:
                        stats["kept_nominal_uncertain"] += int(choice != reference)
                        choice = reference
            stats["guided"] += 1
            if proposal_active:
                stats["heading_proposal_selected_steps"] += int(tokens[choice] in extra_proposals)
            changed = tokens[choice] != prior_pick
            stats["changed"] += int(changed)
            target_was_changed = target_was_changed or changed
            stats["favorable_candidates"] += int(favorable.any())
            stats["selected_favorable"] += int(favorable[choice])
            stats["rank_sum"] += int(ranks[choice]) + 1
            if use_branch_proposals or geometric_proposals:
                stats["selected_outside_top_k"] += int(ranks[choice] >= TOP_K)
            result["agent_next_action"][background] = int(tokens[choice])
            return result
        stats["not_in_context"] += 1
        return result

    behavior.predict = predict
    try:
        yield stats
    finally:
        behavior.predict = original
        hook.remove()
