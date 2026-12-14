"""Probability-constrained lead control for closed-loop simulation."""
from contextlib import contextmanager

import numpy as np
from scipy.special import softmax

from run import Route, forward_k_disks, stable_seed


TOP_K = 128
KL_LIMIT = 0.22
DURATION_S = 5.0


def bounded_tilt(logits, utility):
    """Tilt the admissible-token prior while bounding KL(q || p) in nats."""
    prior = softmax(logits)
    lo = 0.0
    hi = 8.0
    for _ in range(18):
        scale = (lo + hi) / 2
        posterior = softmax(logits + scale * utility)
        kl = np.sum(posterior * (np.log(np.maximum(posterior, 1e-300))
                                - np.log(np.maximum(prior, 1e-300))))
        if kl <= KL_LIMIT:
            lo = scale
        else:
            hi = scale
    posterior = softmax(logits + lo * utility)
    kl = np.sum(posterior * (np.log(np.maximum(posterior, 1e-300))
                            - np.log(np.maximum(prior, 1e-300))))
    return posterior, float(kl)


@contextmanager
def lead_control(env, target, scene, seed, route_points, adaptive):
    """Use only current simulator observations and the frozen action decoder."""
    behavior = env.behaviour_model
    original = behavior.predict
    route = Route(route_points)
    diagnostic = []
    logits_calls = []
    hit_band = False
    dt = env.dt
    ego_previous_speed = None
    lead_previous_speed = None
    hook = behavior.model.register_forward_hook(
        lambda _model, _args, output: logits_calls.append(output["action_preds"].detach())
    )

    def predict(motion, data, correspondence):
        nonlocal hit_band, ego_previous_speed, lead_previous_speed
        logits_calls.clear()
        result = original(motion, data, correspondence)
        if hit_band or env.t * dt >= DURATION_S:
            return result
        states = data["agent"][-1]
        current = states[target]
        ego = env.ego_state
        old_speed = np.linalg.norm(current[2:4])
        ego_speed_now = np.linalg.norm(ego[2:4])
        ego_accel = 0. if ego_previous_speed is None else (ego_speed_now - ego_previous_speed) / dt
        last_accel = 0. if lead_previous_speed is None else (old_speed - lead_previous_speed) / dt
        lead_previous_speed, ego_previous_speed = old_speed, ego_speed_now
        if not env.agent_active[target] or env.left_scene[target] or current[7] != 1:
            return result
        target_rows = [(k, list(correspondence[packet])[1:].index(target) + 1)
                       for k, packet in enumerate(motion)
                       if target in list(correspondence[packet])[1:]]
        if not target_rows:
            return result
        assert len(target_rows) == 1
        repeats = 2 if behavior.predict_rtgs else 1
        assert len(logits_calls) == repeats * len(motion)
        packet_index, row = target_rows[0]
        token_index = min(behavior.t, behavior.cfg_dataset.train_context_length - 1)
        all_logits = logits_calls[(packet_index + 1) * repeats - 1][0, row, token_index]
        all_logits = all_logits.double().cpu().numpy() / behavior.action_temperature
        gap, ego_speed, _, same, tangent = route.relation(ego, current[None])
        if not same[0] or gap[0] <= 0.8 or ego_speed < 2. or old_speed < 1.5:
            return result
        closing = ego_speed - float(current[2:4] @ tangent[0])
        if adaptive and closing > 0 and gap[0] / closing <= 1.5 and ego_accel <= -1.:
            hit_band = True
            return result
        if adaptive:
            # Constant-acceleration projection over 2 s, aiming for a short positive gap.
            desired = np.clip((2.0 - gap[0] + 2.0 * closing) / 2.0
                              + np.clip(ego_accel, -2.0, 0.0), -4.5, 0.)
        else:
            desired = -3.5
        tokens = np.argsort(-all_logits, kind="stable")[:TOP_K]
        vocab = env.ctrl_sim_dset.V
        future = forward_k_disks(np.repeat(current[None], len(tokens), axis=0),
                                 tokens, vocab, dt, np.ones(len(tokens)))
        new_gap, _, _, on_route, _ = route.relation(ego, future)
        acceleration = (np.linalg.norm(future[:, 2:4], axis=1) - old_speed) / dt
        vector_accel = np.linalg.norm(future[:, 2:4] - current[2:4], axis=1) / dt
        yaw_rate = np.abs(np.angle(np.exp(1j * (future[:, 4] - current[4])))) / dt
        feasible = (new_gap > .8) & on_route & (acceleration >= -5.5) & (
            acceleration <= 3.) & (vector_accel <= 6.) & (yaw_rate <= .65)
        if not feasible.any() or not np.isfinite(all_logits[tokens[feasible]]).all():
            return result
        # Smooth longitudinal reference. A shared budget limits departure from the
        # decoder distribution over the feasible tokens in both arms.
        tokens = tokens[feasible]
        a = acceleration[feasible]
        utility = -np.abs(a - desired) / 4.5 - .15 * np.abs(a - last_accel) / 4.5
        posterior, kl = bounded_tilt(all_logits[tokens], utility)
        rng = np.random.default_rng(stable_seed(scene, seed, env.t, "bounded-lead"))
        chosen = int(rng.choice(len(tokens), p=posterior))
        diagnostic.append(dict(step=int(env.t), gap=float(gap[0]),
                               desired_acceleration=float(desired), kl=kl,
                               candidates=len(tokens), selected_acceleration=float(a[chosen]),
                               retained_mass=float(softmax(all_logits)[tokens].sum()),
                               changed=int(tokens[chosen]) != int(result["agent_next_action"][target])))
        result["agent_next_action"][target] = int(tokens[chosen])
        return result

    behavior.predict = predict
    try:
        yield diagnostic
    finally:
        behavior.predict = original
        hook.remove()
