"""SAGE-inspired test-time latent steering; no weight interpolation/LMC claim.

The decoder remains frozen. Optimize one actor's latent to an explicitly
specified position, with latent trust region and penalties for collateral
changes, then interpolate between the original and optimized latent.
"""
import torch


def interpolate_latents(base, endpoint, intensity):
    if not 0 <= intensity <= 1:
        raise ValueError('Intensity must be in [0,1]')
    if base.shape != endpoint.shape:
        raise ValueError('Latent endpoint shapes must agree')
    return base + intensity * (endpoint-base)


def optimize_endpoint(base, decode, target_actor, target_xy, steps=40,
                      learning_rate=.08, budget=.35, anchor_actor=0):
    """Only target actor latent changes; RMS budget is per target latent.

    decode returns physical actor states (xy first) and lane points. Other
    outputs can still change through attention, so constrain them in the loss.
    No optimizer/model weights are updated; this is per-input optimization.
    """
    if target_actor == anchor_actor or not 0 <= target_actor < len(base):
        raise ValueError('Target must differ from the anchor actor')
    if budget < 0:
        raise ValueError('Negative trust region')
    base=base.detach()
    with torch.no_grad():
        base_states,base_lanes=decode(base)
        base_states=base_states.detach();base_lanes=base_lanes.detach()
    delta=torch.zeros_like(base[target_actor],requires_grad=True)
    optimizer=torch.optim.Adam([delta],lr=learning_rate)
    other=torch.arange(len(base),device=base.device)!=target_actor
    best=None;best_loss=float('inf')
    for _ in range(steps):
        optimizer.zero_grad()
        changed=base.clone();changed[target_actor]=base[target_actor]+delta
        states,lanes=decode(changed)
        loss=(states[target_actor,:2]-target_xy).square().mean()
        loss=loss+2.*(states[anchor_actor,:2]-base_states[anchor_actor,:2]).square().mean()
        loss=loss+.5*(states[other,:2]-base_states[other,:2]).square().mean()
        loss=loss+.5*(lanes-base_lanes).square().mean()+.05*delta.square().mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite latent objective')
        if float(loss)<best_loss:
            best_loss=float(loss);best=delta.detach().clone()
        loss.backward();optimizer.step()
        with torch.no_grad():
            rms=delta.square().mean().sqrt()
            delta.mul_(torch.clamp(torch.as_tensor(budget,device=delta.device)/rms.clamp_min(1e-12),max=1.))
    result=base.clone()
    if best is not None:result[target_actor]+=best
    return result.detach()
