"""Batch-first MCRA value targets and generalized advantages."""

from __future__ import annotations

import torch


def _column(x, *, device=None, dtype=torch.float32):
    return torch.as_tensor(x, device=device, dtype=dtype).reshape(-1, 1) if torch.as_tensor(x).ndim <= 2 else x


def discounted_gae(rewards, values, dones, last_values, gamma=0.99, lam=0.95, bootstrap_mask=None):
    """Compute standard GAE for tensors shaped [T,N,1] or [T,N]."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32, device=rewards.device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=rewards.device)
    last_values = torch.as_tensor(last_values, dtype=torch.float32, device=rewards.device)
    if rewards.ndim == 2:
        rewards, values, dones = rewards.unsqueeze(-1), values.unsqueeze(-1), dones.unsqueeze(-1)
    if bootstrap_mask is None:
        bootstrap_mask = 1.0 - dones
    else:
        bootstrap_mask = torch.as_tensor(bootstrap_mask, dtype=torch.float32, device=rewards.device)
        if bootstrap_mask.ndim == 2:
            bootstrap_mask = bootstrap_mask.unsqueeze(-1)
    advantages = torch.zeros_like(values)
    gae = torch.zeros_like(last_values)
    for step in reversed(range(rewards.shape[0])):
        next_value = last_values if step == rewards.shape[0] - 1 else values[step + 1]
        non_terminal = bootstrap_mask[step]
        delta = rewards[step] + gamma * next_value * non_terminal - values[step]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[step] = gae
    return advantages, advantages + values


def reachability_min_backup(current_h, next_h, gamma=0.99, valid_mask=None):
    """MCRA min backup used for the reachability value recursion."""
    current_h = torch.as_tensor(current_h, dtype=torch.float32)
    next_h = torch.as_tensor(next_h, dtype=torch.float32, device=current_h.device)
    target = torch.minimum(current_h, gamma * next_h)
    if valid_mask is not None:
        valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=current_h.device)
        target = torch.where(valid_mask, target, current_h)
    return target


def reachability_bellman_target(
    reach,
    next_value,
    danger_done,
    reach_done,
    timeout=None,
    gamma=0.99,
):
    """Build success-probability targets with explicit terminal semantics."""
    reach = torch.as_tensor(reach, dtype=torch.float32)
    next_value = torch.as_tensor(next_value, dtype=torch.float32, device=reach.device)
    danger_done = torch.as_tensor(danger_done, dtype=torch.bool, device=reach.device)
    reach_done = torch.as_tensor(reach_done, dtype=torch.bool, device=reach.device)
    if timeout is None:
        timeout = torch.zeros_like(danger_done)
    timeout = torch.as_tensor(timeout, dtype=torch.bool, device=reach.device)
    target = reach + gamma * next_value
    target = torch.where(danger_done, torch.zeros_like(target), target)
    target = torch.where(reach_done, torch.ones_like(target), target)
    # Timeout is not failure; it retains the normal next-state bootstrap.
    target = torch.where(timeout & ~danger_done & ~reach_done, reach + gamma * next_value, target)
    return target.clamp(0.0, 1.0)


def joint_value(v_reach, v_cost, budget):
    """Condition the MCRA value on remaining budget z."""
    v_reach = torch.as_tensor(v_reach, dtype=torch.float32)
    v_cost = torch.as_tensor(v_cost, dtype=torch.float32, device=v_reach.device)
    budget = torch.as_tensor(budget, dtype=torch.float32, device=v_reach.device)
    return torch.maximum(v_reach, v_cost - budget)


def joint_signal(reach, cost):
    """Construct the reference MCRA combined signal g=max(reach,-cost)."""
    reach = torch.as_tensor(reach, dtype=torch.float32)
    cost = torch.as_tensor(cost, dtype=torch.float32, device=reach.device)
    return torch.maximum(reach, -cost)


def mcra_targets(
    rewards,
    costs,
    reach,
    values,
    cost_values,
    reach_values,
    budget,
    dones,
    danger_done,
    reach_done,
    timeout,
    last_value,
    last_cost_value,
    last_reach_value,
    gamma=0.99,
    lam=0.95,
):
    """Return actor, cost and reach targets for one rollout."""
    normal_bootstrap = 1.0 - torch.as_tensor(dones, dtype=torch.float32)
    actor_adv, actor_returns = discounted_gae(rewards, values, dones, last_value, gamma, lam, normal_bootstrap)
    cost_adv, cost_returns = discounted_gae(costs, cost_values, danger_done, last_cost_value, gamma, lam,
                                            1.0 - torch.as_tensor(danger_done, dtype=torch.float32))
    next_reach = torch.cat((reach_values[1:], last_reach_value.unsqueeze(0)), dim=0)
    reach_target = reachability_bellman_target(reach, next_reach, danger_done, reach_done, timeout, gamma)
    reach_adv = reach_target - reach_values
    # Conditioning on z is applied to the rollout value estimate, so lower
    # remaining budget cannot silently make a safety state look less costly.
    total_value = joint_value(reach_values, cost_values, budget)
    total_target = joint_value(reach_target, cost_returns, budget)
    total_adv = total_target - total_value
    return {
        "actor_advantages": actor_adv,
        "actor_returns": actor_returns,
        "cost_advantages": cost_adv,
        "cost_returns": cost_returns,
        "reach_advantages": reach_adv,
        "reach_returns": reach_target,
        "joint_values": total_value,
        "joint_returns": total_target,
        "joint_advantages": total_adv,
    }

