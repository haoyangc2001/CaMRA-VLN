"""Minimum-cost reach-avoid signals for the IsaacLab locomotion environment."""

from __future__ import annotations

import torch


def _cfg(env, name: str, default):
    cfg = getattr(env.cfg, "mcra", None)
    return getattr(cfg, name, default) if cfg is not None else default


def initialize_state(env) -> None:
    """Create vectorized MCRA state buffers on the environment device."""
    if hasattr(env, "mcra_budget"):
        return
    device = env.device
    n = env.num_envs
    env.mcra_budget = torch.full((n,), float(_cfg(env, "budget_init", 1.0)), device=device)
    env.mcra_avoid = torch.zeros(n, dtype=torch.bool, device=device)
    env.mcra_reach = torch.zeros(n, dtype=torch.bool, device=device)
    env.mcra_reach_streak = torch.zeros(n, dtype=torch.long, device=device)
    env.mcra_cost = torch.zeros(n, device=device)
    # Observation terms can be evaluated while ManagerBasedEnv is still being
    # constructed, before the convenience ``num_actions`` property exists.
    # The action manager is already available at that point and is the
    # canonical source of the flattened action dimension.
    action_dim = getattr(env, "num_actions", None)
    if action_dim is None:
        action_dim = env.action_manager.total_action_dim
    env.mcra_prev_action = torch.zeros(n, int(action_dim), device=device)
    env.mcra_danger_done = torch.zeros(n, dtype=torch.bool, device=device)
    env.mcra_reach_done = torch.zeros(n, dtype=torch.bool, device=device)
    env.mcra_timeout = torch.zeros(n, dtype=torch.bool, device=device)


def reset_state(env, env_ids) -> None:
    """Reset only the selected environments; this is the only avoid reset path."""
    initialize_state(env)
    env.mcra_budget[env_ids] = float(_cfg(env, "budget_init", 1.0))
    env.mcra_avoid[env_ids] = False
    env.mcra_reach[env_ids] = False
    env.mcra_reach_streak[env_ids] = 0
    env.mcra_cost[env_ids] = 0.0
    env.mcra_prev_action[env_ids] = 0.0
    env.mcra_danger_done[env_ids] = False
    env.mcra_reach_done[env_ids] = False
    env.mcra_timeout[env_ids] = False


def dangerous_state(env, terminated: torch.Tensor | None = None) -> torch.Tensor:
    """Return the existing NaVILA dangerous set as a vectorized boolean tensor."""
    initialize_state(env)
    danger = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    active_terms = set(env.termination_manager.active_terms)
    for name in ("base_contact", "hip_contact", "head_contact", "leg_contact", "bad_orientation"):
        if name in active_terms:
            danger |= env.termination_manager.get_term(name)
    if terminated is not None:
        danger |= terminated
    return danger


def control_cost(env, action: torch.Tensor) -> torch.Tensor:
    """Compute the non-negative, normalized control cost for one control step."""
    initialize_state(env)
    asset = env.scene["robot"]
    action = action.to(device=env.device, dtype=torch.float32)
    torque_power = torch.mean(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=1) / 40.0
    action_change = torch.mean(torch.square(action - env.mcra_prev_action), dim=1)
    joint_acc = torch.mean(torch.square(asset.data.joint_acc), dim=1) / 100.0
    command = env.command_manager.get_command("base_velocity")
    velocity_error = torch.linalg.norm(command[:, :2] - asset.data.root_lin_vel_b[:, :2], dim=1)
    velocity_error = velocity_error + torch.abs(command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    velocity_error = velocity_error / 2.0
    weights = _cfg(env, "cost_weights", (0.35, 0.25, 0.20, 0.20))
    # Convert the normalized instantaneous effort/smoothness signal into a
    # per-control-period budget consumption.  This keeps z informative over a
    # full episode instead of exhausting a unit budget in the first step.
    cost_scale = float(_cfg(env, "cost_scale", 0.02))
    terms = torch.stack(
        [
            torch.clamp(torque_power, 0.0, 1.0),
            torch.clamp(action_change, 0.0, 1.0),
            torch.clamp(joint_acc, 0.0, 1.0),
            torch.clamp(velocity_error, 0.0, 1.0),
        ],
        dim=1,
    )
    cost = torch.sum(terms * torch.as_tensor(weights, device=env.device), dim=1)
    env.mcra_prev_action.copy_(action)
    return torch.clamp(cost * cost_scale, 0.0, 1.0)


def reach_state(env, danger: torch.Tensor) -> torch.Tensor:
    """Update and return the stable local velocity-command Reach signal."""
    initialize_state(env)
    asset = env.scene["robot"]
    command = env.command_manager.get_command("base_velocity")
    lin_error = torch.linalg.norm(command[:, :2] - asset.data.root_lin_vel_b[:, :2], dim=1)
    yaw_error = torch.abs(command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    upright = ~danger
    stable = (lin_error < float(_cfg(env, "reach_vel_threshold", 0.25))) & (
        yaw_error < float(_cfg(env, "reach_yaw_threshold", 0.25))
    ) & upright
    env.mcra_reach_streak = torch.where(stable, env.mcra_reach_streak + 1, torch.zeros_like(env.mcra_reach_streak))
    env.mcra_reach = env.mcra_reach_streak >= int(_cfg(env, "reach_window", 5))
    return env.mcra_reach


def budget_observation(env) -> torch.Tensor:
    initialize_state(env)
    return env.mcra_budget.unsqueeze(-1)


def avoid_observation(env) -> torch.Tensor:
    initialize_state(env)
    return env.mcra_avoid.float().unsqueeze(-1)
