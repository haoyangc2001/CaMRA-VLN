"""Environment wrapper that adds MCRA state without changing the baseline env."""

from __future__ import annotations

import torch
from collections.abc import Sequence

from omni.isaac.lab.envs import ManagerBasedRLEnv

from . import mdp


class MCRAManagerBasedRLEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with vectorized MCRA bookkeeping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mdp.initialize_state(self)

    def _reset_idx(self, env_ids: Sequence[int]):
        super()._reset_idx(env_ids)
        mdp.reset_state(self, env_ids)

    def step(self, action: torch.Tensor):
        # The base class preserves the original reward, termination and PD path.
        obs, reward, terminated, time_outs, extras = super().step(action)
        danger = mdp.dangerous_state(self, terminated)
        cost = mdp.control_cost(self, action)
        reach = mdp.reach_state(self, danger)
        self.mcra_cost.copy_(cost)
        self.mcra_budget.sub_(cost).clamp_(float(getattr(self.cfg.mcra, "budget_min", 0.0)), float(getattr(self.cfg.mcra, "budget_max", 1.0)))
        self.mcra_avoid |= danger
        self.mcra_danger_done.copy_(danger)
        self.mcra_reach_done.copy_(reach & ~danger)
        self.mcra_timeout.copy_(time_outs)

        # Recompute after bookkeeping so returned observations describe the next state.
        obs = self.observation_manager.compute()
        extras.setdefault("mcra", {})
        extras["mcra"].update(
            {
                "cost": self.mcra_cost.clone(),
                "budget": self.mcra_budget.clone(),
                "avoid": self.mcra_avoid.float().clone(),
                "reach": self.mcra_reach.float().clone(),
                "danger_done": self.mcra_danger_done.clone(),
                "reach_done": self.mcra_reach_done.clone(),
                "timeout": self.mcra_timeout.clone(),
            }
        )
        return obs, reward, terminated, time_outs, extras
