"""PyTorch actor and value modules for the MCRA low-level controller."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from .actor_critic import get_activation


def _mlp(input_dim: int, output_dim: int, hidden_dims, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(in_dim, hidden_dim), get_activation(activation)))
        in_dim = hidden_dim
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class MCRAActorCritic(nn.Module):
    """Actor plus separate cost/reachability value estimators."""

    is_recurrent = False
    mcra_enabled = True

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=(256, 256, 256),
        critic_hidden_dims=(256, 256, 256),
        activation="elu",
        init_noise_std=1.0,
        mcra_metadata=None,
        **kwargs,
    ):
        super().__init__()
        self.num_actor_obs = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)
        self.actor = _mlp(self.num_actor_obs, self.num_actions, actor_hidden_dims, activation)
        self.cost_critic = _mlp(self.num_critic_obs, 1, critic_hidden_dims, activation)
        self.reach_critic = _mlp(self.num_critic_obs, 1, critic_hidden_dims, activation)
        self._metadata = dict(mcra_metadata or {})
        self._metadata.setdefault("actor_obs_dim", self.num_actor_obs)
        self._metadata.setdefault("critic_obs_dim", self.num_critic_obs)
        self._metadata.setdefault("action_dim", self.num_actions)
        self._metadata.setdefault("mcra_fields", ["budget", "avoid"])
        self.std = nn.Parameter(init_noise_std * torch.ones(self.num_actions))
        self.distribution = None
        Normal.set_default_validate_args = False

    @property
    def metadata(self):
        return dict(self._metadata)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def reset(self, dones=None):
        return None

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate_cost(self, critic_observations):
        return self.cost_critic(critic_observations)

    def evaluate_reach(self, critic_observations):
        return self.reach_critic(critic_observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.evaluate_reach(critic_observations) + self.evaluate_cost(critic_observations)

    def forward(self, observations):
        return self.act_inference(observations)

