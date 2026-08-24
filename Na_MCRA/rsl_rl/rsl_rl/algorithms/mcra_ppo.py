"""Phase-1 MCRA PPO update implemented on top of the local RSL-RL API."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from .mcra_targets import joint_value, mcra_targets
from .ppo import PPO
from rsl_rl.storage import RolloutStorage


class MCRAPPO(PPO):
    """PPO with separate actor, cost-value and reachability-value updates."""

    def __init__(self, actor_critic, *args, **kwargs):
        super().__init__(actor_critic, *args, **kwargs)
        self.actor_optimizer = optim.Adam(self.actor_critic.actor.parameters(), lr=self.learning_rate)
        self.cost_optimizer = optim.Adam(self.actor_critic.cost_critic.parameters(), lr=self.learning_rate)
        self.reach_optimizer = optim.Adam(self.actor_critic.reach_critic.parameters(), lr=self.learning_rate)
        # The base optimizer is retained for checkpoint compatibility but is
        # not stepped by this class.
        self.last_update_stats = {}

    def act(self, obs, critic_obs):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        self.transition.actions = self.actor_critic.act(obs).detach()
        cost_value = self.actor_critic.evaluate_cost(critic_obs).detach()
        reach_value = self.actor_critic.evaluate_reach(critic_obs).detach()
        budget = critic_obs[..., -2:-1]
        joint = joint_value(reach_value, cost_value, budget).detach()
        self.transition.values = joint
        self.transition.mcra.update(
            {"cost_value": cost_value, "reach_value": reach_value, "joint_value": joint}
        )
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def compute_returns(self, last_critic_obs):
        last_cost = self.actor_critic.evaluate_cost(last_critic_obs).detach()
        last_reach = self.actor_critic.evaluate_reach(last_critic_obs).detach()
        last_budget = last_critic_obs[..., -2:-1]
        last_joint = joint_value(last_reach, last_cost, last_budget).detach()
        data = self.storage.mcra_data
        targets = mcra_targets(
            self.storage.rewards,
            data["cost"],
            data["reach"],
            self.storage.values,
            data["cost_value"],
            data["reach_value"],
            data["budget"],
            self.storage.dones,
            data["danger_done"],
            data["reach_done"],
            data["timeout"],
            last_joint,
            last_cost,
            last_reach,
            gamma=self.gamma,
            lam=self.lam,
        )
        self.storage.advantages.copy_(targets["joint_advantages"])
        self.storage.returns.copy_(targets["joint_returns"])
        self.storage.mcra_targets = targets
        self.storage.mcra_target_data = {
            "cost_returns": targets["cost_returns"].detach(),
            "reach_returns": targets["reach_returns"].detach(),
        }
        # Actor advantage normalization is done once over the rollout.
        self.storage.advantages = (self.storage.advantages - self.storage.advantages.mean()) / (
            self.storage.advantages.std() + 1.0e-8
        )

    def update(self):
        actor_loss_total = cost_loss_total = reach_loss_total = entropy_total = 0.0
        updates = 0
        generator = self.storage.reccurent_mini_batch_generator if self.actor_critic.is_recurrent else self.storage.mini_batch_generator
        for batch in generator(self.num_mini_batches, self.num_learning_epochs):
            (
                obs_batch, critic_obs_batch, actions_batch, old_value_batch, advantages_batch,
                returns_batch, old_log_prob_batch, old_mu_batch, old_sigma_batch,
                hid_states_batch, masks_batch, mcra_batch,
            ) = batch
            self.actor_critic.act(obs_batch)
            log_prob = self.actor_critic.get_actions_log_prob(actions_batch)
            ratio = torch.exp(log_prob - torch.squeeze(old_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            entropy = self.actor_critic.entropy.mean()
            actor_loss = torch.max(surrogate, clipped).mean() - self.entropy_coef * entropy
            cost_pred = self.actor_critic.evaluate_cost(critic_obs_batch)
            reach_pred = self.actor_critic.evaluate_reach(critic_obs_batch)
            cost_target = mcra_batch["cost_returns"].detach()
            reach_target = mcra_batch["reach_returns"].detach()
            cost_loss = (cost_pred - cost_target).square().mean()
            reach_loss = (reach_pred - reach_target).square().mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.actor.parameters(), self.max_grad_norm)
            self.actor_optimizer.step()
            self.cost_optimizer.zero_grad(set_to_none=True)
            cost_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.cost_critic.parameters(), self.max_grad_norm)
            self.cost_optimizer.step()
            self.reach_optimizer.zero_grad(set_to_none=True)
            reach_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.reach_critic.parameters(), self.max_grad_norm)
            self.reach_optimizer.step()
            actor_loss_total += actor_loss.item()
            cost_loss_total += cost_loss.item()
            reach_loss_total += reach_loss.item()
            entropy_total += entropy.item()
            updates += 1
        self.storage.clear()
        denom = max(updates, 1)
        self.last_update_stats = {
            "actor_loss": actor_loss_total / denom,
            "cost_value_loss": cost_loss_total / denom,
            "reach_value_loss": reach_loss_total / denom,
            "entropy": entropy_total / denom,
            "budget_mean": self.storage.mcra_data["budget"].mean().item(),
            "cost_mean": self.storage.mcra_data["cost"].mean().item(),
            "reach_rate": self.storage.mcra_data["reach"].mean().item(),
            "avoid_rate": self.storage.mcra_data["avoid"].mean().item(),
        }
        return self.last_update_stats["cost_value_loss"] + self.last_update_stats["reach_value_loss"], self.last_update_stats["actor_loss"]
