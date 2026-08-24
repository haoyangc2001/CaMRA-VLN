"""Fast CPU tests for the MCRA migration contract."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rsl_rl"))

from rsl_rl.algorithms import (discounted_gae, joint_value, mcra_targets,
                                reachability_bellman_target, reachability_min_backup)
from rsl_rl.algorithms import MCRAPPO
from rsl_rl.algorithms.budget_search import feasibility_score, inject_budget, search_minimum_budget
from rsl_rl.modules import MCRAActorCritic
from rsl_rl.storage import RolloutStorage

_mcra_path = ROOT / "isaaclab_exts/omni.isaac.leggedloco/omni/isaac/leggedloco/leggedloco/mdp/mcra.py"
_spec = importlib.util.spec_from_file_location("mcra_state_test", _mcra_path)
mcra_state = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcra_state)


class CoreTest(unittest.TestCase):
    def test_budget_search_bisection_and_infeasible_mask(self):
        observations = torch.zeros(3, 6)
        observations[:, 0] = torch.arange(3)

        def cost_value(obs):
            # First state has root z=0.35; second is feasible at z=0; third
            # remains infeasible throughout the requested interval.
            return torch.where(
                obs[:, 0:1] == 0,
                torch.full((obs.shape[0], 1), 0.35),
                torch.where(obs[:, 0:1] == 1, torch.zeros((obs.shape[0], 1)), torch.full((obs.shape[0], 1), 2.0)),
            )

        def reach_value(obs):
            return torch.full((obs.shape[0], 1), -0.1)

        result = search_minimum_budget(
            observations,
            cost_value,
            reach_value,
            lower=0.0,
            upper=1.0,
            iterations=8,
        )
        self.assertEqual(result.feasible.tolist(), [[True], [True], [False]])
        self.assertEqual(result.infeasible.tolist(), [[False], [False], [True]])
        self.assertAlmostEqual(result.budget[0].item(), 0.35, delta=1.0 / 256.0)
        self.assertAlmostEqual(result.budget[1].item(), 0.0, delta=1.0e-6)
        self.assertAlmostEqual(result.budget[2].item(), 1.0, delta=1.0e-6)
        injected = inject_budget(observations, result.budget)
        self.assertTrue(torch.allclose(injected[:, -2], result.budget[:, 0]))
        self.assertTrue(torch.allclose(feasibility_score(torch.ones(3, 1), torch.full((3, 1), -1.0), torch.ones(3, 1)), torch.zeros(3, 1)))

    def test_state_persistence_and_reach_window(self):
        class Cfg:
            budget_init = 1.0; budget_min = 0.0; budget_max = 1.0
            reach_vel_threshold = 0.25; reach_yaw_threshold = 0.25; reach_window = 5
            cost_weights = (0.35, 0.25, 0.2, 0.2)
        class Term:
            active_terms = ["base_contact", "bad_orientation"]
            def __init__(self):
                self.terms = {"base_contact": torch.zeros(2, dtype=torch.bool), "bad_orientation": torch.zeros(2, dtype=torch.bool)}
            def get_term(self, name): return self.terms[name]
        class Cmd:
            def __init__(self): self.value = torch.zeros(2, 3)
            def get_command(self, _): return self.value
        class Data:
            def __init__(self):
                self.root_lin_vel_b = torch.zeros(2, 3); self.root_ang_vel_b = torch.zeros(2, 3)
                self.applied_torque = torch.zeros(2, 12); self.joint_vel = torch.zeros(2, 12); self.joint_acc = torch.zeros(2, 12)
        class Env:
            num_envs = 2; device = "cpu"; cfg = type("CfgWrap", (), {"mcra": Cfg()})()
            action_manager = type("AM", (), {"total_action_dim": 12})(); termination_manager = Term(); command_manager = Cmd()
            scene = {"robot": type("Robot", (), {"data": Data()})()}
        env = Env(); mcra_state.initialize_state(env)
        self.assertTrue(torch.equal(env.mcra_budget, torch.ones(2)))
        for _ in range(4):
            self.assertFalse(mcra_state.reach_state(env, torch.zeros(2, dtype=torch.bool)).any())
        self.assertTrue(mcra_state.reach_state(env, torch.zeros(2, dtype=torch.bool)).all())
        env.termination_manager.terms["base_contact"][0] = True
        env.mcra_avoid |= mcra_state.dangerous_state(env)
        env.termination_manager.terms["base_contact"][0] = False
        env.mcra_avoid |= mcra_state.dangerous_state(env)
        self.assertTrue(env.mcra_avoid[0])
        mcra_state.reset_state(env, torch.tensor([0]))
        self.assertFalse(env.mcra_avoid[0])

    def test_targets_and_terminal_semantics(self):
        target = reachability_bellman_target(
            torch.zeros(3, 1), torch.full((3, 1), 0.5),
            torch.tensor([[1], [0], [0]], dtype=torch.bool),
            torch.tensor([[0], [1], [0]], dtype=torch.bool),
            torch.tensor([[0], [0], [1]], dtype=torch.bool), gamma=0.9,
        )
        self.assertTrue(torch.allclose(target, torch.tensor([[0.0], [1.0], [0.45]])))
        self.assertTrue(torch.equal(
            reachability_min_backup(torch.tensor([1.0, 0.4]), torch.tensor([0.5, 0.9]), 0.9),
            torch.tensor([0.45, 0.4]),
        ))
        self.assertGreaterEqual(joint_value(torch.tensor([[0.2]]), torch.tensor([[0.4]]), torch.tensor([[0.1]])).item(), 0.2)

    def test_rollout_fields_and_generators(self):
        fields = ("cost", "budget", "avoid", "reach", "cost_value", "reach_value", "joint_value",
                  "danger_done", "reach_done", "timeout")
        storage = RolloutStorage(2, 3, [4], [5], [2], mcra_fields=fields)
        for step in range(3):
            tr = RolloutStorage.Transition()
            tr.observations = torch.zeros(2, 4)
            tr.critic_observations = torch.zeros(2, 5)
            tr.actions = torch.zeros(2, 2)
            tr.rewards = torch.zeros(2)
            tr.dones = torch.tensor([0, int(step == 1)])
            tr.values = torch.zeros(2, 1)
            tr.actions_log_prob = torch.zeros(2, 1)
            tr.action_mean = torch.zeros(2, 2)
            tr.action_sigma = torch.ones(2, 2)
            tr.mcra = {name: torch.full((2,), float(step)) for name in fields}
            storage.add_transitions(tr)
        batch = next(storage.mini_batch_generator(1, 1))
        self.assertEqual(len(batch), 12)
        self.assertEqual(set(batch[-1]), set(fields))
        self.assertEqual(tuple(storage.mcra_data["cost"].shape), (3, 2, 1))

    def test_network_and_update(self):
        model = MCRAActorCritic(8, 10, 2, actor_hidden_dims=[16, 8], critic_hidden_dims=[16, 8])
        alg = MCRAPPO(model, num_learning_epochs=1, num_mini_batches=1, learning_rate=1e-3, device="cpu")
        fields = ("cost", "budget", "avoid", "reach", "cost_value", "reach_value", "joint_value",
                  "danger_done", "reach_done", "timeout")
        alg.init_storage(2, 3, [8], [10], [2], mcra_fields=fields)
        obs, critic = torch.randn(2, 8), torch.randn(2, 10)
        for _ in range(3):
            alg.act(obs, critic)
            alg.process_env_step(torch.rand(2), torch.zeros(2, dtype=torch.long), {"mcra": {
                "cost": torch.rand(2), "budget": torch.rand(2), "avoid": torch.zeros(2),
                "reach": torch.zeros(2), "danger_done": torch.zeros(2), "reach_done": torch.zeros(2),
                "timeout": torch.zeros(2),
            }})
        alg.compute_returns(critic)
        stats = alg.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
