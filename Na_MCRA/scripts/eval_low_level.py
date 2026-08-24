"""Finite-step evaluation for baseline PPO and MCRA-PPO low-level policies."""

from __future__ import annotations

import argparse
import json
import os
import time

from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--load_run", required=True)
parser.add_argument("--checkpoint", default="model_0.pt")
parser.add_argument(
    "--checkpoint_path",
    default=None,
    help="Optional explicit checkpoint path, useful for cross-environment evaluation.",
)
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=48)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--budget_mode", choices=("fixed", "search"), default=None)
parser.add_argument("--budget_search_lower", type=float, default=None)
parser.add_argument("--budget_search_upper", type=float, default=None)
parser.add_argument("--budget_search_iterations", type=int, default=None)
parser.add_argument("--budget_search_period", type=int, default=None)
parser.add_argument("--budget_reach_threshold", type=float, default=None)
parser.add_argument(
    "--log_root",
    default=None,
    help="Directory containing experiment folders; defaults to NA_MCRA_LOG_ROOT or /home/caohy/logs/rsl_rl.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import omni.isaac.lab_tasks  # noqa: F401
from omni.isaac.lab_tasks.utils import get_checkpoint_path, parse_env_cfg
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper
from omni.isaac.leggedloco.config import *  # noqa: F401,F403
from omni.isaac.leggedloco.utils import RslRlVecEnvHistoryWrapper
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.algorithms.budget_search import inject_budget, search_minimum_budget
import cli_args


def main():
    env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args.task, argparse.Namespace(
        seed=args.seed, resume=False, load_run=None, checkpoint=None, save_interval=None,
        run_name=None, logger=None, log_project_name=None, use_cnn=None, use_rnn=False,
        history_length=0,
    ))
    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    log_root = args.log_root or os.environ.get("NA_MCRA_LOG_ROOT", "/home/caohy/logs/rsl_rl")
    root = os.path.join(log_root, agent_cfg.experiment_name)
    path = args.checkpoint_path or get_checkpoint_path(root, args.load_run, args.checkpoint)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs, extras = env.get_observations()
    critic_obs = extras["observations"].get("critic", obs)
    mcra_cfg = getattr(env.unwrapped.cfg, "mcra", None)
    budget_mode = args.budget_mode or getattr(mcra_cfg, "budget_mode", "fixed")
    search_lower = args.budget_search_lower if args.budget_search_lower is not None else getattr(mcra_cfg, "budget_search_lower", 0.0)
    search_upper = args.budget_search_upper if args.budget_search_upper is not None else getattr(mcra_cfg, "budget_search_upper", 1.0)
    search_iterations = args.budget_search_iterations if args.budget_search_iterations is not None else getattr(mcra_cfg, "budget_search_iterations", 8)
    search_period = args.budget_search_period if args.budget_search_period is not None else getattr(mcra_cfg, "budget_search_period", 10)
    reach_threshold = args.budget_reach_threshold if args.budget_reach_threshold is not None else getattr(mcra_cfg, "budget_reach_threshold", 0.0)
    if search_period < 1:
        raise ValueError("budget_search_period must be >= 1")
    model = runner.alg.actor_critic
    selected_budget = critic_obs[:, -2:-1].clone()
    search_latencies = []
    search_feasible = []
    search_infeasible = []
    inference_latencies = []
    step_latencies = []
    action_min = float("inf")
    action_max = float("-inf")
    action_abs_max = 0.0
    command = env.unwrapped.command_manager.get_command("base_velocity")
    robot = env.unwrapped.scene["robot"]
    previous_action = torch.zeros(
        args.num_envs,
        env.unwrapped.action_manager.total_action_dim,
        device=env.unwrapped.device,
    )
    metrics = {"speed_error": [], "yaw_error": [], "action_change": [], "cost": [], "avoid": [], "reach": [], "done": []}
    start = time.perf_counter()
    with torch.inference_mode():
        for step_idx in range(args.steps):
            policy_obs = obs
            policy_critic_obs = critic_obs
            if budget_mode == "search" and step_idx % search_period == 0:
                search_start = time.perf_counter()
                result = search_minimum_budget(
                    critic_obs,
                    model.evaluate_cost,
                    model.evaluate_reach,
                    lower=search_lower,
                    upper=search_upper,
                    iterations=search_iterations,
                    reach_threshold=reach_threshold,
                )
                selected_budget = result.budget
                search_latencies.append((time.perf_counter() - search_start) * 1000.0)
                search_feasible.append(result.feasible.float().mean().item())
                search_infeasible.append(result.infeasible.float().mean().item())
                policy_obs = inject_budget(obs, selected_budget)
                policy_critic_obs = inject_budget(critic_obs, selected_budget)
            elif budget_mode == "search":
                policy_obs = inject_budget(obs, selected_budget)
                policy_critic_obs = inject_budget(critic_obs, selected_budget)
            inference_start = time.perf_counter()
            action = policy(policy_obs)
            inference_latencies.append((time.perf_counter() - inference_start) * 1000.0)
            action_min = min(action_min, action.min().item())
            action_max = max(action_max, action.max().item())
            action_abs_max = max(action_abs_max, action.abs().max().item())
            metrics["action_change"].append((action - previous_action).square().mean().item())
            previous_action = action.clone()
            step_start = time.perf_counter()
            obs, reward, done, info = env.step(action)
            step_latencies.append((time.perf_counter() - step_start) * 1000.0)
            critic_obs = info.get("observations", {}).get("critic", policy_critic_obs)
            command = env.unwrapped.command_manager.get_command("base_velocity")
            metrics["speed_error"].append(torch.linalg.norm(command[:, :2] - robot.data.root_lin_vel_b[:, :2]).mean().item())
            metrics["yaw_error"].append(torch.abs(command[:, 2] - robot.data.root_ang_vel_b[:, 2]).mean().item())
            metrics["done"].append(done.float().mean().item())
            mcra = info.get("mcra", {})
            for key in ("cost", "avoid", "reach"):
                if key in mcra:
                    metrics[key].append(torch.as_tensor(mcra[key]).float().mean().item())
    elapsed = time.perf_counter() - start
    result = {
        "task": args.task,
        "run": args.load_run,
        "checkpoint": args.checkpoint,
        "steps": args.steps,
        "num_envs": args.num_envs,
        "throughput_steps_per_sec": args.steps * args.num_envs / max(elapsed, 1e-9),
        "speed_error_mean": sum(metrics["speed_error"]) / len(metrics["speed_error"]),
        "yaw_error_mean": sum(metrics["yaw_error"]) / len(metrics["yaw_error"]),
        "action_change_mean": sum(metrics["action_change"]) / len(metrics["action_change"]),
        "done_rate": sum(metrics["done"]) / len(metrics["done"]),
        "budget_mode": budget_mode,
        "inference_latency_ms_mean": sum(inference_latencies) / len(inference_latencies),
        "env_step_latency_ms_mean": sum(step_latencies) / len(step_latencies),
        "configured_control_hz": 1.0 / (float(env.unwrapped.cfg.sim.dt) * int(env.unwrapped.cfg.decimation)),
        "action_min": action_min,
        "action_max": action_max,
        "action_abs_max": action_abs_max,
    }
    for key in ("cost", "avoid", "reach"):
        if metrics[key]: result[f"{key}_mean"] = sum(metrics[key]) / len(metrics[key])
    if search_latencies:
        result.update(
            {
                "budget_search_calls": len(search_latencies),
                "budget_search_latency_ms_mean": sum(search_latencies) / len(search_latencies),
                "budget_search_feasible_mean": sum(search_feasible) / len(search_feasible),
                "budget_search_infeasible_mean": sum(search_infeasible) / len(search_infeasible),
                "budget_search_period": search_period,
                "budget_search_iterations": search_iterations,
            }
        )
    print("EVAL_RESULT " + json.dumps(result, sort_keys=True))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
