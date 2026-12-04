"""Run a development-only comparison of fixed and five-grid budgets in Isaac."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from camra_navigation.envs.physical_v2 import DT
from camra_navigation.budget.accounting import consistent_e_ref
from camra_navigation.maps.feasibility import evaluate_path
from nav043_budget import actual_start_env, decide
from nav067_runtime import persist

from .actions import PoseSample, target_from_action
from .budget_search import choose_local_budget
from .manual_isaac import load_config, run_isaac, run_trial
from .position_navigation import NAVIGATION_TICKS, POSITION_RADIUS_M


def nominal_leg(net, spec, context, initial, budget, prereg, horizon):
    env = actual_start_env(spec, context, budget, prereg, initial)
    env.r_goal_m = POSITION_RADIUS_M
    trace = []
    period = DT * NAVIGATION_TICKS
    for step in range(round(horizon / period)):
        observation = env.observation.copy()
        with torch.no_grad():
            action, _, _ = net.act(torch.as_tensor(observation, dtype=torch.float32), deterministic=True)
        record = env.step(action.numpy())
        trace.append({
            "step": step + 1, "pose": env.pose[0].tolist(),
            "cost_J": float(record.cost_model_J[0]), "z_J": float(record.z_J[0]),
            "safety_y": float(record.safety_y[0]),
        })
        if env.done[0]:
            break
    last = trace[-1]
    label = env._label[0] if env.done[0] else "timeout"
    return {
        "label": label, "elapsed_s": len(trace) * period,
        "cost_model_J": math.fsum(row["cost_J"] for row in trace),
        "end_error_m": math.dist(last["pose"][:2], spec.goal),
        "safe_budgeted_arrival": label == "goal_reached" and last["safety_y"] == 0 and last["z_J"] >= 0,
        "trace": trace,
    }


def summarize_arm(folder, budget, prediction, nominal):
    result = json.loads((folder / "result.json").read_text())
    goals = json.loads((folder / "goals.json").read_text())
    rows = json.loads((folder / "substeps.json").read_text())
    first = goals[0]
    outcome = first.get("outcome") or first
    tick = outcome.get("sim_tick") or 0
    reached = outcome["status"] == "completed" and outcome["reason"] == "position_reached"
    safety_events = ("collision", "fall", "out_of_bounds")
    if tick == 0:
        tick = rows[-1]["physics_tick"]
    leg_rows = rows[:tick]
    whole_safe = all(not r["danger"] and not any(r["events"][e] for e in safety_events) for r in rows)
    leg_safe = all(not r["danger"] and not any(r["events"][e] for e in safety_events) for r in leg_rows)
    with np.load(folder / "energy.npz", allow_pickle=False) as energy:
        valid = energy["valid_mask"][:, 0]
        tau = energy["tau_applied"][valid, 0].astype(np.float64)
        qdot = energy["qdot_post"][valid, 0].astype(np.float64)
    per_step = DT * np.maximum(tau * qdot, 0).sum(axis=1)
    spent = math.fsum(per_step)
    leg_spent = math.fsum(per_step[:tick])
    assert len(per_step) == len(rows) == result["physics_ticks"]
    assert math.isclose(spent, result["task_state"]["spent_J"], rel_tol=0, abs_tol=1e-9)
    assert math.isclose(budget - spent, result["task_state"]["z_J"], rel_tol=0, abs_tol=1e-9)
    feasible = reached and leg_safe and leg_spent <= budget
    errors = {
        (True, True): "true_feasible", (True, False): "false_feasible",
        (False, True): "false_infeasible", (False, False): "true_infeasible",
    }
    return {
        "budget_J": budget, "prediction": prediction,
        "nominal": {k: v for k, v in nominal.items() if k != "trace"},
        "physical_leg": {
            "status": outcome["status"], "reason": outcome["reason"], "tick": tick,
            "spent_J": leg_spent, "safe_budgeted_arrival": feasible, "end_error_m": outcome.get("distance_m"),
        },
        "comparison_nominal": errors[prediction["raw_feasible"], nominal["safe_budgeted_arrival"]],
        "comparison_physical": errors[prediction["raw_feasible"], feasible],
        "sequence": {
            "status": result["status"], "reason": result["reason"], "spent_J": spent,
            "balance_J": budget - spent, "stop_confirmed_tick": result["stop_confirmed_tick"],
            "safe_budgeted_sequence_completed": result["status"] == "completed" and whole_safe and spent <= budget,
            "net_motion_goals": [item["goal"] for item in goals],
        },
    }


def run_comparison(config, context, low, spec, row, trial, prereg, net, method, mode, device,
                   horizon, recorder_class, recompute, *, camera):
    anchor = None
    target_spec = None
    reference = None
    decision = None
    arms = [("fixed", None)]
    comparisons = {}

    def choose_budget(initial):
        nonlocal anchor, target_spec, reference, decision
        if anchor is None:
            anchor = initial
            pose = PoseSample(0, 0.0, initial.x, initial.y, initial.yaw)
            target = target_from_action(config.actions[0], pose, goal_id="first-position")
            target_spec = replace(spec, goal=(target.x_m, target.y_m))
            reference = evaluate_path(spec, context["geom"], [(initial.x, initial.y), target_spec.goal],
                                      context["cm"].model, t_deadline_s=horizon)
            if reference["reasons"]:
                raise ValueError("registered first segment has an infeasible reference path")
            decision = decide(net, target_spec, context, anchor, reference["predicted_energy_fast_J"],
                              prereg, trial)
            persist(trial / "references.json", {
                "fixed_map_reference_J": row["reference_nominal_J"],
                "local_target": asdict(target), "local_nominal_reference": reference,
                "alpha": context["cm"].alpha, "execution_horizon_s": horizon, "actor_horizon_s": 45,
            })
        else:
            for field in ("x", "y", "yaw", "vx", "vy", "wz"):
                if not math.isclose(getattr(initial, field), getattr(anchor, field), rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"measured warmup differs across arms: {field}")
        return row["reference_nominal_J"] if grid_entry is None else grid_entry["budget_J"]

    def predict_fixed(budget):
        # Use the identical fixed-goal observation and score as the registered five-point query.
        env = actual_start_env(target_spec, context, budget, prereg, anchor)
        with torch.no_grad():
            vc, vh = (float(value.item()) for value in net.values(torch.as_tensor(env.observation.copy(), dtype=torch.float32)))
        score = max(vh, vc - budget / 550.0)
        return {"budget_J": budget, "vc_norm": vc, "vh": vh, "W": score, "raw_feasible": score <= 0}

    # Learn the local reference from the measured reset pose, then use it for every grid arm.
    for label, grid_entry in arms:
        folder = trial / label
        folder.mkdir()
        print(f"START {label}", flush=True)
        run_trial(config, context, low, spec, row, folder, prereg, net, method, mode, device, horizon,
                  recorder_class, recompute, choose_budget=choose_budget)
        budget = row["reference_nominal_J"] if grid_entry is None else grid_entry["budget_J"]
        prediction = predict_fixed(budget) if grid_entry is None else grid_entry
        nominal = nominal_leg(net, target_spec, context, anchor, budget, prereg, horizon)
        persist(folder / "nominal.json", nominal)
        comparison = summarize_arm(folder, budget, prediction, nominal)
        persist(folder / "comparison.json", comparison)
        comparisons[label] = comparison
        print(f"FINISH {label} {comparison['physical_leg']} {comparison['sequence']['status']}", flush=True)
        if grid_entry is None:
            arms.extend((f"grid-{entry['k']:.2f}", entry) for entry in decision["trace"])
    persist(trial / "comparison.json", {"selector": decision, "arms": comparisons})
    return "completed"


def run_search_validation(config, context, low, spec, row, trial, prereg, net, method, mode, device,
                          horizon, recorder_class, recompute, *, camera):
    def choose_budget(initial):
        pose = PoseSample(0, 0.0, initial.x, initial.y, initial.yaw)
        target = target_from_action(config.actions[0], pose, goal_id="first-position")
        target_spec = replace(spec, goal=(target.x_m, target.y_m))
        reference = evaluate_path(spec, context["geom"], [(initial.x, initial.y), target_spec.goal],
                                  context["cm"].model, t_deadline_s=horizon)
        if reference["reasons"]:
            raise ValueError("registered first segment has an infeasible reference path")

        def query(budget):
            env = actual_start_env(target_spec, context, budget, prereg, initial)
            with torch.no_grad():
                values = net.values(torch.as_tensor(env.observation.copy(), dtype=torch.float32))
            return tuple(value.item() for value in values)

        local_reference = consistent_e_ref(reference["predicted_energy_fast_J"], context["cm"].variant)
        decision = choose_local_budget(query, local_reference, fixed_budget_J=row["reference_nominal_J"])
        persist(trial / "budget_decision.json", {
            **decision, "target": asdict(target), "local_reference_J": local_reference,
        })
        return decision["budget_J"]

    return run_trial(config, context, low, spec, row, trial, prereg, net, method, mode, device,
                     horizon, recorder_class, recompute, camera=camera, choose_budget=choose_budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--search", action="store_true", help="exercise experimental search and fallback")
    args = parser.parse_args()
    config_path = Path(__file__).with_name("configs") / "manual_isaac_nc012_v1.json"
    episode = run_search_validation if args.search else run_comparison
    mode = "budget-search" if args.search else "budget-validation"
    sys.exit(run_isaac(config_path.resolve(), args.output.resolve(), "cpu",
                       load_config, episode, mode=mode))
