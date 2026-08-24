"""Low-frequency Phase-2 minimum-feasible-budget search for MCRA policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class BudgetSearchResult:
    """Result of a batched conservative bisection search."""

    budget: torch.Tensor
    feasible: torch.Tensor
    infeasible: torch.Tensor
    iterations: int
    lower_score: torch.Tensor
    upper_score: torch.Tensor


def feasibility_score(cost_value, reach_value, budget, reach_threshold: float = 0.0):
    """Evaluate F(z)=max(V_cost(o_z)-z, V_reach(o_z)+delta)."""

    cost_value = torch.as_tensor(cost_value, dtype=torch.float32)
    reach_value = torch.as_tensor(reach_value, dtype=torch.float32, device=cost_value.device)
    if cost_value.ndim == 1:
        cost_value = cost_value.unsqueeze(-1)
    if reach_value.ndim == 1:
        reach_value = reach_value.unsqueeze(-1)
    budget = torch.as_tensor(budget, dtype=torch.float32, device=cost_value.device)
    if budget.ndim == 1:
        budget = budget.unsqueeze(-1)
    return torch.maximum(cost_value - budget, reach_value + float(reach_threshold))


def _replace_budget(observations: torch.Tensor, budget: torch.Tensor, budget_index: int) -> torch.Tensor:
    result = observations.clone()
    result[:, budget_index : budget_index + 1] = budget.reshape(-1, 1).to(result)
    return result


def search_minimum_budget(
    critic_observations: torch.Tensor,
    cost_value_fn: Callable[[torch.Tensor], torch.Tensor],
    reach_value_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    iterations: int = 8,
    reach_threshold: float = 0.0,
    budget_index: int = -2,
) -> BudgetSearchResult:
    """Find the smallest feasible budget for each observation in a batch.

    The feasible set is assumed upper-closed in ``z``.  The returned budget is
    the final feasible upper bound, while masks expose invalid/no-root brackets.
    """

    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    if upper < lower:
        raise ValueError("upper must be greater than or equal to lower")
    observations = torch.as_tensor(critic_observations, dtype=torch.float32)
    if observations.ndim != 2:
        raise ValueError(f"critic_observations must be [N,D], got {tuple(observations.shape)}")
    n = observations.shape[0]
    lo = torch.full((n, 1), float(lower), device=observations.device, dtype=observations.dtype)
    hi = torch.full_like(lo, float(upper))

    with torch.inference_mode():
        lo_obs = _replace_budget(observations, lo, budget_index)
        hi_obs = _replace_budget(observations, hi, budget_index)
        f_lo = feasibility_score(cost_value_fn(lo_obs), reach_value_fn(lo_obs), lo, reach_threshold)
        f_hi = feasibility_score(cost_value_fn(hi_obs), reach_value_fn(hi_obs), hi, reach_threshold)
        finite = torch.isfinite(f_lo) & torch.isfinite(f_hi)
        lower_feasible = finite & (f_lo <= 0.0)
        upper_feasible = finite & (f_hi <= 0.0)
        feasible = lower_feasible | upper_feasible
        infeasible = ~upper_feasible

        # A lower-feasible endpoint is already the minimum.  Otherwise contract
        # a valid [infeasible, feasible] bracket toward its first feasible point.
        hi = torch.where(lower_feasible, lo, hi)
        active = upper_feasible & ~lower_feasible
        for _ in range(int(iterations)):
            mid = 0.5 * (lo + hi)
            mid_obs = _replace_budget(observations, mid, budget_index)
            f_mid = feasibility_score(cost_value_fn(mid_obs), reach_value_fn(mid_obs), mid, reach_threshold)
            mid_feasible = torch.isfinite(f_mid) & (f_mid <= 0.0)
            hi = torch.where(active & mid_feasible, mid, hi)
            lo = torch.where(active & ~mid_feasible, mid, lo)

        result_budget = torch.where(lower_feasible, torch.full_like(lo, float(lower)), hi)
        result_budget = torch.where(infeasible, torch.full_like(result_budget, float(upper)), result_budget)

    return BudgetSearchResult(
        budget=result_budget,
        feasible=feasible,
        infeasible=infeasible,
        iterations=int(iterations),
        lower_score=f_lo,
        upper_score=f_hi,
    )


def inject_budget(observations: torch.Tensor, budget: torch.Tensor, budget_index: int = -2) -> torch.Tensor:
    """Return observations with the MCRA budget coordinate replaced."""

    return _replace_budget(observations, budget, budget_index)
