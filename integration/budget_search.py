"""Experimental local budget search and registered fallback."""

import math

from camra_navigation.budget.guarded import select_guarded_budget
from camra_navigation.budget.search import search_min_budget


Z_REF_J = 550.0


def choose_local_budget(query, e_ref_J, *, fixed_budget_J=None):
    """Return the proposed budget and prediction evidence for one local goal.

    An optional fixed allowance must have been registered independently of
    the local query. The returned bisection endpoint is a critic prediction.
    """
    if fixed_budget_J is not None and (not math.isfinite(fixed_budget_J) or fixed_budget_J <= 0):
        raise ValueError("registered fixed budget must be positive and finite")
    grid = select_guarded_budget(query, e_ref_J, z_ref_J=Z_REF_J)
    trace = grid["trace"]
    decision = {
        "method": None, "budget_J": None, "reason": None,
        "registered_interval_J": [trace[0]["budget_J"], trace[-1]["budget_J"]],
        "grid": grid, "search": None,
    }

    def fallback(reason):
        method = "reject" if fixed_budget_J is None else "fixed"
        return dict(decision, method=method, budget_J=fixed_budget_J, reason=reason)

    if grid["reason"] != "selected":
        return fallback(grid["reason"])
    first = grid["first_predicted_index"]
    if first == 0:
        return dict(decision, method="guarded_grid", budget_J=grid["selected_budget_J"],
                    reason="lowest_grid_budget_already_feasible")

    bracket = trace[first - 1:first + 1]
    scores = {entry["budget_J"]: -entry["W"] for entry in bracket}

    def score(budget):
        if budget not in scores:
            vc, vh = query(budget)
            if not (math.isfinite(vc) and math.isfinite(vh)):
                return math.nan
            value = -max(vh, vc - budget / Z_REF_J)
            # Treat exact zeros as uncertain, as in the guarded grid.
            if value == 0:
                return math.nan
            scores[budget] = value
        return scores[budget]

    result = search_min_budget(score, lo_J=bracket[0]["budget_J"], hi_J=bracket[1]["budget_J"],
                               z_ref_J=Z_REF_J)
    decision["search"] = result.as_dict()
    for entry in decision["search"]["trace"]:
        if not math.isfinite(entry["score"]):
            entry["score"] = None
    if result.status != "found":
        return fallback(f"search_{result.status}")
    if result.interval_J[1] - result.interval_J[0] > result.tol_J:
        return dict(decision, method="guarded_grid", budget_J=grid["selected_budget_J"],
                    reason="search_tolerance_not_met")
    return dict(decision, method="bisection", budget_J=result.z_J, reason="feasible_upper_endpoint")
