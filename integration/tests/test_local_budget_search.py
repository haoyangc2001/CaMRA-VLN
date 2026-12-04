"""Check local search and fallback against independent predicates."""

import json
import math

import pytest

from NaVILA_CaMRA.integration.budget_search import choose_local_budget


def test_monotonic_boundary_returns_the_probed_feasible_endpoint():
    threshold = 92.3
    queried = []

    def query(budget):
        queried.append(budget)
        return -1, (threshold - budget) / 100

    result = choose_local_budget(query, 100)
    assert result["method"] == "bisection"
    assert result["reason"] == "feasible_upper_endpoint"
    low, high = result["search"]["interval_J"]
    assert low < threshold <= high
    assert high - low <= 0.5
    assert high == result["budget_J"] and high in queried
    assert all(70 <= budget <= 130 for budget in queried)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("score", "reason"), [
    (lambda z: -1 if 80 < z < 95 or z > 120 else 1, "non_monotonic"),
    (lambda z: 1, "no_feasible_grid_budget"),
    (lambda z: math.nan, "nonfinite"),
    (lambda z: math.inf, "nonfinite"),
    (lambda z: 0 if z == 100 else 1, "uncertain_zero"),
    (lambda z: -1 if z > 125 else 1, "no_reserve_within_grid"),
])
@pytest.mark.parametrize(("fixed", "method"), [(None, "reject"), (341.7, "fixed")])
def test_unsuitable_grid_uses_only_registered_fallback(score, reason, fixed, method):
    queried = []

    def query(budget):
        queried.append(budget)
        return -1, score(budget)

    result = choose_local_budget(query, 100, fixed_budget_J=fixed)
    assert (result["method"], result["budget_J"], result["reason"]) == (method, fixed, reason)
    assert queried == pytest.approx([70, 85, 100, 115, 130])
    assert result["search"] is None
    json.dumps(result, allow_nan=False)


def test_lowest_grid_budget_feasible_uses_the_existing_reserve():
    result = choose_local_budget(lambda z: (-1, -1), 100)
    assert (result["method"], result["budget_J"]) == ("guarded_grid", 85)
    assert result["reason"] == "lowest_grid_budget_already_feasible"
    assert result["search"] is None


@pytest.mark.parametrize(("score", "reason"), [
    (lambda z: -1 if 86 < z < 89 or z >= 98 else 1, "search_non_monotonic"),
    (lambda z: math.nan if 86 < z < 89 else (95 - z) / 100, "search_invalid"),
    (lambda z: 0 if 86 < z < 89 else (95 - z) / 100, "search_invalid"),
])
def test_interior_probe_disagreement_prevents_bisection(score, reason):
    result = choose_local_budget(lambda z: (-1, score(z)), 100, fixed_budget_J=341.7)
    assert (result["method"], result["budget_J"], result["reason"]) == ("fixed", 341.7, reason)
    assert result["grid"]["reason"] == "selected"
    assert result["search"]["trace"]
    json.dumps(result, allow_nan=False)
