"""Check the candidate verdicts against known map geometry."""

from dataclasses import replace
import math

import pytest

from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps.geometry import footprint_at
from nav067_sources import E

from NaVILA_CaMRA.integration.actions import LocalGoal, PoseSample
from NaVILA_CaMRA.integration.candidate_safety import check_candidate


@pytest.fixture(scope="module")
def world():
    spec = MapSpec("test", "L1_empty", 0, (-12, 12, -8, 8), (-5, 0),
                   0.0, (5, 0), (), "test")
    ctx = E.build_rollout_ctx("full")
    return spec, ctx["geom"], ctx["cm"]


@pytest.mark.parametrize(("islands", "target", "reason"), [
    ((), (-4.25, 0), None),
    (((0, 0, 0.2, 1, 0),), (5, 0), None),
    (((0, 0, 0.2, 1, 0),), (0, 0), "inside_obstacle"),
    (((0, 0, 0.2, 1, 0),), (0.11, 0), "inside_safety_buffer"),
    ((), (12.1, 0), "out_of_bounds"),
    (((0, 0, 0.2, 16, 0),), (5, 0), "no_connected_path"),
])
def test_position_admission(world, islands, target, reason):
    spec, geometry, cost = world
    pose = PoseSample(20, 1, -5, 0, 0)
    goal = LocalGoal("goal", "request", 20, "position", *target)
    decision = check_candidate(goal, pose, replace(spec, islands=islands), geometry, cost,
                               geometry_tick=20, remaining_s=40, remaining_budget_J=1000)
    assert (decision.accepted, decision.reason) == (reason is None, reason)
    if decision.accepted:
        assert decision.reference_time_s > 0 and decision.reference_energy_J > 0


def test_heading_uses_physical_sweep(world):
    spec, geometry, cost = world
    yaw = math.pi / 4
    clearance = (footprint_at(geometry, (0, 0), 0).vertices[:, 1].max()
                 + footprint_at(geometry, (0, 0), yaw).vertices[:, 1].max()) / 2
    pose = PoseSample(0, 1, 0, 0, 0)
    goal = LocalGoal("goal", "request", 0, "heading", yaw_rad=yaw, start_xy_m=(0, 0))
    time_and_budget = dict(geometry_tick=0, remaining_s=10, remaining_budget_J=100)
    assert check_candidate(goal, pose, spec, geometry, cost, **time_and_budget).accepted
    wall_map = replace(spec, extent=(-5, 5, -3, clearance))
    assert check_candidate(goal, pose, wall_map, geometry, cost,
                           **time_and_budget).reason == "heading_sweep_blocked"


@pytest.mark.parametrize(("tick", "remaining_s", "balance", "reason", "budget_status"), [
    (19, 5, 100, "stale_geometry_or_pose", "not_estimated"),
    (20, 0.1, 100, "timeout", "within_reference"),
    (20, 5, 0, None, "exhausted"),
    (20, 5, -1, None, "exhausted"),
    (20, 5, 0.001, None, "over_reference"),
])
def test_task_time_and_signed_balance(world, tick, remaining_s, balance, reason, budget_status):
    pose = PoseSample(20, 1, -5, 0, 0)
    goal = LocalGoal("goal", "request", 20, "position", -4.25, 0)
    result = check_candidate(goal, pose, *world, geometry_tick=tick,
                             remaining_s=remaining_s, remaining_budget_J=balance)
    assert (result.reason, result.budget_status, result.remaining_budget_J) == (reason, budget_status, balance)
