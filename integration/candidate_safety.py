"""Candidate admission using the geometry and task account at a physics tick."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from camra_navigation.costs import JCostModel
from camra_navigation.envs.nominal import wall_polygons
from camra_navigation.frames import wrap_angle
from camra_navigation.maps.feasibility import build_free_space, evaluate_path, grid_path, shortcut
from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps.geometry import (
    SafetyGeometry, boundary_margin, nominal_margin, physical_collision_during_step,
    segment_intersects_polygon,
)

from .actions import LocalGoal, PoseSample


HEADING_TOLERANCE_RAD = math.pi / 36
TURN_RATE_RAD_S = 0.50  # Measured usable command in both directions in NAV-060.


def point_rejection(point, spec, geometry):
    """Classify an exact map point before starting a route search."""
    xmin, xmax, ymin, ymax = spec.extent
    x, y = point
    if not (xmin < x < xmax and ymin < y < ymax):
        return "out_of_bounds"
    obstacles = tuple(ob.polygon() for ob in spec.obstacles())
    if any(poly.contains([point])[0] for poly in obstacles):
        return "inside_obstacle"
    if boundary_margin(point, spec.extent, geometry) <= 0 or any(
        nominal_margin(point, poly, geometry) <= 0 for poly in obstacles
    ):
        return "inside_safety_buffer"
    return None


def heading_sweep_blocked(origin, yaw, delta, obstacles, geometry):
    parts = max(1, math.ceil(abs(delta) / HEADING_TOLERANCE_RAD))
    for i in range(parts):
        yaw0 = yaw + delta * i / parts
        yaw1 = yaw + delta * (i + 1) / parts
        if any(physical_collision_during_step(origin, yaw0, origin, yaw1, poly, geometry)
               for poly in obstacles):
            return True
    return False


@dataclass(frozen=True)
class CandidateCheck:
    geometry_tick: int
    geometry_sha256: str
    remaining_s: float
    remaining_budget_J: float
    reason: str | None = None
    reference_time_s: float | None = None
    reference_energy_J: float | None = None

    @property
    def accepted(self) -> bool:
        return self.reason is None

    @property
    def budget_status(self) -> str:
        if self.remaining_budget_J <= 0:
            return "exhausted"
        if self.reference_energy_J is None:
            return "not_estimated"
        return "over_reference" if self.reference_energy_J > self.remaining_budget_J else "within_reference"


def _position_path(spec, geometry, origin, target):
    inflated = tuple(ob.polygon().inflate(geometry.inflation_radius_m) for ob in spec.obstacles())

    def clear(a, b):
        return not any(segment_intersects_polygon(a, b, poly) for poly in inflated)

    if clear(origin, target):
        return [origin, target]
    # The sampled grid can clip a corner of the conservative polygons.
    # Retry with more search clearance and validate against the same polygons.
    for search_geometry in (geometry, replace(geometry, delta_m=geometry.delta_m + 0.025)):
        grid = grid_path(build_free_space(spec, search_geometry), origin, target)
        if grid is None:
            continue
        path = [origin]
        for point in [*grid, target]:
            if math.dist(point, path[-1]) > 1e-9:
                path.append(point)
        route = shortcut(path, spec, search_geometry)
        if all(clear(a, b) for a, b in zip(route, route[1:])):
            return route
    return None


def check_candidate(
    goal: LocalGoal, pose: PoseSample, spec: MapSpec, geometry: SafetyGeometry, cost: JCostModel,
    *, geometry_tick: int, remaining_s: float, remaining_budget_J: float,
) -> CandidateCheck:
    """Assess an instantaneous snapshot. Estimates do not debit the signed budget."""
    if not math.isfinite(remaining_s) or not math.isfinite(remaining_budget_J):
        raise ValueError("candidate requires a finite task account")
    verdict = CandidateCheck(geometry_tick, spec.geometry_hash(), remaining_s, remaining_budget_J)
    if pose.pose_tick != geometry_tick or goal.pose_tick != pose.pose_tick:
        return replace(verdict, reason="stale_geometry_or_pose")
    if goal.kind == "stop":
        return verdict
    if remaining_s <= 0:
        return replace(verdict, reason="task_deadline")

    origin = (pose.x_m, pose.y_m)
    if goal.kind == "heading":
        if goal.start_xy_m != origin or goal.yaw_rad is None or not math.isfinite(goal.yaw_rad):
            return replace(verdict, reason="invalid_heading")
        delta = wrap_angle(goal.yaw_rad - pose.yaw_rad)
        raw = tuple(ob.polygon() for ob in spec.obstacles()) + wall_polygons(spec.extent)
        if heading_sweep_blocked(origin, pose.yaw_rad, delta, raw, geometry):
            return replace(verdict, reason="heading_sweep_blocked")
        if point_rejection(origin, spec, geometry) is not None:
            return replace(verdict, reason="unsafe_start")
        duration = abs(delta) / TURN_RATE_RAD_S
        command = (0.0, 0.0, math.copysign(TURN_RATE_RAD_S, delta))
        power = float(cost.model.step_power([command, command])[0])
        return replace(verdict, reference_time_s=duration,
                       reference_energy_J=duration * power * (1 + cost.alpha),
                       reason="task_deadline" if duration > remaining_s else None)

    if goal.kind != "position" or not all(
        value is not None and math.isfinite(value) for value in (goal.x_m, goal.y_m)
    ):
        return replace(verdict, reason="invalid_goal")
    target = (goal.x_m, goal.y_m)
    reason = point_rejection(target, spec, geometry)
    if reason is not None:
        return replace(verdict, reason=reason)
    if point_rejection(origin, spec, geometry) is not None:
        return replace(verdict, reason="unsafe_start")
    if math.dist(origin, target) <= 1e-9:
        return replace(verdict, reference_time_s=0.0, reference_energy_J=0.0)
    route = _position_path(spec, geometry, origin, target)
    if route is None:
        return replace(verdict, reason="no_connected_path")

    assessment = evaluate_path(
        spec, geometry, route, cost.model, t_deadline_s=remaining_s,
    )
    estimate = assessment["predicted_energy_fast_J"]
    duration = assessment["t_min_s"]
    return replace(
        verdict, reason=next(iter(assessment["reasons"]), None),
        reference_time_s=duration if math.isfinite(duration) else None,
        reference_energy_J=None if estimate is None else estimate * (1 + cost.alpha),
    )
