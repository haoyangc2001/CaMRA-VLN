"""Run sequential map position goals with the frozen CaMRA execution loop."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Literal

from camra_navigation import observation as observations
from camra_navigation.envs.nominal import wall_polygons
from camra_navigation.envs.physical_v2 import DT
from camra_navigation.frames import body_to_world_point, world_to_body_point, wrap_angle
from camra_navigation.observation import TIME_REF_S_BY_VERSION
from camra_navigation.maps.geometry import boundary_margin, segment_intersects_polygon
from evaluate_navigation_v2 import next_command
from nav043_measured_budget import MeasuredNavigation, recorder_work

from .actions import ActionRejection, LocalGoal, PoseSample, parse_action, target_from_action
from .candidate_safety import HEADING_TOLERANCE_RAD, TURN_RATE_RAD_S, check_candidate, heading_sweep_blocked


POSITION_RADIUS_M = 0.05
NAVIGATION_TICKS = 20
POLICY_STEPS_PER_CYCLE = 5
SAFETY_FAILURES = ("fall", "collision", "out_of_bounds")
HEADING_RATE_TOLERANCE_RAD_S = 0.10
HEADING_DRIFT_LIMIT_M = 0.10
STOP_SPEED_M_S = 0.05
STOP_RATE_RAD_S = 0.10
STOP_TICKS = 100
ZERO_COMMAND = ((0.0, 0.0, 0.0),)
# Allow a navigation cycle and braking travel before reaching the buffer.
STOP_LOOKAHEAD_S = 0.50


class PositionFinish:
    """Approach a nearby target in short bursts with measured stops between bursts."""

    HANDOFF_M = 0.50
    CLEARANCE_M = 0.20
    APPROACH_M_S = 0.40
    PARKING_AIM_M = 0.035
    POSE_PARKING_AIM_M = 0.045
    APPROACH_ANGLE_RAD = math.radians(12)
    MAX_ADVANCE_ANGLE_RAD = math.radians(20)
    SHORT_BURST_DISTANCE_M = 0.15
    MAX_BURST_TICKS = 3 * NAVIGATION_TICKS
    MAX_FINISH_TICKS = 25 * 200

    def __init__(self, monitor, yaw_rad=None):
        self.monitor = monitor
        self.yaw_rad = yaw_rad
        self.started_tick = None
        self.phase = None
        self.settled_ticks = 0
        self.failure = None
        self.burst_until = 0
        self.turn_until = 0
        self.turn_rate = 0.0
        self.best_distance = math.inf
        self.last_progress_tick = 0
        self.refresh_clearance()

    def refresh_clearance(self):
        m = self.monitor
        self.obstacles = tuple(poly.inflate(m.geom.inflation_radius_m + self.CLEARANCE_M)
                               for poly in m._obstacles)

    def command(self):
        m = self.monitor
        state = m.states[0]
        origin = (state.x, state.y)
        target = m.spec.goal
        distance = math.dist(origin, target)
        if self.started_tick is None and distance > m.finish_handoff_m:
            return None
        clear = (
            min(boundary_margin(p, m.map_spec.extent, m.geom) for p in (origin, target))
            > self.CLEARANCE_M
            and not any(segment_intersects_polygon(origin, target, poly) for poly in self.obstacles)
        )
        if self.started_tick is None:
            if not clear:
                return None
            self.started_tick = self.last_progress_tick = m.tick
            self.phase = "brake"
        if not clear:
            self.failure = "finish_clearance"
        if distance < self.best_distance - 0.01:
            self.best_distance, self.last_progress_tick = distance, m.tick
        if m.tick - self.last_progress_tick >= self.MAX_FINISH_TICKS:
            self.failure = self.failure or "finish_stagnation"
        if self.failure:
            self.phase = "brake"
            return ZERO_COMMAND
        if self.yaw_rad is not None:
            return self.pose_command(state, target, distance)
        if distance <= self.PARKING_AIM_M:
            self.phase = "brake"
            return ZERO_COMMAND

        heading_error = wrap_angle(math.atan2(target[1] - state.y, target[0] - state.x) - state.yaw)
        if self.phase == "advance":
            if (m.tick < self.burst_until and abs(heading_error) <= self.MAX_ADVANCE_ANGLE_RAD
                    and distance > max(0.025, math.hypot(state.vx, state.vy) * 0.22)):
                return ((self.APPROACH_M_S, 0.0, 0.0),)
            self.phase = "brake"
        if self.phase == "brake" and self.settled_ticks < STOP_TICKS:
            return ZERO_COMMAND
        # A wider approach angle avoids oscillating the fixed-speed turn near
        # alignment. Position is still measured again after every burst.
        if self.phase == "turn_brake" and abs(state.wz) > HEADING_RATE_TOLERANCE_RAD_S:
            return ZERO_COMMAND
        if self.phase == "turn" and abs(heading_error) <= self.APPROACH_ANGLE_RAD:
            self.phase = "turn_brake"
            return ZERO_COMMAND
        angle_limit = (self.MAX_ADVANCE_ANGLE_RAD if self.phase == "turn_brake"
                       else self.APPROACH_ANGLE_RAD)
        if abs(heading_error) > angle_limit:
            self.phase = "turn"
            return ((0.0, 0.0, math.copysign(TURN_RATE_RAD_S, heading_error)),)
        if abs(state.wz) > HEADING_RATE_TOLERANCE_RAD_S:
            return ZERO_COMMAND
        self.phase = "advance"
        duration = 2 * NAVIGATION_TICKS if distance < self.SHORT_BURST_DISTANCE_M else self.MAX_BURST_TICKS
        self.burst_until = m.tick + duration
        return ((self.APPROACH_M_S, 0.0, 0.0),)

    def pose_command(self, state, target, distance):
        """Use measured short body-plane moves while maintaining the terminal yaw."""
        tick = self.monitor.tick
        error = wrap_angle(self.yaw_rad - state.yaw)
        at_position = distance <= self.POSE_PARKING_AIM_M
        heading_limit = HEADING_TOLERANCE_RAD if at_position else self.APPROACH_ANGLE_RAD
        aligned = abs(error) <= heading_limit
        if self.phase == "turn":
            if tick < self.turn_until and error * self.turn_rate > 0:
                return ((0.0, 0.0, self.turn_rate),)
            self.phase = "brake"
        if aligned and at_position:
            self.phase = "brake"
            return ZERO_COMMAND
        if self.phase == "advance" and tick >= self.burst_until:
            self.phase = "brake"
        if not aligned:
            if self.phase == "advance":
                self.phase = "brake"
            if self.phase == "brake" and self.settled_ticks < STOP_TICKS:
                return ZERO_COMMAND
            self.phase = "turn"
            self.turn_rate = math.copysign(TURN_RATE_RAD_S, error)
            cycles = max(4, min(6, round(abs(error) / (TURN_RATE_RAD_S * NAVIGATION_TICKS * DT))))
            self.turn_until = tick + cycles * NAVIGATION_TICKS
            return ((0.0, 0.0, self.turn_rate),)
        if self.phase == "brake" and self.settled_ticks < STOP_TICKS:
            return ZERO_COMMAND
        if self.phase != "advance":
            duration = 2 if distance < self.SHORT_BURST_DISTANCE_M else 3
            self.burst_until = tick + duration * NAVIGATION_TICKS
            self.phase = "advance"
        dx, dy = world_to_body_point(state.yaw, state.x, state.y, *target)
        scale = self.APPROACH_M_S / distance
        return ((dx * scale, dy * scale, 0.0),)

    def advance(self, row):
        state = self.monitor.states[0]
        settled = (tuple(row["applied"]) == ZERO_COMMAND[0]
                   and math.hypot(state.vx, state.vy) <= STOP_SPEED_M_S
                   and abs(state.wz) <= STOP_RATE_RAD_S)
        self.settled_ticks = self.settled_ticks + 1 if settled else 0
        row.update(finish_phase=self.phase, finish_started_tick=self.started_tick,
                   finish_settled_ticks=self.settled_ticks, finish_failure=self.failure)


@dataclass(frozen=True)
class PositionFeedback:
    task_id: str
    request_id: str
    goal_id: str | None
    sim_tick: int
    status: Literal["accepted", "completed", "failed", "rejected", "superseded", "timed_out"]
    reason: str
    distance_m: float | None = None
    angle_error_rad: float | None = None
    yaw_rate_rad_s: float | None = None
    max_drift_m: float | None = None
    planar_speed_m_s: float | None = None
    settled_ticks: int | None = None
    execution_seq: int | None = None
    monotonic_s: float | None = None


@dataclass(frozen=True)
class TaskEndpoint:
    """Scenario endpoint in map coordinates, with the registered tolerances."""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x_m, self.y_m, self.yaw_rad)):
            raise ValueError("task endpoint must be finite")


class PositionNavigation(MeasuredNavigation):
    """One initialized monitor, with a position goal that can change at 10 Hz."""

    def __init__(self, spec, geometry, cost_model, initial, budget, prereg, *,
                 task_id, deadline_ticks, read_work, endpoint: TaskEndpoint | None = None,
                 finish_position: bool = False, finish_stop: bool = False, read_collision=None,
                 finish_handoff_m: float = PositionFinish.HANDOFF_M):
        super().__init__(spec, geometry, cost_model, initial, budget, prereg, read_work)
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        if type(deadline_ticks) is not int or deadline_ticks <= 0:
            raise ValueError("deadline_ticks must be a positive integer")
        self.map_spec = spec
        self.task_id = task_id
        self.deadline_ticks = deadline_ticks
        self.endpoint = endpoint
        self.horizon = deadline_ticks * DT
        self.goal_radius = POSITION_RADIUS_M
        self.goal: LocalGoal | None = None
        self.feedback: list[PositionFeedback] = []
        self._accepted_goal_ids: set[str] = set()
        self._accepted_request_ids: set[str] = set()
        self.budget_exhausted_tick: int | None = None
        self.first_buffer_tick: int | None = None
        self.execution_seq = 0
        self._turn_max_drift_m = 0.0
        self._turn_progress = (0, 0.0)
        self.stop_requested_tick: int | None = None
        self.stop_reason: str | None = None
        self.stop_zero_tick: int | None = None
        self.stop_confirmed_tick: int | None = None
        self._settled_ticks = 0
        self.finish_position = finish_position
        self.finish_stop = finish_stop
        self.position_finish = None
        self.read_collision = read_collision
        self.finish_handoff_m = finish_handoff_m

    def task_state(self) -> dict:
        """Snapshot the signed budget, time and outcome of the entire task."""
        budget = self.budgets[0]
        label = self.labels[0]
        status = {
            None: "running", "task_completed": "succeeded", "timeout": "timed_out", "stop_settled": "stopped",
        }.get(label, "failed")
        return {
            "task_id": self.task_id,
            "deadline_tick": self.deadline_ticks,
            "elapsed_s": self.tick * DT,
            "remaining_s": max(0, self.deadline_ticks - self.tick) * DT,
            "z0_J": budget.z0_J,
            "spent_J": budget.spent_J,
            "z_J": budget.z_J,
            "over_budget_J": budget.over_budget_J,
            "budget_exhausted_tick": self.budget_exhausted_tick,
            "first_buffer_tick": self.first_buffer_tick,
            "safety_y": self.y[0],
            "task_status": status,
            "task_reason": label,
            "safe_budgeted_success": (
                status == "succeeded" and self.first_buffer_tick is None and budget.affordable
            ),
        }

    def heading_error(self):
        return wrap_angle(self.goal.yaw_rad - self.states[0].yaw)

    def observation(self, i):
        # Keep the model's registered time encoding within its training domain.
        time_limit = TIME_REF_S_BY_VERSION[self.obs_version]
        if self.horizon - self.times[i] <= time_limit:
            return super().observation(i)
        if not self.active[i]:
            raise ValueError("cannot query a terminated episode")
        state = self.states[i]
        return observations.encode_observation(
            observations.EgoState(state.x, state.y, state.yaw, state.vx, state.vy, state.wz),
            self._obs_obstacles, self._extent,
            observations.TaskState(*self.spec.goal, self.y[i], self.budgets[i].z_J,
                                   time_limit),
            version=self.obs_version, inflation_radius_m=self.geom.inflation_radius_m,
        )

    def _record_feedback(self, status, reason, goal=None):
        goal = self.goal if goal is None else goal
        state = self.states[0]
        if goal.kind == "position":
            measurements = {"distance_m": math.hypot(state.x - goal.x_m, state.y - goal.y_m)}
        elif goal.kind == "heading":
            measurements = {
                "angle_error_rad": wrap_angle(goal.yaw_rad - state.yaw),
                "yaw_rate_rad_s": state.wz,
                "max_drift_m": self._turn_max_drift_m if self.goal is goal else 0.0,
            }
        else:
            measurements = {"planar_speed_m_s": math.hypot(state.vx, state.vy),
                            "yaw_rate_rad_s": state.wz, "settled_ticks": self._settled_ticks}
        self.feedback.append(PositionFeedback(
            self.task_id, goal.request_id, goal.goal_id, self.tick, status, reason, **measurements,
            execution_seq=self.execution_seq if self.goal is goal else None,
            monotonic_s=time.monotonic(),
        ))
        return self.feedback[-1]

    def accept_position(self, goal: LocalGoal) -> PositionFeedback:
        """Install a goal anchored to the current navigation boundary."""
        if goal.kind != "position" or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in (goal.x_m, goal.y_m)
        ):
            raise ActionRejection("invalid_goal", "a finite map position is required")
        self._validate_request(goal)
        self._activate(goal)
        # The frozen actor and monitor both read spec.goal; collider geometry is fixed.
        self.spec = replace(self.map_spec, goal=(goal.x_m, goal.y_m))
        self.position_finish = (PositionFinish(self, goal.yaw_rad)
                                if self.finish_position or goal.yaw_rad is not None else None)
        state = self.states[0]
        self.history[0] = [(self.times[0], state.x, state.y)]
        return self._record_feedback("accepted", "position_accepted")

    def _validate_request(self, goal):
        if not self.active[0]:
            raise ActionRejection("task_ended", "the navigation session has terminated")
        if self.stop_requested_tick is not None:
            raise ActionRejection("stop_latched", "the session is committed to stopping")
        if self.tick % NAVIGATION_TICKS or goal.pose_tick != self.tick:
            raise ActionRejection("invalid_pose", "the goal must use the current navigation boundary")
        if not all(isinstance(value, str) and value.strip() for value in (goal.goal_id, goal.request_id)):
            raise ActionRejection("invalid_context", "goal and request IDs are required")
        if goal.goal_id in self._accepted_goal_ids or goal.request_id in self._accepted_request_ids:
            raise ActionRejection("duplicate_goal", "this goal or request has already been accepted")

    def _activate(self, goal):
        if self.goal is not None:
            self._record_feedback("superseded", f"{self.goal.kind}_replaced")
        self.goal = goal
        self.execution_seq += 1
        self._accepted_goal_ids.add(goal.goal_id)
        self._accepted_request_ids.add(goal.request_id)

    def pause_goal(self, reason):
        if self.goal is not None:
            self._record_feedback("superseded", reason)
            self.goal = None
            self.position_finish = None

    def accept_stop(self, goal: LocalGoal, *, reason: str = "stop_requested") -> PositionFeedback:
        if goal.kind != "stop":
            raise ActionRejection("invalid_goal", "a stop goal is required")
        self._validate_request(goal)
        return self._start_stop(goal, reason)

    def submit_action(self, text, *, request_id: str, goal_id: str,
                      sampled_monotonic_s: float, stale: bool = False) -> PositionFeedback:
        """Submit one reply; the caller determines freshness against its request context."""
        if not self.active[0] or self.tick % NAVIGATION_TICKS:
            raise ActionRejection("invalid_context", "an active navigation boundary is required")
        if not all(isinstance(value, str) and value.strip() for value in (request_id, goal_id)):
            raise ActionRejection("invalid_context", "goal and request IDs are required")
        rejection = "stale_input" if stale else None
        if rejection is None:
            try:
                intent = parse_action(text, task_id=self.task_id, request_id=request_id)
            except ActionRejection as exc:
                rejection = exc.reason
        if rejection is not None:
            event = PositionFeedback(self.task_id, request_id, None, self.tick, "rejected", rejection,
                                     monotonic_s=time.monotonic())
            self.feedback.append(event)
            if self.stop_requested_tick is None:
                reason = "stale_input" if stale else "invalid_model_output"
                self._start_stop(LocalGoal(goal_id, request_id, self.tick, "stop"), reason)
            return event
        state = self.states[0]
        pose = PoseSample(self.tick, sampled_monotonic_s, state.x, state.y, state.yaw)
        goal = target_from_action(intent, pose, goal_id=goal_id)
        if goal.kind == "stop":
            return self.accept_stop(goal)
        if goal.kind == "heading":
            return self.accept_heading(goal)
        return self.accept_position(goal)

    def _start_stop(self, goal, reason):
        self._activate(goal)
        self.stop_requested_tick = self.tick
        self.stop_reason = reason
        return self._record_feedback("accepted", reason)

    def _update_stop_state(self, row):
        state = self.states[0]
        planar_speed = math.hypot(state.vx, state.vy)
        zero_applied = tuple(row["applied"]) == ZERO_COMMAND[0]
        if zero_applied and self.stop_zero_tick is None:
            self.stop_zero_tick = self.tick
        qualifies = zero_applied and planar_speed <= STOP_SPEED_M_S and abs(state.wz) <= STOP_RATE_RAD_S
        self._settled_ticks = self._settled_ticks + 1 if qualifies else 0
        row.update(stop_reason=self.stop_reason, stop_planar_speed_m_s=planar_speed,
                   stop_yaw_rate_rad_s=state.wz, stop_settled_ticks=self._settled_ticks)

    def _stop_feedback(self, row, failure):
        if failure:
            return self._record_feedback("failed", failure)
        if self._settled_ticks == STOP_TICKS:
            self.stop_confirmed_tick = self.tick
            return self._record_feedback("completed", "stop_settled")
        if row["events"]["timeout"]:
            return self._record_feedback("timed_out", "task_deadline")
        return None

    def _at_task_endpoint(self, state):
        target = self.endpoint
        return (
            target is not None
            and self.stop_reason in {"stop_requested", "visual_parking_complete"}
            and self.stop_confirmed_tick is not None
            and self._settled_ticks >= STOP_TICKS
            and math.hypot(state.x - target.x_m, state.y - target.y_m) <= POSITION_RADIUS_M
            and abs(wrap_angle(target.yaw_rad - state.yaw)) <= HEADING_TOLERANCE_RAD
        )

    def accept_heading(self, goal: LocalGoal) -> PositionFeedback:
        """Check the proposed in-place sweep against the frozen footprint."""
        self._validate_request(goal)
        state = self.states[0]
        origin = (state.x, state.y)
        if (goal.kind != "heading" or not isinstance(goal.yaw_rad, (int, float))
                or isinstance(goal.yaw_rad, bool) or not math.isfinite(goal.yaw_rad)):
            raise ActionRejection("invalid_goal", "a finite map heading is required")
        if goal.start_xy_m != origin:
            raise ActionRejection("invalid_pose", "heading origin must match the acceptance pose")
        delta = wrap_angle(goal.yaw_rad - state.yaw)
        if heading_sweep_blocked(origin, state.yaw, delta, self._raw, self.geom):
            return self._record_feedback("rejected", "heading_sweep_blocked", goal)
        self._activate(goal)
        self._turn_max_drift_m = 0.0
        self._turn_progress = (self.tick, abs(delta))
        return self._record_feedback("accepted", "heading_accepted")

    def heading_command(self):
        error = self.heading_error()
        if abs(error) <= HEADING_TOLERANCE_RAD:
            return [[0.0, 0.0, 0.0]]
        rate = self.states[0].wz
        # Allow momentum to carry the robot through the last part of the turn.
        if error * rate > 0 and abs(error) - abs(rate) * 0.1 <= HEADING_TOLERANCE_RAD:
            return [[0.0, 0.0, 0.0]]
        return [[0.0, 0.0, math.copysign(TURN_RATE_RAD_S, error)]]

    def _heading_feedback(self, events, failure):
        state = self.states[0]
        self._turn_max_drift_m = max(self._turn_max_drift_m,
                                     math.dist((state.x, state.y), self.goal.start_xy_m))
        error = abs(self.heading_error())
        progress_tick, progress_error = self._turn_progress
        if progress_error - error >= HEADING_TOLERANCE_RAD:
            self._turn_progress = (self.tick, error)
        events["heading_stagnation"] = (
            (self.tick - self._turn_progress[0]) * DT >= self.prereg["stagnation"]["window_s"]
        )
        if failure:
            return self._record_feedback("failed", failure)
        if self._turn_max_drift_m > HEADING_DRIFT_LIMIT_M:
            return self._record_feedback("failed", "heading_drift_exceeded")
        if error <= HEADING_TOLERANCE_RAD and abs(state.wz) <= HEADING_RATE_TOLERANCE_RAD_S:
            return self._record_feedback("completed", "heading_reached")
        if events["timeout"]:
            return self._record_feedback("timed_out", "task_deadline")
        if events["heading_stagnation"]:
            return self._record_feedback("failed", "heading_stagnation")
        return None

    def advance(self, states, *, physics_tick):
        goal = self.goal
        super().advance(states, physics_tick=physics_tick)
        row = self.rows[-1]
        events = row["events"]
        position_active = goal is not None and goal.kind == "position"
        heading_active = goal is not None and goal.kind == "heading"
        events["timeout"] = self.tick >= self.deadline_ticks
        events["goal_reached"] = position_active and events["goal_reached"]
        # A new segment needs its own full stagnation window.
        events["stagnation"] = (
            position_active and events["stagnation"]
            and (self.tick - goal.pose_tick) * DT >= self.prereg["stagnation"]["window_s"]
        )
        if self.read_collision is not None and self.read_collision():
            events["collision"] = True
        failure = next((name for name in SAFETY_FAILURES if events[name]), None)
        local_status = None
        if self.budget_exhausted_tick is None and self.budgets[0].exhausted:
            self.budget_exhausted_tick = self.tick
        if self.first_buffer_tick is None and row["danger"]:
            self.first_buffer_tick = self.tick
        if self.stop_requested_tick is not None:
            self._update_stop_state(row)
        finish = self.position_finish if position_active else None
        if finish is not None:
            if finish.started_tick is not None:
                finish.advance(row)
            aim = finish.PARKING_AIM_M if finish.yaw_rad is None else finish.POSE_PARKING_AIM_M
            events["goal_reached"] = (
                events["goal_reached"] and row["goal_distance_m"] <= aim
                and finish.settled_ticks >= STOP_TICKS
                and (finish.yaw_rad is None
                     or abs(wrap_angle(finish.yaw_rad - self.states[0].yaw)) <= HEADING_TOLERANCE_RAD)
            )

        if goal is not None and goal.kind == "stop":
            local_status = self._stop_feedback(row, failure)
            row["stop_status"] = local_status.status if local_status else None
        elif heading_active:
            local_status = self._heading_feedback(events, failure)
            row.update(heading_error_rad=self.heading_error(),
                       heading_rate_rad_s=self.states[0].wz,
                       heading_max_drift_m=self._turn_max_drift_m,
                       heading_status=local_status.status if local_status else None)
        elif position_active:
            if failure:
                local_status = self._record_feedback("failed", failure)
            elif finish and finish.failure and finish.settled_ticks >= STOP_TICKS:
                local_status = self._record_feedback("failed", finish.failure)
            elif events["goal_reached"]:
                local_status = self._record_feedback("completed", "position_reached")
            elif events["timeout"]:
                local_status = self._record_feedback("timed_out", "task_deadline")
            elif events["stagnation"] and (finish is None or finish.started_tick is None):
                local_status = self._record_feedback("failed", "stagnation")
        if local_status is not None:
            self.goal = None

        row.update(
            goal_id=goal.goal_id if goal else None,
            request_id=goal.request_id if goal else None,
            goal_kind=goal.kind if goal else None,
            execution_seq=self.execution_seq if goal else None,
            goal_status=(local_status.status if local_status else "active") if goal else None,
            goal_reason=local_status.reason if local_status else None,
            goal_distance_m=row["goal_distance_m"] if position_active else None,
            position_status=local_status.status if position_active and local_status else None,
        )
        events["task_completed"] = not failure and self._at_task_endpoint(self.states[0])
        settled = self.finish_stop and self.stop_confirmed_tick is not None
        label = failure or ("task_completed" if events["task_completed"] else "stop_settled" if settled
                            else "timeout" if events["timeout"] else None)
        self.active[0] = label is None
        self.labels[0] = label
        row.update(self.task_state(), label=label)
        self.terminal[0] = row if label else None
        return {"active_before": [True], "ended": [0] if label else [],
                "active_after": list(self.active)}


class PositionSession:
    """Connect the position monitor, actor, and 50/200 Hz velocity bridge."""

    def __init__(self, low, net, recorder, spec, geometry, cost_model, budget, prereg, *,
                 task_id, deadline_ticks, endpoint: TaskEndpoint | None = None, finish_position: bool = False,
                 read_scene_map=None, finish_stop: bool = False, before_motion=None, read_collision=None,
                 finish_handoff_m: float = PositionFinish.HANDOFF_M):
        self.low = low
        self.net = net
        self.recorder = recorder
        self.monitor = PositionNavigation(
            spec, geometry, cost_model, low.states()[0], budget, prereg,
            task_id=task_id, deadline_ticks=deadline_ticks,
            read_work=lambda tick: recorder_work(recorder, tick),
            endpoint=endpoint, finish_position=finish_position, finish_stop=finish_stop, read_collision=read_collision,
            finish_handoff_m=finish_handoff_m,
        )
        self.navigation_rows = []
        self.terminal_zero_tick: int | None = None
        self.read_scene_map = read_scene_map
        self.before_motion = before_motion
        self.adapter_tick_at_start = low.tick if read_scene_map is not None else None
        recorder.begin_window()

    def sync_scene_geometry(self):
        """Refresh the obstacle representations together before consuming a physics boundary."""
        if self.read_scene_map is None:
            return
        monitor = self.monitor
        if self.low.tick - self.adapter_tick_at_start != monitor.tick:
            raise ValueError("Isaac and navigation geometry clocks differ")
        spec = self.read_scene_map()
        if replace(spec, islands=monitor.map_spec.islands) != monitor.map_spec:
            raise ValueError("dynamic scene changed the registered map beyond its obstacles")
        if spec.islands == monitor.map_spec.islands:
            return
        polygons = tuple(ob.polygon() for ob in spec.obstacles())
        raw = polygons + wall_polygons(spec.extent)
        inflated = tuple(poly.inflate(monitor.geom.inflation_radius_m) for poly in polygons)
        observed = tuple(observations.obstacle_from_polygon(poly.vertices, label=f"island-{i}")
                         for i, poly in enumerate(polygons))
        monitor.map_spec = spec
        monitor.spec = replace(monitor.spec, islands=spec.islands)
        monitor._obstacles, monitor._raw, monitor._inflated, monitor._obs_obstacles = (
            polygons, raw, inflated, observed,
        )
        if monitor.position_finish is not None:
            monitor.position_finish.refresh_clearance()

    def check_candidate(self, goal: LocalGoal, pose: PoseSample):
        self.sync_scene_geometry()
        monitor = self.monitor
        state = monitor.states[0]
        if (pose.pose_tick, pose.x_m, pose.y_m, pose.yaw_rad) != (monitor.tick, state.x, state.y, state.yaw):
            raise ActionRejection("invalid_pose", "candidate must use the current measured pose")
        account = monitor.task_state()
        return check_candidate(
            goal, pose, monitor.map_spec, monitor.geom, monitor.cm, geometry_tick=monitor.tick,
            remaining_s=account["remaining_s"], remaining_budget_J=account["z_J"],
        )

    def accept_candidate(self, goal: LocalGoal, pose: PoseSample):
        """Check and install a target without advancing the simulation clock."""
        verdict = self.check_candidate(goal, pose)
        if not verdict.accepted:
            return verdict, None
        accept = {"position": self.monitor.accept_position, "heading": self.monitor.accept_heading,
                  "stop": self.monitor.accept_stop}
        return verdict, accept[goal.kind](goal)

    def step(self, *, stop_unsafe=None):
        monitor = self.monitor
        if not monitor.active[0]:
            raise ValueError("cannot step a terminated session")
        self.sync_scene_geometry()
        if monitor.goal is None or monitor.goal.kind == "stop":
            obs, action, command = None, None, ZERO_COMMAND
            monitor.set_commands(command)
        elif monitor.goal.kind == "heading":
            obs, action, command = None, None, monitor.heading_command()
            monitor.set_commands(command)
        else:
            finish = monitor.position_finish
            command = finish.command() if finish is not None else None
            if command is None:
                obs, action, command = next_command(self.net, monitor)
            else:
                obs, action = None, None
                monitor.set_commands(command)
        if stop_unsafe is not None and monitor.goal is not None and monitor.goal.kind != "stop":
            state = monitor.states[0]
            origin = (state.x, state.y)
            projections = [
                body_to_world_point(state.yaw, *origin, vx * STOP_LOOKAHEAD_S, vy * STOP_LOOKAHEAD_S)
                for vx, vy in ((state.vx, state.vy), command[0][:2])
            ]
            if (min(boundary_margin(p, monitor.map_spec.extent, monitor.geom)
                    for p in (origin, *projections)) <= 0
                    or any(segment_intersects_polygon(origin, end, poly)
                           for end in projections for poly in monitor._inflated)):
                stop_unsafe({
                    "geometry_sha256": monitor.map_spec.geometry_hash(),
                    "origin_xy_m": origin, "projected_xy_m": projections,
                    "lookahead_s": STOP_LOOKAHEAD_S,
                    "measured_vxy_m_s": [state.vx, state.vy],
                    "proposed_command": [float(v) for v in command[0]],
                })
                obs, action, command = None, None, ZERO_COMMAND
                monitor.set_commands(command)
        self.navigation_rows.append({
            **monitor.task_state(),
            "navigation_step": len(self.navigation_rows),
            "physics_tick": monitor.tick,
            **({"geometry_sha256": monitor.map_spec.geometry_hash()} if self.read_scene_map else {}),
            "goal_id": monitor.goal.goal_id if monitor.goal else None,
            "execution_seq": monitor.execution_seq if monitor.goal else None,
            "observation": obs.tolist() if obs is not None else None,
            "normalized_action": action.tolist() if action is not None else None,
            "command": command.tolist() if action is not None else command,
            **({"finish_phase": monitor.position_finish.phase}
               if monitor.position_finish is not None else {}),
        })
        if self.before_motion is not None:
            self.before_motion(self.navigation_rows[-1])
        for _ in range(POLICY_STEPS_PER_CYCLE):
            if monitor.goal is None:
                command = ZERO_COMMAND
                monitor.set_commands(command)
            self.low.policy_step(command, monitor=monitor, recorder=self.recorder)
            if not monitor.active[0]:
                # Keep the applied command in the last measured row. Zero the
                # bridge after that row without advancing the closed window.
                self.low.env.bridge.zero_command()
                monitor.set_commands(ZERO_COMMAND)
                self.terminal_zero_tick = monitor.tick
                break
