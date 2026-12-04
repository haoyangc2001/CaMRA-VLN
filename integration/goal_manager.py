"""Schedule semantic requests and arbitrate local goals at navigation boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import TYPE_CHECKING, Callable

from camra_navigation.envs.physical_v2 import DT
from camra_navigation.frames import wrap_angle

from .actions import ActionRejection, LocalGoal, PoseSample, parse_action, target_from_action
from .position_navigation import HEADING_TOLERANCE_RAD, NAVIGATION_TICKS, PositionSession, TaskEndpoint

if TYPE_CHECKING:
    from .rgb_camera import RGBFrame


@dataclass(frozen=True)
class GoalTiming:
    request_period_ticks: int = round(1.0 / DT)
    minimum_hold_ticks: int = round(1.0 / DT)
    max_frame_age_ticks: int = round(2.0 / DT)
    max_frame_age_s: float = 3.0
    reply_timeout_s: float = 3.0
    position_delta_m: float = 0.20
    heading_delta_rad: float = math.radians(15)

    def __post_init__(self):
        for value in (self.request_period_ticks, self.minimum_hold_ticks, self.max_frame_age_ticks):
            if type(value) is not int or value <= 0 or value % NAVIGATION_TICKS:
                raise ValueError("timing ticks must be positive multiples of a navigation cycle")
        if not all(math.isfinite(v) and v > 0 for v in (
            self.max_frame_age_s, self.reply_timeout_s, self.position_delta_m, self.heading_delta_rad
        )):
            raise ValueError("wall-clock limits and update thresholds must be positive and finite")


@dataclass(frozen=True)
class SemanticRequest:
    task_id: str
    request_id: str
    instruction: str
    frame_id: int
    frame_tick: int
    captured_s: float
    issued_tick: int
    issued_s: float
    deadline_s: float


@dataclass(frozen=True)
class SemanticReply:
    task_id: str
    request_id: str
    frame_id: int
    raw_text: str
    finished_s: float


class GoalManager:
    """The caller dispatches requests asynchronously and returns replies to step."""

    def __init__(self, session: PositionSession, instruction: str, *, timing: GoalTiming = GoalTiming(),
                 protect_active_motion: bool = False):
        if not instruction.strip():
            raise ValueError("a navigation instruction is required")
        self.session = session
        self.instruction = instruction
        self.timing = timing
        self.protect_active_motion = protect_active_motion
        self.pending: SemanticRequest | None = None
        self._sequence = 0
        self._last_request: SemanticRequest | None = None
        self._last_wall_s = -math.inf
        self._active_geometry: str | None = None
        self._parking_goal_id: str | None = None
        self.events: list[dict] = []

    @property
    def finished(self) -> bool:
        monitor = self.session.monitor
        return not monitor.active[0] or monitor.stop_confirmed_tick is not None

    def _log(self, pose, status, reason, **details):
        self.events.append({"tick": pose.pose_tick, "monotonic_s": pose.sampled_monotonic_s,
                            "status": status, "reason": reason, **details})

    def _stop(self, pose, reason, **details):
        monitor = self.session.monitor
        if monitor.stop_requested_tick is not None:
            return
        previous = monitor.goal
        pending = self.pending
        self.pending = None
        request_id = f"{monitor.task_id}/stop/{pose.pose_tick}"
        goal = LocalGoal(request_id, request_id, pose.pose_tick, "stop")
        monitor.accept_stop(goal, reason=reason)
        self._log(pose, "accepted", reason, previous=asdict(previous) if previous else None,
                  candidate=asdict(goal), cancelled_request=asdict(pending) if pending else None, **details)

    def _refresh_active(self, pose):
        monitor = self.session.monitor
        goal = monitor.goal
        if goal is None:
            if self._parking_goal_id is not None and monitor.feedback:
                event = monitor.feedback[-1]
                if event.goal_id == self._parking_goal_id and event.status == "completed":
                    self._stop(pose, "visual_parking_complete")
                    return
            if monitor.feedback and monitor.feedback[-1].status == "failed":
                self._log(pose, "failed", "active_goal_failed", feedback=asdict(monitor.feedback[-1]))
                self._stop(pose, "active_goal_failed")
            return
        self.session.sync_scene_geometry()
        if monitor.map_spec.geometry_hash() == self._active_geometry:
            return
        rebased = replace(goal, pose_tick=pose.pose_tick)
        if goal.kind == "heading":
            rebased = replace(rebased, start_xy_m=(pose.x_m, pose.y_m))
        check = self.session.check_candidate(rebased, pose)
        self._active_geometry = check.geometry_sha256
        self._log(pose, "retained" if check.accepted else "rejected", "active_geometry_changed",
                  previous=asdict(goal), check=asdict(check))
        if not check.accepted:
            self._stop(pose, "active_goal_unsafe")

    def _change(self, previous, candidate, pose):
        if previous is None:
            return {}, None
        changes = {}
        reason = None
        if previous.kind == candidate.kind == "position":
            distance = math.dist((previous.x_m, previous.y_m), (candidate.x_m, candidate.y_m))
            changes["distance_m"] = distance
            if distance < self.timing.position_delta_m:
                reason = "small_position_change"
        elif previous.kind == candidate.kind == "heading":
            difference = abs(wrap_angle(candidate.yaw_rad - previous.yaw_rad))
            changes["angle_rad"] = difference
            old_error = wrap_angle(previous.yaw_rad - pose.yaw_rad)
            new_error = wrap_angle(candidate.yaw_rad - pose.yaw_rad)
            if difference < self.timing.heading_delta_rad:
                reason = "small_heading_change"
            elif abs(old_error) > HEADING_TOLERANCE_RAD and old_error * new_error < 0:
                reason = "turn_reversal"
        if pose.pose_tick - previous.pose_tick < self.timing.minimum_hold_ticks:
            reason = "minimum_hold"
        return changes, reason

    def _expiration_reason(self, request, pose):
        if pose.sampled_monotonic_s >= request.deadline_s:
            return "request_deadline"
        if (pose.pose_tick - request.frame_tick > self.timing.max_frame_age_ticks
                or pose.sampled_monotonic_s - request.captured_s >= self.timing.max_frame_age_s):
            return "frame_expired"
        return None

    def _guard_action(self, intent, request, pose, details):
        return False

    def _candidate(self, intent, request, pose, details):
        return target_from_action(intent, pose, goal_id=request.request_id)

    def _accepted(self, candidate):
        pass

    def _consume(self, reply: SemanticReply, pose: PoseSample):
        monitor = self.session.monitor
        request = self.pending
        details = {"reply": asdict(reply)}
        if monitor.stop_requested_tick is not None:
            self._log(pose, "ignored", "stop_latched", **details)
            return
        if self._parking_goal_id is not None:
            self._log(pose, "ignored", "visual_parking_active", **details)
            return
        if request is None or (reply.task_id, reply.request_id, reply.frame_id) != (
            request.task_id, request.request_id, request.frame_id
        ):
            self._log(pose, "ignored", "unmatched_reply", **details)
            return

        self.pending = None
        previous = monitor.goal
        details.update(request=asdict(request), previous=asdict(previous) if previous else None)
        now = pose.sampled_monotonic_s
        if not math.isfinite(reply.finished_s) or not request.issued_s <= reply.finished_s <= now:
            self._log(pose, "rejected", "invalid_reply_time", **details)
            self._stop(pose, "invalid_model_output")
            return
        details["inference_elapsed_s"] = reply.finished_s - request.issued_s
        details["reply_age_s"] = now - reply.finished_s
        expiration = self._expiration_reason(request, pose)
        if expiration:
            self._log(pose, "rejected", "stale_reply", expiration=expiration, **details)
            self._stop(pose, "stale_input")
            return
        try:
            intent = parse_action(reply.raw_text, task_id=reply.task_id, request_id=reply.request_id,
                                  frame_id=reply.frame_id)
        except ActionRejection as error:
            self._log(pose, "rejected", error.reason, **details)
            self._stop(pose, "invalid_model_output")
            return
        if self._guard_action(intent, request, pose, details):
            return
        candidate = self._candidate(intent, request, pose, details)
        details["candidate"] = asdict(candidate)
        if candidate.kind != "stop":
            change, hold = self._change(previous, candidate, pose)
            details["change"] = change
            if hold:
                self._log(pose, "retained", hold, **details)
                return
        check, feedback = self.session.accept_candidate(candidate, pose)
        if feedback is None or feedback.status != "accepted":
            reason = feedback.reason if feedback else check.reason
            self._log(pose, "rejected", reason, check=asdict(check), **details)
            return
        self._active_geometry = check.geometry_sha256
        self._accepted(candidate)
        self._log(pose, "accepted", feedback.reason, check=asdict(check), **details)

    def _issue(self, pose: PoseSample, frame: RGBFrame | None):
        if frame is None or self.pending is not None:
            return None
        last = self._last_request
        tick, now = pose.pose_tick, pose.sampled_monotonic_s
        if last and (tick - last.issued_tick < self.timing.request_period_ticks
                     or frame.frame_id <= last.frame_id or frame.sim_tick <= last.frame_tick):
            return None
        if not 0 <= tick - frame.sim_tick <= self.timing.max_frame_age_ticks:
            return None
        if not 0 <= now - frame.captured_monotonic_s < self.timing.max_frame_age_s:
            return None
        self._sequence += 1
        task_id = self.session.monitor.task_id
        request = SemanticRequest(task_id, f"{task_id}/semantic/{self._sequence}", self.instruction,
                                  frame.frame_id, frame.sim_tick, frame.captured_monotonic_s,
                                  tick, now, now + self.timing.reply_timeout_s)
        self.pending = self._last_request = request
        goal = self.session.monitor.goal
        self._log(pose, "requested", "continue_goal" if goal else "wait_at_zero",
                  request=asdict(request), previous=asdict(goal) if goal else None)
        return request

    def step(self, now_s: float, *, frame: RGBFrame | None = None,
             replies: tuple[SemanticReply, ...] = (), stop: bool = False,
             stop_reason: str = "stop_requested",
             parking_target: TaskEndpoint | None = None,
             dispatch: Callable[[SemanticRequest], None] | None = None) -> SemanticRequest | None:
        """Advance one 10 Hz cycle, including cycles with an outstanding request."""
        if self.finished:
            return None
        monitor = self.session.monitor
        if (monitor.tick % NAVIGATION_TICKS or not math.isfinite(now_s)
                or now_s < self._last_wall_s):
            raise ValueError("step requires a navigation boundary and an ordered monotonic clock")
        self._last_wall_s = now_s
        state = monitor.states[0]
        pose = PoseSample(monitor.tick, now_s, state.x, state.y, state.yaw)
        if stop:
            self._stop(pose, stop_reason)
        if monitor.stop_requested_tick is None:
            self._refresh_active(pose)
        if (parking_target is not None and monitor.stop_requested_tick is None
                and self._parking_goal_id is None and self._last_request is not None
                and any(event["status"] == "accepted" and event.get("reply") for event in self.events)):
            goal_id = f"{monitor.task_id}/parking/{monitor.tick}"
            goal = LocalGoal(goal_id, goal_id, monitor.tick, "position",
                             x_m=parking_target.x_m, y_m=parking_target.y_m, yaw_rad=parking_target.yaw_rad)
            check, feedback = self.session.accept_candidate(goal, pose)
            self._log(pose, "accepted" if feedback else "rejected", "visual_parking_target",
                      candidate=asdict(goal), check=asdict(check))
            if feedback:
                self._parking_goal_id = goal_id
                self._active_geometry = check.geometry_sha256
                self.pending = None
        for reply in replies:
            self._consume(reply, pose)
        request = self.pending
        if request is not None:
            expiration = self._expiration_reason(request, pose)
            if expiration:
                self._log(pose, "expired", expiration, request=asdict(request))
                self._stop(pose, "stale_input")
        issued = (self._issue(pose, frame)
                  if monitor.stop_requested_tick is None and self._parking_goal_id is None else None)
        if issued is not None and dispatch is not None:
            dispatch(issued)
        def stop_unsafe(check):
            self._stop(pose, "active_motion_near_buffer", safety_check=check)

        self.session.step(stop_unsafe=stop_unsafe if self.protect_active_motion else None)
        return issued
