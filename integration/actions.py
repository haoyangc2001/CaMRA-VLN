"""Parse one local action and anchor it to the pose at acceptance."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from camra_navigation.frames import body_to_world_point, wrap_angle

Action = Literal["forward", "turn_left", "turn_right", "stop"]
_FORWARD_CM = (25, 50, 75)
_FORWARD_M = tuple(cm / 100 for cm in _FORWARD_CM)
_TURN_DEGREES = (15, 30, 45)
_TURN_RADIANS = tuple(map(math.radians, _TURN_DEGREES))

_ACTIONS: dict[str, Action] = {
    "move forward": "forward",
    "turn left": "turn_left",
    "turn right": "turn_right",
    "前进": "forward",
    "左转": "turn_left",
    "右转": "turn_right",
}
_CENTIMETERS = {"cm", "centimeter", "centimeters", "centimetre", "centimetres", "厘米"}
_METERS = {"m", "meter", "meters", "metre", "metres", "米"}
_DEGREES = {"deg", "degree", "degrees", "°", "度"}
_ANSWER_PREFIX = re.compile(r"^(?:the )?next action is(?:\s*:\s*|\s+)")
_MOTION = re.compile(r"(move forward\b|turn left\b|turn right\b|前进|左转|右转)\s*(.*)")
_PARAMETER = re.compile(
    r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+|nan|inf(?:inity)?))\s*([a-z]+|厘米|米|°|度)?"
)


class ActionRejection(ValueError):
    """Input rejection with a stable reason for the caller's feedback."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _require_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ActionRejection("invalid_context", f"{field} must be a nonempty string")


@dataclass(frozen=True)
class ActionIntent:
    task_id: str
    request_id: str
    frame_id: int | str | None
    raw_text: str
    action: Action
    distance_m: float | None = None
    angle_rad: float | None = None

    def __post_init__(self) -> None:
        _require_id(self.task_id, "task_id")
        _require_id(self.request_id, "request_id")
        if not isinstance(self.raw_text, str):
            raise ActionRejection("invalid_format", "action text must be a string")
        if isinstance(self.frame_id, str):
            _require_id(self.frame_id, "frame_id")
        elif self.frame_id is not None and (
            type(self.frame_id) is not int or self.frame_id < 0
        ):
            raise ActionRejection(
                "invalid_context", "frame_id must be a nonnegative integer or nonempty string"
            )

        if self.action == "forward" and self.angle_rad is None:
            value, allowed = self.distance_m, _FORWARD_M
        elif self.action in ("turn_left", "turn_right") and self.distance_m is None:
            value, allowed = self.angle_rad, _TURN_RADIANS
        elif self.action == "stop" and self.distance_m is None and self.angle_rad is None:
            return
        else:
            raise ActionRejection("invalid_format", "action and motion parameters do not match")

        if value is None:
            raise ActionRejection("missing_parameter", "motion requires a magnitude")
        if value not in allowed:
            raise ActionRejection("out_of_range", "magnitude is outside the supported action set")


@dataclass(frozen=True)
class PoseSample:
    pose_tick: int
    sampled_monotonic_s: float
    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        if type(self.pose_tick) is not int or self.pose_tick < 0:
            raise ActionRejection("invalid_pose", "pose_tick must be a nonnegative integer")
        values = (self.sampled_monotonic_s, self.x_m, self.y_m, self.yaw_rad)
        try:
            finite = all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in values
            )
        except OverflowError:
            finite = False
        if not finite:
            raise ActionRejection("invalid_pose", "pose time and coordinates must be finite")


@dataclass(frozen=True)
class LocalGoal:
    goal_id: str
    request_id: str
    pose_tick: int
    kind: Literal["position", "heading", "stop"]
    x_m: float | None = None
    y_m: float | None = None
    yaw_rad: float | None = None
    start_xy_m: tuple[float, float] | None = None


def parse_action(
    text: str, *, task_id: str, request_id: str, frame_id: int | str | None = None
) -> ActionIntent:
    """Read one complete upstream answer or manual action, preserving its source."""
    if not isinstance(text, str):
        raise ActionRejection("invalid_format", "action text must be a string")
    sentence = _ANSWER_PREFIX.sub("", " ".join(text.lower().split()))
    if sentence.endswith((".", "。")):
        sentence = sentence[:-1].rstrip()
    if sentence in {"stop", "停止"}:
        return ActionIntent(task_id, request_id, frame_id, text, "stop")

    motion = _MOTION.fullmatch(sentence)
    if motion is None:
        raise ActionRejection("invalid_format", "expected exactly one supported action")
    verb, parameter = motion.groups()
    if not parameter:
        raise ActionRejection("missing_parameter", "motion requires a magnitude and unit")
    match = _PARAMETER.fullmatch(parameter)
    if match is None:
        raise ActionRejection("invalid_format", "expected one magnitude followed by its unit")
    number, unit = match.groups()
    magnitude = Decimal(number)
    if not magnitude.is_finite():
        raise ActionRejection("non_finite", "motion magnitude must be finite")
    if unit is None:
        raise ActionRejection("missing_parameter", "motion requires a magnitude and unit")

    action = _ACTIONS[verb]
    if action == "forward":
        if unit in _CENTIMETERS:
            allowed, divisor = _FORWARD_CM, 100
        elif unit in _METERS:
            allowed, divisor = _FORWARD_M, 1
        else:
            raise ActionRejection("invalid_unit", "forward requires a distance in centimetres or metres")
        if magnitude in allowed:
            return ActionIntent(
                task_id, request_id, frame_id, text, action, distance_m=float(magnitude) / divisor
            )
    else:
        if unit not in _DEGREES:
            raise ActionRejection("invalid_unit", "turning requires an angle in degrees")
        if magnitude in _TURN_DEGREES:
            return ActionIntent(
                task_id, request_id, frame_id, text, action, angle_rad=math.radians(float(magnitude))
            )
    raise ActionRejection("out_of_range", "magnitude is outside the supported action set")


def target_from_action(intent: ActionIntent, pose: PoseSample, *, goal_id: str) -> LocalGoal:
    """Fix a map target using the caller's pose sample at the acceptance boundary."""
    _require_id(goal_id, "goal_id")
    if intent.distance_m is not None:
        x_m, y_m = body_to_world_point(pose.yaw_rad, pose.x_m, pose.y_m, intent.distance_m, 0.0)
        return LocalGoal(goal_id, intent.request_id, pose.pose_tick, "position", x_m=x_m, y_m=y_m)
    if intent.angle_rad is not None:
        delta = intent.angle_rad if intent.action == "turn_left" else -intent.angle_rad
        yaw_rad = wrap_angle(pose.yaw_rad + delta)
        return LocalGoal(
            goal_id, intent.request_id, pose.pose_tick, "heading",
            yaw_rad=yaw_rad,
            start_xy_m=(pose.x_m, pose.y_m),
        )
    return LocalGoal(goal_id, intent.request_id, pose.pose_tick, "stop")
