import math
from dataclasses import FrozenInstanceError, replace

import pytest

from NaVILA_CaMRA.integration.actions import (
    ActionIntent,
    ActionRejection,
    LocalGoal,
    PoseSample,
    parse_action,
    target_from_action,
)


@pytest.mark.parametrize("distance_cm", [25, 50, 75])
def test_manual_and_upstream_forward_agree(distance_cm):
    distance_m = distance_cm / 100
    upstream = f" The next action is move forward {distance_cm} cm.\n"
    intent = parse_action(upstream, task_id="task", request_id="forward", frame_id=12)
    assert intent == ActionIntent("task", "forward", 12, upstream, "forward", distance_m)
    arrival_pose = PoseSample(220, 2.0, 2.0, 3.0, math.pi / 2)
    expected = LocalGoal("goal", "forward", 220, "position", x_m=2.0, y_m=3.0 + distance_m)
    assert target_from_action(intent, arrival_pose, goal_id="goal") == expected

    for text in (f"前进 {distance_cm} 厘米", f"前进{distance_m}米"):
        manual = parse_action(text, task_id="task", request_id="forward")
        assert manual.frame_id is None
        assert target_from_action(manual, arrival_pose, goal_id="goal") == expected


def test_forward_uses_acceptance_pose_and_does_not_move_after_conversion():
    intent = parse_action("Move forward 25 cm", task_id="task", request_id="forward", frame_id=2)
    frame_pose = PoseSample(100, 1.0, 1.0, 1.0, 0.0)
    accepted_pose = PoseSample(120, 1.1, 2.0, 3.0, -math.pi / 4)
    goal = target_from_action(intent, accepted_pose, goal_id="goal")
    offset = 0.25 / math.sqrt(2)
    assert (goal.x_m, goal.y_m) == pytest.approx((2.0 + offset, 3.0 - offset))
    assert goal.pose_tick == 120
    assert goal != target_from_action(intent, frame_pose, goal_id="goal")
    with pytest.raises(FrozenInstanceError):
        goal.x_m = 4.0


@pytest.mark.parametrize("angle", [15, 30, 45])
@pytest.mark.parametrize(("turn", "manual", "sign"), [("left", "左转", 1), ("right", "右转", -1)])
def test_manual_and_upstream_turn_agree_across_pi(angle, turn, manual, sign):
    pose = PoseSample(140, 1.3, 2.0, 3.0, math.radians(sign * 170))
    text = f"The next action is turn {turn} {angle} degree."
    intent = parse_action(text, task_id="task", request_id="turn", frame_id="frame")
    assert intent.action == f"turn_{turn}"
    assert intent.distance_m is None
    assert intent.angle_rad == pytest.approx(math.radians(angle))
    goal = target_from_action(intent, pose, goal_id="goal")
    assert (goal.kind, goal.start_xy_m, goal.pose_tick) == ("heading", (2.0, 3.0), 140)
    assert goal.yaw_rad == pytest.approx(math.radians(sign * (170 + angle - 360)))

    manual_intent = parse_action(f"{manual}{angle}度。", task_id="task", request_id="turn")
    assert target_from_action(manual_intent, pose, goal_id="goal") == goal


@pytest.mark.parametrize("heading_deg", [150, -150])
def test_pi_endpoint_follows_camra_convention(heading_deg):
    turn = "left" if heading_deg > 0 else "right"
    intent = parse_action(f"Turn {turn} 30 degrees", task_id="task", request_id="turn")
    pose = PoseSample(140, 1.3, 2.0, 3.0, math.radians(heading_deg))
    goal = target_from_action(intent, pose, goal_id="goal")
    assert goal.yaw_rad == pytest.approx(math.pi)
    assert goal.yaw_rad > 0


@pytest.mark.parametrize("text", ["STOP.", "The next action is stop.", "停止。"])
def test_stop_has_no_movement_parameters(text):
    intent = parse_action(text, task_id="task", request_id="stop")
    assert intent == ActionIntent("task", "stop", None, text, "stop")
    pose = PoseSample(180, 1.5, 2.0, 3.0, -math.pi)
    assert target_from_action(intent, pose, goal_id="goal") == LocalGoal("goal", "stop", 180, "stop")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "invalid_format"),
        (None, "invalid_format"),
        ("The next action is move forward.", "missing_parameter"),
        ("move forward 25", "missing_parameter"),
        ("turn left", "missing_parameter"),
        ("turn right 30", "missing_parameter"),
        ("move forward 25 degrees", "invalid_unit"),
        ("turn left 30 cm", "invalid_unit"),
        ("move forward 25 mm", "invalid_unit"),
        ("move forward 0 cm", "out_of_range"),
        ("move forward 26 cm", "out_of_range"),
        ("move forward 100 cm", "out_of_range"),
        ("move forward -25 cm", "out_of_range"),
        ("move forward 0.25000000000000000000000000001 m", "out_of_range"),
        ("turn left 60 degree", "out_of_range"),
        ("turn right -30 degree", "out_of_range"),
        ("前进 NaN 厘米", "non_finite"),
        ("turn left +inf degrees", "non_finite"),
        ("The next action is move forward 25 cm, then stop.", "invalid_format"),
        ("Stop. Move forward 25 cm.", "invalid_format"),
        ("The next action is not to stop.", "invalid_format"),
        ("turn left 30 or 45 degree", "invalid_format"),
        ("停止 0 米", "invalid_format"),
    ],
)
def test_rejects_invalid_or_ambiguous_actions(text, reason):
    with pytest.raises(ActionRejection) as error:
        parse_action(text, task_id="task", request_id="request")
    assert error.value.reason == reason


@pytest.mark.parametrize("context", [{"task_id": ""}, {"request_id": " "}, {"frame_id": -1}, {"frame_id": True}])
def test_rejects_invalid_context(context):
    kwargs = {"task_id": "task", "request_id": "request", **context}
    with pytest.raises(ActionRejection) as error:
        parse_action("stop", **kwargs)
    assert error.value.reason == "invalid_context"


@pytest.mark.parametrize("values", [{"yaw_rad": math.nan}, {"x_m": math.inf}, {"pose_tick": -1}, {"sampled_monotonic_s": False}])
def test_rejects_invalid_pose(values):
    with pytest.raises(ActionRejection) as error:
        replace(PoseSample(0, 0.0, 0.0, 0.0, 0.0), **values)
    assert error.value.reason == "invalid_pose"
