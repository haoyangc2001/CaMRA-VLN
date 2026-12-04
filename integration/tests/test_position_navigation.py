"""Exercise position feedback against explicit physical-state samples."""

from dataclasses import replace
import math

import pytest

from camra_navigation.envs.physical_v2 import PhysicalState
from camra_navigation.frames import quat_from_yaw, wrap_angle
from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps.geometry import footprint_at, physical_collision
from nav043_measured_budget import MeasuredNavigation
from nav067_sources import E, NAV, REGISTRATION, load

from NaVILA_CaMRA.integration.actions import ActionRejection, LocalGoal, PoseSample, parse_action, target_from_action
from NaVILA_CaMRA.integration.position_navigation import ZERO_COMMAND, PositionNavigation, TaskEndpoint


@pytest.fixture
def inputs():
    spec = MapSpec(
        "nc006-test", "L1_empty", 0, (-5.0, 5.0, -5.0, 5.0), (0.0, 0.0),
        0.0, (3.0, 0.0), (), "test",
    )
    state = PhysicalState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, (1.0, 0.0, 0.0, 0.0))
    ctx = E.build_rollout_ctx("full")
    prereg = load(NAV / "config" / REGISTRATION)
    return spec, ctx["geom"], ctx["cm"], state, 1.0, prereg


def new_monitor(inputs, deadline=60, endpoint=None):
    return PositionNavigation(
        *inputs, task_id="test", deadline_ticks=deadline, read_work=lambda tick: 0.025,
        endpoint=endpoint,
    )


def goal(index, tick, x):
    return LocalGoal(f"goal-{index}", f"request-{index}", tick, "position", x_m=x, y_m=0.0)


def test_position_finish_moves_sideways_in_the_terminal_heading(inputs):
    monitor = PositionNavigation(*inputs, task_id="test", deadline_ticks=600,
                                 read_work=lambda tick: 0.025, finish_position=True)
    target = replace(goal(1, 0, 0.0), y_m=0.20, yaw_rad=0.0)
    monitor.accept_position(target)
    finish = monitor.position_finish
    assert finish.command() == ZERO_COMMAND
    finish.settled_ticks = 100
    assert finish.command()[0] == pytest.approx((0, 0.4, 0))


def test_two_sequential_goals_share_one_clock_and_budget(inputs):
    monitor = new_monitor(inputs)
    state = inputs[3]
    accepted = monitor.accept_position(goal(1, 0, 0.25))
    assert accepted.distance_m == 0.25
    assert monitor.feedback == [accepted]
    assert monitor.observation(0) == pytest.approx(
        MeasuredNavigation(replace(inputs[0], goal=(0.25, 0.0)), *inputs[1:],
                           lambda tick: 0.025).observation(0)
    )
    for tick in range(1, 21):
        state = replace(state, x=tick * 0.011)
        report = monitor.advance([state], physics_tick=tick)
        assert report["ended"] == []
    assert monitor.feedback[-1].status == "completed"
    assert monitor.feedback[-1].sim_tick == 19
    assert monitor.map_spec is inputs[0]
    assert monitor.budgets[0].spent_J == pytest.approx(0.5)
    assert monitor.times[0] == pytest.approx(0.1)
    assert monitor.accept_position(goal(2, 20, 0.72)).distance_m == pytest.approx(0.5)

    for tick in range(21, 41):
        report = monitor.advance([replace(state, x=0.22 + (tick - 20) * 0.025)], physics_tick=tick)
        assert report["ended"] == []
    assert [event.status for event in monitor.feedback] == ["accepted", "completed"] * 2
    assert monitor.feedback[-1].sim_tick == 38
    assert monitor.budgets[0].spent_J == pytest.approx(1.0)
    assert monitor.budgets[0].charges == 40
    assert monitor.times[0] == pytest.approx(0.2)
    assert [row["physics_tick"] for row in monitor.rows] == list(range(1, 41))


def test_safety_failure_takes_precedence_over_arrival(inputs):
    monitor = new_monitor(inputs)
    monitor.accept_position(goal(1, 0, 0.25))
    report = monitor.advance([replace(inputs[3], x=0.25, height=0.10)], physics_tick=1)
    assert report["ended"] == [0]
    assert monitor.labels == ["fall"]
    assert monitor.feedback[-1].status == "failed"
    assert monitor.feedback[-1].reason == "fall"
    assert monitor.budgets[0].spent_J == pytest.approx(0.025)


def test_simulator_contact_terminates_even_when_the_navigation_map_is_empty(inputs):
    monitor = PositionNavigation(
        *inputs, task_id="test", deadline_ticks=60, read_work=lambda tick: 0.025,
        read_collision=lambda: True,
    )
    monitor.accept_position(goal(1, 0, 0.25))
    report = monitor.advance([replace(inputs[3], x=0.25)], physics_tick=1)
    assert report["ended"] == [0]
    assert monitor.labels == ["collision"]
    assert monitor.feedback[-1].reason == "collision"
    assert monitor.rows[-1]["events"]["collision"]
    assert monitor.budgets[0].spent_J == pytest.approx(0.025)


def test_finish_requires_measured_settling_after_moving_through_goal(inputs):
    monitor = PositionNavigation(
        *inputs, task_id="test", deadline_ticks=200, read_work=lambda tick: 0.025,
        finish_position=True,
    )
    monitor.accept_position(goal(1, 0, 0.25))
    finish = monitor.position_finish
    assert finish.command() == ZERO_COMMAND
    assert finish.started_tick == 0
    state = replace(inputs[3], x=0.25)
    monitor.set_commands(ZERO_COMMAND)
    monitor.advance([replace(state, vx=0.2)], physics_tick=1)
    assert not monitor.rows[-1]["events"]["goal_reached"]
    assert finish.settled_ticks == 0
    for tick in range(2, 102):
        monitor.advance([state], physics_tick=tick)
        assert monitor.rows[-1]["events"]["goal_reached"] is (tick == 101)
    assert monitor.feedback[-1].reason == "position_reached"
    assert monitor.budgets[0].charges == 101


def test_finish_waits_for_clearance_and_brakes_when_clearance_is_lost(inputs):
    monitor = PositionNavigation(
        *inputs, task_id="test", deadline_ticks=200, read_work=lambda tick: 0.025,
        finish_position=True,
    )
    monitor.accept_position(goal(1, 0, 0.75))
    finish = monitor.position_finish
    assert finish.command() is None
    state = inputs[3]
    monitor.advance([replace(state, x=0.3)], physics_tick=1)
    assert finish.command() == ZERO_COMMAND
    monitor.advance([replace(state, x=2.0)], physics_tick=2)
    assert finish.command() == ZERO_COMMAND
    assert finish.failure == "finish_clearance"


def test_deadline_ends_the_task(inputs):
    monitor = new_monitor(inputs, deadline=2)
    monitor.accept_position(goal(1, 0, 0.25))
    monitor.advance([inputs[3]], physics_tick=1)
    assert monitor.feedback[-1].status == "accepted"
    report = monitor.advance([inputs[3]], physics_tick=2)
    assert report["ended"] == [0]
    assert monitor.labels == ["timeout"]
    assert monitor.feedback[-1].status == "timed_out"


@pytest.mark.parametrize("ids", [
    {"goal_id": "new-id"},
    {"request_id": "new-request"},
])
def test_reused_request_or_goal_cannot_replace_an_active_goal(inputs, ids):
    monitor = new_monitor(inputs)
    original = goal(1, 0, 0.25)
    monitor.accept_position(original)
    with pytest.raises(ActionRejection) as error:
        monitor.accept_position(replace(original, **ids))
    assert error.value.reason == "duplicate_goal"
    assert monitor.goal == original
    assert monitor.execution_seq == len(monitor.feedback) == 1


def test_position_requires_a_fresh_pose_at_the_navigation_boundary(inputs):
    monitor = new_monitor(inputs)
    state = inputs[3]
    monitor.advance([state], physics_tick=1)
    with pytest.raises(ActionRejection) as error:
        monitor.accept_position(goal(1, 1, 0.25))
    assert error.value.reason == "invalid_pose"

    for tick in range(2, 21):
        monitor.advance([state], physics_tick=tick)
    for wrong_tick in (0, 21):
        with pytest.raises(ActionRejection) as error:
            monitor.accept_position(goal(1, wrong_tick, 0.25))
        assert error.value.reason == "invalid_pose"
    assert monitor.feedback == [] and monitor.execution_seq == 0
    assert monitor.accept_position(goal(1, 20, 0.25)).status == "accepted"


def test_short_position_goal_uses_measured_five_centimetre_radius(inputs):
    monitor = new_monitor(inputs)
    monitor.accept_position(goal(1, 0, 0.25))
    for tick, x in enumerate((0.0, 0.199, 0.201), start=1):
        monitor.advance([replace(inputs[3], x=x)], physics_tick=tick)
        assert monitor.rows[-1]["events"]["goal_reached"] is (tick == 3)
    assert [(event.status, event.sim_tick) for event in monitor.feedback] == [
        ("accepted", 0), ("completed", 3),
    ]


@pytest.mark.parametrize("sign", [-1, 1])
def test_heading_crosses_pi_and_waits_for_measured_yaw_rate(inputs, sign):
    import math

    initial = replace(inputs[3], yaw=sign * math.radians(170))
    initial = replace(initial, quat=quat_from_yaw(initial.yaw))
    monitor = new_monitor((*inputs[:3], initial, *inputs[4:]))
    pose = PoseSample(0, 0.0, initial.x, initial.y, initial.yaw)
    action = "turn left 30 degrees" if sign > 0 else "turn right 30 degrees"
    intent = parse_action(action, task_id="test", request_id="turn")
    goal = target_from_action(intent, pose, goal_id="turn-goal")
    assert monitor.accept_heading(goal).status == "accepted"
    assert monitor.heading_command()[0] == [0.0, 0.0, sign * 0.5]
    state = replace(initial, yaw=goal.yaw_rad, quat=quat_from_yaw(goal.yaw_rad))
    monitor.advance([replace(state, wz=sign * 0.2)], physics_tick=1)
    assert monitor.feedback[-1].status == "accepted"
    assert monitor.heading_command()[0] == [0.0, 0.0, 0.0]
    monitor.advance([state], physics_tick=2)
    assert monitor.feedback[-1].status == "completed"
    assert monitor.active[0]
    assert monitor.budgets[0].charges == 2
    assert wrap_angle(goal.yaw_rad - initial.yaw) == pytest.approx(sign * math.pi / 6)


def test_heading_rejects_wall_in_sweep_with_clear_initial_footprint(inputs):
    import math

    spec, geom, _, state, *_ = inputs
    initial_y = footprint_at(geom, (0.0, 0.0), 0.0).vertices[:, 1].max()
    turned_y = footprint_at(geom, (0.0, 0.0), math.pi / 4).vertices[:, 1].max()
    assert turned_y > initial_y
    spec = replace(spec, extent=(-5.0, 5.0, -5.0, (initial_y + turned_y) / 2))
    monitor = new_monitor((spec, *inputs[1:]))
    assert not any(physical_collision((state.x, state.y), state.yaw, poly, geom)
                   for poly in monitor._raw)
    goal = LocalGoal("turn", "req", 0, "heading", yaw_rad=math.pi / 4, start_xy_m=(0.0, 0.0))
    rejected = monitor.accept_heading(goal)
    assert (rejected.status, rejected.reason) == ("rejected", "heading_sweep_blocked")
    assert monitor.goal is None and monitor.tick == 0


def test_heading_reports_drift_before_completion(inputs):
    monitor = new_monitor(inputs)
    monitor.accept_heading(LocalGoal("turn", "req", 0, "heading", yaw_rad=0.5, start_xy_m=(0.0, 0.0)))
    state = replace(inputs[3], x=0.101, yaw=0.5, quat=quat_from_yaw(0.5))
    monitor.advance([state], physics_tick=1)
    assert (monitor.feedback[-1].status, monitor.feedback[-1].reason) == ("failed", "heading_drift_exceeded")


def test_heading_stagnation_uses_angle_progress(inputs):
    monitor = new_monitor(inputs, deadline=1500)
    monitor.accept_heading(LocalGoal("turn", "req", 0, "heading", yaw_rad=0.5, start_xy_m=(0.0, 0.0)))
    for tick in range(1, 1001):
        yaw = 0.1 if tick >= 401 else 0.0
        state = replace(inputs[3], yaw=yaw, quat=quat_from_yaw(yaw))
        monitor.advance([state], physics_tick=tick)
    assert monitor.feedback[-1].status == "accepted"
    assert not monitor.rows[-1]["events"]["stagnation"]
    monitor.advance([state], physics_tick=1001)
    assert monitor.feedback[-1].reason == "heading_stagnation"


def test_stop_preempts_motion_and_requires_one_hundred_consecutive_steps(inputs):
    monitor = new_monitor(inputs, deadline=200)
    monitor.accept_position(goal(1, 0, 0.25))
    event = monitor.submit_action("停止", request_id="stop", goal_id="stop-1", sampled_monotonic_s=0.0)
    assert event.status == "accepted" and event.reason == "stop_requested"
    assert monitor.feedback[-2].status == "superseded"
    with pytest.raises(ActionRejection, match="committed to stopping"):
        monitor.accept_position(goal(2, 0, 0.5))

    state = inputs[3]
    monitor.set_commands([[0.2, 0.0, 0.0]])
    monitor.advance([state], physics_tick=1)
    assert monitor.stop_zero_tick is None and monitor.rows[-1]["stop_settled_ticks"] == 0
    monitor.set_commands(ZERO_COMMAND)
    for tick in range(2, 12):
        monitor.advance([state], physics_tick=tick)
    assert monitor.stop_zero_tick == 2 and monitor.rows[-1]["stop_settled_ticks"] == 10
    monitor.advance([replace(state, vx=0.04, vy=0.04)], physics_tick=12)
    assert monitor.rows[-1]["stop_settled_ticks"] == 0
    monitor.advance([replace(state, wz=-0.101)], physics_tick=13)
    for tick in range(14, 114):
        monitor.advance([replace(state, vx=0.05, wz=-0.10)], physics_tick=tick)
        assert monitor.rows[-1]["stop_settled_ticks"] == tick - 13
        assert (monitor.stop_confirmed_tick is not None) == (tick == 113)
    assert monitor.feedback[-1].reason == "stop_settled"
    assert monitor.budgets[0].charges == 113
    assert monitor.active[0]
    with pytest.raises(ActionRejection, match="committed to stopping"):
        monitor.accept_position(goal(2, 113, 0.5))


@pytest.mark.parametrize(("text", "stale", "rejection", "stop_reason"), [
    ("move forward", False, "missing_parameter", "invalid_model_output"),
    (None, False, "invalid_format", "invalid_model_output"),
    ("move forward 25 degrees", False, "invalid_unit", "invalid_model_output"),
    ("move forward 50 cm", True, "stale_input", "stale_input"),
    ("stop", True, "stale_input", "stale_input"),
])
def test_rejected_input_enters_stop_state(inputs, text, stale, rejection, stop_reason):
    monitor = new_monitor(inputs, deadline=200)
    monitor.accept_position(goal(1, 0, 0.25))
    event = monitor.submit_action(text, request_id="reply", goal_id="stop-1",
                                  sampled_monotonic_s=0.0, stale=stale)
    assert (event.status, event.reason, event.goal_id) == ("rejected", rejection, None)
    assert monitor.goal.kind == "stop" and monitor.stop_reason == stop_reason
    assert monitor.feedback[-2].status == "superseded"
    assert monitor.feedback[-1].goal_id == "stop-1"


@pytest.mark.parametrize(("deadline", "fall", "status", "reason"), [
    (99, False, "timed_out", "task_deadline"),
    (100, False, "completed", "stop_settled"),
    (100, True, "failed", "fall"),
])
def test_stop_completion_respects_last_step_and_safety(inputs, deadline, fall, status, reason):
    monitor = new_monitor(inputs, deadline=deadline)
    monitor.accept_stop(LocalGoal("stop-1", "stop", 0, "stop"))
    monitor.set_commands(ZERO_COMMAND)
    for tick in range(1, deadline + 1):
        state = replace(inputs[3], height=0.1) if fall and tick == deadline else inputs[3]
        report = monitor.advance([state], physics_tick=tick)
    assert report["ended"] == [0]
    assert monitor.labels == ["fall" if fall else "timeout"]
    assert (monitor.feedback[-1].status, monitor.feedback[-1].reason) == (status, reason)
    assert (monitor.stop_confirmed_tick is not None) == (status == "completed")
    assert monitor.budgets[0].charges == deadline


@pytest.mark.parametrize(("budget", "buffer_entry", "safe_budgeted"), [
    (10.0, False, True),
    (3.0, False, False),
    (10.0, True, False),
])
def test_task_accounting_survives_two_goal_changes(inputs, budget, buffer_entry, safe_budgeted):
    spec, geom, cost, initial, _, prereg = inputs
    monitor = new_monitor(
        (spec, geom, cost, initial, budget, prereg), deadline=140,
        endpoint=TaskEndpoint(0.5, 0.0, 0.0),
    )
    # Deliberately use a state inside the boundary buffer without touching the wall.
    buffer_y = spec.extent[3] - geom.inflation_radius_m + 0.25
    for tick in range(1, 141):
        if tick <= 20:
            if tick == 1:
                monitor.accept_position(goal(1, 0, 0.25))
            x = tick * 0.0125
        elif tick <= 40:
            if tick == 21:
                monitor.accept_position(goal(2, 20, 0.5))
                assert len(monitor.history[0]) == 1
            x = tick * 0.0125
        else:
            if tick == 41:
                monitor.accept_stop(LocalGoal("stop", "stop", 40, "stop"))
                monitor.set_commands(ZERO_COMMAND)
            x = 0.5
        y = buffer_y if buffer_entry and tick == 1 else 0.0
        monitor.advance([replace(initial, x=x, y=y)], physics_tick=tick)

    rows = monitor.rows
    replay_work = 0.0
    crossed_tick = None
    replay_safety = 0.0
    for row in rows:
        k = row["physics_tick"]
        replay_work = math.fsum(r["measured_step_J"] for r in rows[:k])
        if replay_work >= budget and crossed_tick is None:
            crossed_tick = k
        assert row["t_s"] == pytest.approx(k * 0.005)
        assert row["remaining_s"] == pytest.approx((140 - k) * 0.005)
        assert row["deadline_tick"] == 140 and row["task_id"] == "test"
        assert row["spent_J"] == pytest.approx(replay_work)
        assert row["z_J"] == pytest.approx(budget - replay_work)
        assert row["over_budget_J"] == pytest.approx(max(0.0, replay_work - budget))
        if buffer_entry and k <= 2:
            replay_safety = 1.0
        assert row["safety_y"] == pytest.approx(replay_safety)
        assert row["first_buffer_tick"] == (1 if buffer_entry else None)
    assert [row["execution_seq"] for row in (rows[0], rows[20], rows[40])] == [1, 2, 3]
    assert all(event.monotonic_s is not None for event in monitor.feedback)
    assert [event.execution_seq for event in monitor.feedback if event.status == "completed"] == [1, 2, 3]
    assert rows[19]["task_status"] == rows[39]["task_status"] == "running"
    assert rows[-1]["task_status"] == "succeeded"
    assert rows[-1]["safe_budgeted_success"] is safe_budgeted
    if crossed_tick is None:
        assert rows[-1]["budget_exhausted_tick"] is None
    else:
        # The online ledger adds binary floats sequentially.
        assert abs(rows[-1]["budget_exhausted_tick"] - crossed_tick) <= 1


@pytest.mark.parametrize(("yaw", "height", "status"), [
    (math.pi / 2, 0.4, "timed_out"),
    (0.0, 0.1, "failed"),
])
def test_stop_is_not_itself_task_success(inputs, yaw, height, status):
    monitor = new_monitor(inputs, deadline=100, endpoint=TaskEndpoint(0.0, 0.0, 0.0))
    monitor.accept_stop(LocalGoal("stop", "stop", 0, "stop"))
    monitor.set_commands(ZERO_COMMAND)
    state = replace(inputs[3], yaw=yaw, quat=quat_from_yaw(yaw))
    for tick in range(1, 101):
        monitor.advance([replace(state, height=height) if tick == 100 else state], physics_tick=tick)
    assert monitor.task_state()["task_status"] == status
    assert not monitor.task_state()["safe_budgeted_success"]
    assert monitor.feedback[-1].status == ("completed" if status == "timed_out" else "failed")
