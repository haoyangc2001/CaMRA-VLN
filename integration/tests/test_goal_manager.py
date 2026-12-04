"""Exercise semantic request sequences with the real navigation session."""

from dataclasses import asdict, replace
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from camra_navigation.envs.physical_v2 import DT, PhysicalState
from camra_navigation.frames import quat_from_yaw
from camra_navigation.maps.generator import MapSpec
from nav067_sources import E, NAV, REGISTRATION, load

from NaVILA_CaMRA.integration.goal_manager import GoalManager, GoalTiming, SemanticReply
from NaVILA_CaMRA.integration.position_navigation import (
    NAVIGATION_TICKS, STOP_TICKS, ZERO_COMMAND, PositionSession, TaskEndpoint,
)
from NaVILA_CaMRA.integration.rgb_camera import RGBFrame


class SampledRobot:
    """Supply controlled physical samples and charge the account on every tick."""

    def __init__(self):
        self.tick = 0
        self.env = SimpleNamespace(bridge=SimpleNamespace(zero_command=Mock()))
        self.state = PhysicalState(0, 0, 0, 0, 0, 0, 0.4, (1, 0, 0, 0))

    def states(self):
        return [self.state]

    def policy_step(self, command, *, monitor, recorder):
        for _ in range(4):
            self.tick += 1
            recorder.k = self.tick
            monitor.advance(self.states(), physics_tick=self.tick)
            if not monitor.active[0]:
                break


@pytest.fixture(scope="module")
def configuration():
    ctx = E.build_rollout_ctx("full")
    return ctx["geom"], ctx["cm"], load(NAV / "config" / REGISTRATION)


@pytest.fixture
def scenario(configuration, tmp_path):
    runs = []

    def build(*, timing=GoalTiming(), endpoint=None, protect_active_motion=False):
        robot = SampledRobot()
        world = MapSpec("goal-manager", "L1_empty", 0, (-6, 6, -6, 6), (0, 0),
                        0, (1.5, 0), (), "test")
        scene = SimpleNamespace(map=world)
        geometry, cost, prereg = configuration
        # Keep the production normalized-velocity mapping with a deterministic actor.
        net = SimpleNamespace(act=lambda *_args, **_kwargs: (torch.tensor([[0.5, 0, 0]]), None, None))
        recorder = SimpleNamespace(k=0, energy_step=np.full((3000, 1), 0.02),
                                   begin_window=lambda: None)
        session = PositionSession(robot, net, recorder, world, geometry, cost, 10, prereg,
                                  task_id="test", deadline_ticks=3000,
                                  endpoint=endpoint, read_scene_map=lambda: scene.map)
        manager = GoalManager(session, "Go to the red marker", timing=timing,
                              protect_active_motion=protect_active_motion)
        runs.append(manager)
        return manager, robot, scene

    yield build

    for run, manager in enumerate(runs):
        session = manager.session
        payload = {"decisions": manager.events, "navigation": session.navigation_rows,
                   "feedback": [asdict(event) for event in session.monitor.feedback],
                   "task": session.monitor.task_state()}
        (tmp_path / f"trace-{run}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )


def step(manager, tick=None, *, frame=False, replies=(), stop=False, stop_reason="stop_requested", now=None):
    monitor = manager.session.monitor
    if tick is not None:
        while monitor.tick < tick:
            assert not manager.finished
            manager.step(monitor.tick * DT)
        assert monitor.tick == tick
    now = monitor.tick * DT if now is None else now
    if frame is True:
        frame = RGBFrame(monitor.tick, monitor.tick, now, np.zeros((1, 1, 3), dtype=np.uint8))
    return manager.step(now, frame=frame or None, replies=replies, stop=stop, stop_reason=stop_reason)


def reply(request, text, *, delay=0.05):
    return SemanticReply(request.task_id, request.request_id, request.frame_id,
                         text, request.issued_s + delay)


@pytest.mark.parametrize(("endpoint_x", "task_status"), [(0, "succeeded"), (1, "running")])
def test_live_dispatch_and_model_stop_use_the_scene_endpoint(scenario, endpoint_x, task_status):
    manager, robot, _ = scenario(endpoint=TaskEndpoint(endpoint_x, 0, 0))
    monitor = manager.session.monitor
    frame = RGBFrame(0, 0, 0.0, np.zeros((1, 1, 3), dtype=np.uint8))
    dispatched = []

    def dispatch(request):
        dispatched.append((robot.tick, request))

    request = manager.step(0.0, frame=frame, dispatch=dispatch)
    assert dispatched == [(0, request)]
    assert robot.tick == NAVIGATION_TICKS
    step(manager, replies=(reply(request, "Stop"),))
    assert not manager.finished
    step(manager, STOP_TICKS)
    assert monitor.stop_confirmed_tick == NAVIGATION_TICKS + STOP_TICKS
    assert manager.finished and monitor.task_state()["task_status"] == task_status
    assert robot.env.bridge.zero_command.call_count == (task_status == "succeeded")


def test_request_cadence_and_position_updates(scenario):
    manager, robot, _ = scenario()
    session, monitor = manager.session, manager.session.monitor
    first = step(manager, frame=True)
    robot.state = replace(robot.state, x=0.10)
    assert step(manager, 20, frame=True) is None
    assert all(row["command"] == ZERO_COMMAND for row in session.navigation_rows)
    step(manager, 40, replies=(reply(first, "Move forward 25 cm"),))
    original = monitor.goal
    assert (original.pose_tick, original.x_m) == (40, 0.35)
    assert step(manager, 180, frame=True) is None
    second = step(manager, 200, frame=True)
    assert second.issued_tick - first.issued_tick == 200
    robot.state = replace(robot.state, x=0.18)
    assert step(manager, 220, frame=True) is None
    waiting = session.navigation_rows[-1]
    assert waiting["goal_id"] == original.goal_id and waiting["command"][0][0] > 0
    step(manager, 240, replies=(reply(second, "Move forward 25 cm"),))
    assert monitor.goal == original
    decision = manager.events[-1]
    assert (decision["status"], decision["reason"]) == ("retained", "small_position_change")
    assert decision["change"]["distance_m"] == pytest.approx(0.08)
    third = step(manager, 400, frame=True)
    step(manager, 420, replies=(reply(third, "Move forward 75 cm"),))
    assert monitor.goal.x_m == pytest.approx(0.93)
    decision = manager.events[-1]
    assert decision["check"]["geometry_tick"] == 420
    assert decision["previous"]["goal_id"] == original.goal_id
    assert decision["change"]["distance_m"] == pytest.approx(0.58)
    assert [row["physics_tick"] for row in session.navigation_rows] == list(range(0, 421, 20))
    assert monitor.budgets[0].charges == 440
    assert monitor.budgets[0].spent_J == pytest.approx(8.8)
    robot.state = replace(robot.state, x=monitor.goal.x_m)
    step(manager)
    assert monitor.goal is None and monitor.feedback[-1].status == "completed"
    step(manager)
    assert session.navigation_rows[-1]["command"] == ZERO_COMMAND


def test_alternating_turns_keep_the_unfinished_heading(scenario):
    manager, robot, _ = scenario()
    monitor = manager.session.monitor
    first = step(manager, frame=True)
    step(manager, 20, replies=(reply(first, "Turn left 45 degrees"),))
    old = monitor.goal
    for tick, action, reason in (
        (200, "Turn right 45 degrees", "turn_reversal"),
        (400, "Turn left 45 degrees", "small_heading_change"),
        (600, "Turn right 45 degrees", "turn_reversal"),
    ):
        if tick == 400:
            yaw = math.radians(10)
            robot.state = replace(robot.state, yaw=yaw, quat=quat_from_yaw(yaw))
        request = step(manager, tick, frame=True)
        step(manager, tick + 20, replies=(reply(request, action),))
        assert monitor.goal == old
        decision = manager.events[-1]
        assert decision["reason"] == reason and decision["change"]["angle_rad"] > 0
        assert manager.session.navigation_rows[-1]["command"][0][2] > 0
    fourth = step(manager, 800, frame=True)
    step(manager, 820, replies=(reply(fourth, "Turn left 15 degrees"),))
    assert monitor.goal.yaw_rad == pytest.approx(math.radians(25))
    assert manager.events[-1]["status"] == "accepted"


def test_hold_and_model_stop(scenario):
    manager, _, _ = scenario(timing=GoalTiming(request_period_ticks=40))
    first = step(manager, frame=True)
    step(manager, 20, replies=(reply(first, "Turn left 30 degrees"),))
    second = step(manager, 40, frame=True)
    step(manager, 60, replies=(reply(second, "Move forward 75 cm"),))
    assert manager.events[-1]["reason"] == "minimum_hold"
    assert manager.session.monitor.goal.request_id == first.request_id
    third = step(manager, 80, frame=True)
    step(manager, 100, replies=(reply(third, "Stop"),))
    assert manager.session.monitor.stop_reason == "stop_requested"
    assert manager.session.navigation_rows[-1]["command"] == ZERO_COMMAND


def test_delay_and_out_of_order_replies_preserve_pending_request(scenario):
    manager, _, _ = scenario()
    first = step(manager, frame=True)
    for issued in range(20, 241, 20):
        assert step(manager, issued, frame=True) is None
    valid = reply(first, "Turn left 45 degrees", delay=1.0)
    async_replies = (
        replace(valid, task_id="old-task", raw_text="Stop"),
        replace(valid, request_id="old-request"),
        replace(valid, frame_id=-1),
        valid,
        valid,
    )
    second = step(manager, 260, frame=True, replies=async_replies)
    assert second.request_id != first.request_id
    assert [event["reason"] for event in manager.events[1:-1]] == [
        "unmatched_reply", "unmatched_reply", "unmatched_reply", "heading_accepted", "unmatched_reply",
    ]
    assert manager.events[4]["inference_elapsed_s"] == 1.0
    step(manager, 280, replies=(valid,))
    assert manager.pending == second
    assert manager.session.monitor.goal.request_id == first.request_id


@pytest.mark.parametrize(("case", "reason"), [
    ("deadline", "stale_reply"),
    ("capture_age", "stale_reply"),
    ("sim_age", "frame_expired"),
    ("missing", "request_deadline"),
    ("format", "invalid_format"),
    ("future_reply", "invalid_reply_time"),
])
def test_expired_or_invalid_input_cannot_install_motion(scenario, case, reason):
    manager, _, _ = scenario()
    frame = RGBFrame(0, 0, -2.9 if case == "capture_age" else 0, np.zeros((1, 1, 3), np.uint8))
    request = step(manager, frame=frame)
    if case == "sim_age":
        step(manager, 400)
        step(manager, 420)
    else:
        now = 3.0 if case in ("deadline", "missing") else 0.2
        text = "go that way" if case == "format" else "Move forward 75 cm"
        finished_delay = 0.3 if case == "future_reply" else 0.05
        replies = () if case == "missing" else (reply(request, text, delay=finished_delay),)
        step(manager, now=now, replies=replies)
    assert manager.events[-2]["reason"] == reason
    if case in ("deadline", "capture_age"):
        assert manager.events[-2]["expiration"] == (
            "request_deadline" if case == "deadline" else "frame_expired"
        )
    monitor = manager.session.monitor
    assert monitor.stop_requested_tick is not None
    assert monitor.goal.kind == "stop" and monitor.execution_seq == 1
    assert manager.pending is None
    assert all(row["command"] == ZERO_COMMAND for row in manager.session.navigation_rows)


def test_obstacle_rejects_candidate_and_stops_an_active_goal(scenario):
    manager, _, scene = scenario()
    initial = scene.map
    blocked = replace(initial, islands=((0.65, 0, 0.30, 12, 0),))
    first = step(manager, frame=True)
    scene.map = blocked
    step(manager, 20, replies=(reply(first, "Move forward 75 cm"),))
    monitor = manager.session.monitor
    assert monitor.goal is None
    decision = manager.events[-1]
    assert decision["reason"] == "inside_obstacle"
    assert decision["check"]["geometry_sha256"] == blocked.geometry_hash()
    scene.map = initial
    second = step(manager, 200, frame=True)
    step(manager, 220, replies=(reply(second, "Move forward 75 cm"),))
    assert monitor.goal.kind == "position"
    third = step(manager, 400, frame=True)
    scene.map = blocked
    step(manager, 420, replies=(reply(third, "Turn left 15 degrees"),))
    assert monitor.stop_reason == "active_goal_unsafe" and manager.pending is None
    assert manager.session.navigation_rows[-1]["command"] == ZERO_COMMAND
    rejection, stop, ignored = manager.events[-3:]
    assert rejection["check"]["geometry_sha256"] == blocked.geometry_hash()
    assert rejection["check"]["geometry_tick"] == 420
    assert stop["cancelled_request"]["request_id"] == third.request_id
    assert ignored["reason"] == "stop_latched"


def test_execution_failure_stops_before_processing_another_reply(scenario):
    manager, robot, _ = scenario()
    request = step(manager, frame=True)
    step(manager, 20, replies=(reply(request, "Turn left 45 degrees"),))
    robot.state = replace(robot.state, x=0.12)
    step(manager)
    monitor = manager.session.monitor
    assert monitor.goal is None and monitor.feedback[-1].reason == "heading_drift_exceeded"
    step(manager, frame=True)
    assert monitor.stop_reason == "active_goal_failed"
    assert manager.session.navigation_rows[-1]["command"] == ZERO_COMMAND


def test_near_buffer_retires_old_goal_after_rejecting_replacement(scenario):
    manager, robot, scene = scenario(protect_active_motion=True)
    radius = manager.session.monitor.geom.inflation_radius_m
    scene.map = replace(scene.map, islands=((radius + 1.03, 0, 0.30, 12, 0),))
    first = step(manager, frame=True)
    step(manager, 20, replies=(reply(first, "Move forward 75 cm"),))
    monitor = manager.session.monitor
    original = monitor.goal
    robot.state = replace(robot.state, x=0.40, vx=0.35)
    second = step(manager, 200, frame=True)
    step(manager, 220, replies=(reply(second, "Move forward 75 cm"),))
    assert manager.events[-1]["reason"] == "inside_safety_buffer"
    assert monitor.goal == original
    third = step(manager, 400, frame=True)
    robot.state = replace(robot.state, x=0.8, vx=0.35)
    step(manager, 440)
    event = manager.events[-1]
    assert event["reason"] == "active_motion_near_buffer"
    assert event["previous"]["goal_id"] == original.goal_id
    assert event["cancelled_request"]["request_id"] == third.request_id
    assert event["safety_check"]["geometry_sha256"] == scene.map.geometry_hash()
    assert monitor.stop_requested_tick == 440 and monitor.stop_zero_tick == 441
    assert manager.session.navigation_rows[-1]["command"] == ZERO_COMMAND
    assert monitor.first_buffer_tick is None


def test_visual_parking_holds_target_until_measured_completion(scenario):
    target = TaskEndpoint(1.0, 0.0, 0.0)
    manager, robot, _ = scenario(endpoint=target)
    first = step(manager, frame=True)
    step(manager, 20, replies=(reply(first, "Move forward 75 cm"),))
    pending = step(manager, 200, frame=True)
    assert manager.step(220 * DT, parking_target=target,
                        replies=(reply(pending, "Move forward 75 cm"),)) is None
    monitor = manager.session.monitor
    assert monitor.goal.goal_id == "test/parking/220"
    assert manager.events[-1]["reason"] == "visual_parking_active"
    assert manager.pending is None
    robot.state = replace(robot.state, x=target.x_m)
    step(manager, 460)
    assert manager.finished
    assert monitor.stop_reason == "visual_parking_complete"
    assert monitor.task_state()["task_status"] == "succeeded"


@pytest.mark.parametrize("stop_reason", ["stop_requested", "voice_stop_input", "voice_input_invalid"])
def test_external_stop_cancels_reply_and_waits_for_measured_settling(scenario, stop_reason):
    manager, robot, _ = scenario()
    monitor = manager.session.monitor
    request = step(manager, frame=True)
    step(manager, 20, replies=(reply(request, "Move forward 75 cm"),))
    pending = step(manager, 200, frame=True)
    robot.state = replace(robot.state, vx=0.2)
    step(manager, 220, stop=True, stop_reason=stop_reason, frame=True,
         replies=(reply(pending, "Turn left 45 degrees"),))
    assert monitor.stop_requested_tick == 220 and monitor.stop_zero_tick == 221
    assert monitor.stop_reason == stop_reason
    assert manager.events[-1]["reason"] == "stop_latched"
    assert monitor.stop_confirmed_tick is None and manager.pending is None
    robot.state = replace(robot.state, vx=0)
    step(manager, 240 + STOP_TICKS - NAVIGATION_TICKS)
    assert monitor.stop_confirmed_tick == 240 + STOP_TICKS
    assert manager.finished
    assert all(row["command"] == ZERO_COMMAND for row in manager.session.navigation_rows
               if row["physics_tick"] >= 220)
    assert monitor.task_state()["task_status"] == "running"
