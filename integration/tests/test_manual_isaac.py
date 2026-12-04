"""Verify manual configuration and target admission without launching Isaac."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from camra_navigation.maps.feasibility import build_free_space
from camra_navigation.maps.generator import MapSpec
from nav067_sources import E

from NaVILA_CaMRA.integration.actions import parse_action
from NaVILA_CaMRA.integration.manual_isaac import load_config, main, position_rejection, run_actions
from NaVILA_CaMRA.integration.position_navigation import PositionFeedback


CONFIG = Path(__file__).resolve().parents[1] / "configs/manual_isaac_corridor_v1.json"


@pytest.mark.parametrize(("actions", "reason"), [
    (None, "missing_config"),
    (["Move forward 25 degrees", "Stop"], "invalid_unit"),
    (["Move forward", "Stop"], "missing_parameter"),
    ([{"position_xy_m": [0, True]}, "Stop"], "invalid_goal"),
    ([{"position_xy_m": [0, float("inf")]}, "Stop"], "invalid_goal"),
    (["Move forward 25 cm"], "invalid_config"),
    (["Stop", "Stop"], "invalid_config"),
])
def test_manual_entry_rejects_bad_config_before_isaac(tmp_path, actions, reason):
    path = tmp_path / "config.json"
    if actions is not None:
        payload = json.loads(CONFIG.read_text(encoding="utf-8"))
        payload["actions"] = actions
        path.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "trial"
    assert main(path, out, "cpu") == 2
    report = json.loads((out / "REJECTED.json").read_text(encoding="utf-8"))
    assert (report["status"], report["reason"]) == ("rejected", reason)
    assert {entry.name for entry in out.iterdir()} == {"REQUEST.json", "REJECTED.json"}


@pytest.fixture(scope="module")
def open_map():
    spec = MapSpec("test", "L1_empty", 0, (-10, 10, -8, 8), (-5, 0), 0.0,
                   (5, 0), (), "test")
    return spec, E.build_rollout_ctx("full")["geom"]


@pytest.mark.parametrize(("blocked", "target", "reason"), [
    (False, (10.1, 0), "out_of_bounds"),
    (False, (9.99, 0), "inside_safety_buffer"),
    (True, (0, 0), "inside_obstacle"),
    (True, (5, 0), "no_connected_path"),
    (False, (-4.75, 0), None),
])
def test_manual_static_geometry_rejection(open_map, blocked, target, reason):
    spec, geom = open_map
    if blocked:
        spec = replace(spec, islands=((0, 0, 0.2, 16, 0),))
    assert position_rejection(spec.start, target, spec, geom, build_free_space(spec, geom)) == reason


def test_out_of_bounds_candidate_skips_motion_and_runs_stop(open_map):
    spec, geom = open_map
    monitor = SimpleNamespace(
        tick=20, states=[SimpleNamespace(x=9.5, y=0.0, yaw=0.0)],
        active=[True], goal=None, labels=[None], feedback=[],
        accept_position=Mock(), accept_heading=Mock(),
    )

    def accept_stop(goal):
        monitor.goal = goal
        return PositionFeedback("test", goal.request_id, goal.goal_id, 20, "accepted", "stop_requested")

    def finish_stop():
        goal = monitor.goal
        monitor.feedback.append(
            PositionFeedback("test", goal.request_id, goal.goal_id, 120, "completed", "stop_settled")
        )
        monitor.goal = None

    monitor.accept_stop = Mock(side_effect=accept_stop)
    session = SimpleNamespace(monitor=monitor, step=Mock(side_effect=finish_stop))
    actions = [parse_action(text, task_id="test", request_id=request_id)
               for text, request_id in [
                   ("Move forward 75 cm", "move"), ("Turn left 30 degrees", "turn"), ("Stop", "stop"),
               ]]
    receipts = []
    status = run_actions(session, actions, spec, geom, build_free_space(spec, geom), receipts)
    assert status == ("rejected", "out_of_bounds")
    assert len(receipts) == 2
    receipt = receipts[0]
    assert (receipt["status"], receipt["reason"]) == status
    assert receipt["goal"]["x_m"] == 10.25
    assert receipt["goal"]["pose_tick"] == 20
    monitor.accept_position.assert_not_called()
    monitor.accept_heading.assert_not_called()
    assert receipts[1]["outcome"]["reason"] == "stop_settled"
    assert monitor.accept_stop.call_args.args[0].kind == "stop"
    session.step.assert_called_once()


def test_nc013_map_position_config_keeps_registered_coordinates():
    config = load_config(CONFIG.with_name("manual_isaac_nc013_detour_v1.json"))
    assert config.actions[0].position_xy_m == (7.0, 0.12236539520717338)
    assert config.actions[1].action == "stop"
