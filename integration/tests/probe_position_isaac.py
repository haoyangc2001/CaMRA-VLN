"""Exercise position, heading, and stop requests in Isaac."""

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

import numpy as np

import nav045_clean_simulation as simulation
import reproduce_navigation as baseline
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV, sha
from run_nav043_tiger12_pair_l40 import require_assigned_cuda

from ..actions import PoseSample, parse_action, target_from_action
from ..position_navigation import (
    HEADING_DRIFT_LIMIT_M,
    HEADING_RATE_TOLERANCE_RAD_S,
    HEADING_TOLERANCE_RAD,
    POSITION_RADIUS_M,
    STOP_TICKS,
    PositionSession,
    TaskEndpoint,
)


HORIZON_S = 20
DEADLINE_TICKS = 200 * HORIZON_S
ACTIONS = ("前进25厘米", "前进50厘米")
ORIGINAL_START = "common_budget"
CENTER_START = "center_start"
HEADING_ACTIONS = {
    f"heading_{angle}": (f"左转{angle}度", f"右转{angle}度")
    for angle in (15, 30, 45)
}
STOP_CASES = {
    "stop_requested": ("停止", False),
    "invalid_model_output": ("前进", False),
    "stale_input": ("前进50厘米", True),
    "timeout": (None, False),
}
STOP_REQUEST_TICK = 100
TIMEOUT_TICK = 110
ACCOUNTING_MODE = "task_accounting"
ACCOUNTING_ACTIONS = (*ACTIONS, "停止")
ACCOUNTING_ENDPOINT = TaskEndpoint(-6.25, 0.0, 0.0)


def run_stop_case(session, mode):
    monitor = session.monitor
    initial = monitor.submit_action(
        "前进75厘米", request_id="move", goal_id="position-1", sampled_monotonic_s=time.monotonic(),
    )
    assert initial.status == "accepted"
    while monitor.active[0] and monitor.tick < STOP_REQUEST_TICK:
        session.step()
    assert monitor.active[0] and monitor.goal is not None
    state = monitor.states[0]
    assert math.hypot(state.vx, state.vy) > 0.05
    text, stale = STOP_CASES[mode]
    if mode == "timeout":
        session.step()
        assert monitor.labels[0] == "timeout" and session.terminal_zero_tick == TIMEOUT_TICK
        return
    response = monitor.submit_action(
        text, request_id="interrupt", goal_id="stop-1",
        sampled_monotonic_s=time.monotonic(), stale=stale,
    )
    assert response.status == ("accepted" if mode == "stop_requested" else "rejected")
    while monitor.active[0] and monitor.goal is not None:
        session.step()
    assert monitor.stop_reason == mode
    assert monitor.stop_zero_tick == STOP_REQUEST_TICK + 1
    assert monitor.stop_confirmed_tick is not None
    assert monitor.feedback[-1].reason == "stop_settled"
    assert monitor.feedback[-1].settled_ticks == STOP_TICKS


def run_trial(low, spec, row, trial, prereg, net, method, mode, device, horizon,
              recorder_class, recompute):
    headings = mode in HEADING_ACTIONS
    stopping = mode in STOP_CASES
    accounting = mode == ACCOUNTING_MODE
    task_id = "NC-009" if accounting else ("NC-008" if stopping else ("NC-007" if headings else "NC-006"))
    start = spec.start
    if mode == CENTER_START or headings or stopping or accounting:
        start = (start[0], (spec.extent[2] + spec.extent[3]) / 2)
    reset = low.reset(start=start, yaw=row["scene"]["robot_spawn_yaw_rad"])
    for _ in range(50):
        low.policy_step([[0.0, 0.0, 0.0]])
    if device.startswith("cuda:"):
        gpu = {"physical_gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"]}
        persist(trial / "cuda.json", {"uuids": require_assigned_cuda(gpu)})
    offset = low.tick
    low.evidence.clear()
    context = E.build_rollout_ctx(method)
    recorder = recorder_class(DEADLINE_TICKS, 1, device=device, label=mode)
    session = PositionSession(
        low, net, recorder, spec, context["geom"], context["cm"],
        row["reference_nominal_J"], prereg, task_id=task_id,
        deadline_ticks=TIMEOUT_TICK if mode == "timeout" else DEADLINE_TICKS,
        endpoint=ACCOUNTING_ENDPOINT if accounting else None,
    )
    monitor = session.monitor
    goals = []
    try:
        if stopping:
            run_stop_case(session, mode)
        actions = ACCOUNTING_ACTIONS if accounting else HEADING_ACTIONS.get(mode, ACTIONS)
        for index, action in enumerate(() if stopping else actions, start=1):
            if not monitor.active[0]:
                break
            state = monitor.states[0]
            pose = PoseSample(monitor.tick, time.monotonic(), state.x, state.y, state.yaw)
            intent = parse_action(action, task_id=task_id, request_id=f"request-{index}")
            goal = target_from_action(intent, pose, goal_id=f"goal-{index}" if accounting else
                                      f"{'heading' if headings else 'position'}-{index}")
            if goal.kind == "heading":
                accepted = monitor.accept_heading(goal)
            elif goal.kind == "stop":
                accepted = monitor.accept_stop(goal)
            else:
                accepted = monitor.accept_position(goal)
            goals.append({"goal": asdict(goal), "pose": asdict(pose), "accepted": asdict(accepted)})
            if accepted.status != "accepted":
                break
            while monitor.active[0] and monitor.goal is not None:
                session.step()
            if monitor.feedback[-1].status != "completed":
                break
        if accounting and monitor.stop_confirmed_tick is not None:
            while monitor.active[0]:
                session.step()
    finally:
        energy = recorder.finish()
        with (trial / "energy.npz").open("xb") as stream:
            np.savez_compressed(stream, **{k: v for k, v in energy.items() if isinstance(v, np.ndarray)})
        persist(trial / "substeps.json", monitor.rows)
        persist(trial / "navigation.json", session.navigation_rows)
        persist(trial / "commands.json", low.evidence)
        persist(trial / "feedback.json", [asdict(event) for event in monitor.feedback])
        persist(trial / "goals.json", goals)
        audit = recompute(energy, 0)
        completed = [event for event in monitor.feedback if event.status == "completed"]
        persist(trial / "result.json", {
            "reset": reset, "start_xy_m": start, "warmup_ticks": offset, "map_id": spec.map_id,
            "physics_ticks": monitor.tick, "elapsed_s": monitor.tick / 200,
            "z0_J": monitor.budgets[0].z0_J, "spent_J": monitor.budgets[0].spent_J,
            "z_J_end": monitor.budgets[0].z_J, "energy_audit": audit,
            "terminal_label": monitor.labels[0], "safety_y": monitor.y[0],
            "completed_goals": [asdict(event) for event in completed],
            "stop_reason": monitor.stop_reason, "stop_requested_tick": monitor.stop_requested_tick,
            "stop_zero_tick": monitor.stop_zero_tick, "stop_confirmed_tick": monitor.stop_confirmed_tick,
            "terminal_zero_tick": session.terminal_zero_tick,
            "task_state": monitor.task_state(),
            "bridge_command_at_end": low.u.observation_manager.compute(
                update_history=False,
            )["policy"][:, 6:9].detach().cpu().tolist(),
        })
    assert not energy["problems"] and audit["steps_match"] and audit["rel_diff"] <= 1e-10
    assert low.tick - offset == recorder.k == monitor.tick == len(monitor.rows)
    assert math.isclose(monitor.budgets[0].spent_J, float(energy["total_j"][0]), abs_tol=1e-9)
    assert all(step["physics_tick"] == i for i, step in enumerate(monitor.rows, start=1))
    if stopping:
        return
    if accounting:
        assert [event.execution_seq for event in completed] == [1, 2, 3]
        assert monitor.labels[0] in ("task_completed", "timeout")
        return
    if not headings:
        assert math.isclose(goals[0]["accepted"]["distance_m"], 0.25, abs_tol=1e-12)
    for event in completed:
        step = monitor.rows[event.sim_tick - 1]
        assert step["goal_id"] == event.goal_id
        if headings:
            assert abs(event.angle_error_rad) <= HEADING_TOLERANCE_RAD
            assert abs(event.yaw_rate_rad_s) <= HEADING_RATE_TOLERANCE_RAD_S
            assert event.max_drift_m <= HEADING_DRIFT_LIMIT_M
        else:
            assert step["events"]["goal_reached"] and event.distance_m <= POSITION_RADIUS_M
    if len(goals) == len(completed) == 2:
        assert 0 < completed[0].sim_tick <= goals[1]["pose"]["pose_tick"] < completed[1].sim_tick
        assert monitor.active[0], "completing a position segment must leave the session open"


def main(out, *, compare_starts, device, headings=False, stops=False, accounting=False):
    lock, prereg, row, nets = baseline.context(baseline.bundle(), nets=True)
    assert row["map_id"] == "l1_empty-s5001"
    assert os.environ["UNITREE_MODEL_DIR"] == lock["asset_root"]
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES")
    modes = (ORIGINAL_START, CENTER_START) if compare_starts else (ORIGINAL_START,)
    spec = row["spec"]
    starts = {ORIGINAL_START: spec["start"]}
    if compare_starts:
        starts[CENTER_START] = [spec["start"][0], (spec["extent"][2] + spec["extent"][3]) / 2]
    if headings:
        modes = tuple(HEADING_ACTIONS)
        starts = {mode: [spec["start"][0], (spec["extent"][2] + spec["extent"][3]) / 2]
                  for mode in modes}
    if stops:
        modes = tuple(STOP_CASES)
        starts = {mode: [spec["start"][0], (spec["extent"][2] + spec["extent"][3]) / 2]
                  for mode in modes}
    if accounting:
        modes = (ACCOUNTING_MODE,)
        starts = {ACCOUNTING_MODE: [spec["start"][0], 0.0]}
    actions = HEADING_ACTIONS if headings else ACTIONS
    if stops:
        actions = STOP_CASES
    if accounting:
        actions = ACCOUNTING_ACTIONS
    persist(out / "STARTED.json", {
        "host": socket.getfqdn(), "tmux": os.environ["TMUX_PANE"], "cwd": str(Path.cwd()),
        "python": sys.executable, "device": device, "gpu_uuid": gpu_uuid,
        "map": row, "actions": actions,
        "task_endpoint": asdict(ACCOUNTING_ENDPOINT) if accounting else None,
        "stop_request_tick": STOP_REQUEST_TICK if stops else None,
        "timeout_case_tick": TIMEOUT_TICK if stops else None,
        "candidate": next(model for model in lock["models"] if model["variant"] == "full"),
        "bundle_sha256": sha(baseline.BUNDLE), "deadline_ticks": DEADLINE_TICKS,
        "starts_xy_m": starts, "position_radius_m": POSITION_RADIUS_M,
        "locomotion": bind_local_locomotion(NAV),
    })

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device=device, multi_gpu=False,
                           kit_args=f"--portable-root {out}/kit").app

    def work():
        profile = {"binding": {"controller": lock["controller"]}}
        with (patch.object(simulation, "METHODS", ("full",)),
              patch.object(simulation, "MODES", modes),
              patch.object(simulation, "run_trial", run_trial)):
            return simulation.simulate(row, out, profile, prereg, nets, device, HORIZON_S)

    return guarded_application(out, factory, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-starts", action="store_true")
    modes.add_argument("--headings", action="store_true")
    modes.add_argument("--stops", action="store_true")
    modes.add_argument("--accounting", action="store_true")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    sys.exit(main(args.output.resolve(), compare_starts=args.compare_starts,
                  device=args.device, headings=args.headings, stops=args.stops,
                  accounting=args.accounting))
