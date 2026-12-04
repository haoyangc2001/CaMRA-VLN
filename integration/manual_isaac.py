"""Run one configured sequence of local actions in the frozen Isaac scene."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from nav067_runtime import persist

from .actions import ActionIntent, ActionRejection, LocalGoal, PoseSample, parse_action, target_from_action
from .candidate_safety import point_rejection


@dataclass(frozen=True)
class MapPositionRequest:
    request_id: str
    position_xy_m: tuple[float, float]
    yaw_rad: float | None = None


@dataclass(frozen=True)
class ManualConfig:
    task_id: str
    map_id: str
    geometry_sha256: str
    start_xy_m: tuple[float, float]
    deadline_s: int
    actions: tuple[ActionIntent | MapPositionRequest, ...]
    finish_position: bool = False
    start_yaw_rad: float | None = None


def finite_pair(value):
    try:
        return isinstance(value, list) and len(value) == 2 and all(
            type(coordinate) in (int, float) and math.isfinite(coordinate) for coordinate in value
        )
    except OverflowError:
        return False


def load_config(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ActionRejection("missing_config", str(path)) from exc
    except (OSError, ValueError) as exc:
        raise ActionRejection("invalid_config", str(exc)) from exc
    fields = {"schema", "task_id", "map_id", "geometry_sha256", "start_xy_m", "deadline_s", "actions"}
    if (not isinstance(data, dict) or set(data) - {"finish_position", "start_yaw_rad"} != fields
            or data["schema"] != "manual-isaac-v1"):
        raise ActionRejection("invalid_config", f"manual-isaac-v1 requires {', '.join(sorted(fields))}")
    for field in ("task_id", "map_id", "geometry_sha256"):
        if not isinstance(data[field], str) or not data[field].strip():
            raise ActionRejection("invalid_config", f"{field} must be a nonempty string")
    start = data["start_xy_m"]
    if not finite_pair(start):
        raise ActionRejection("invalid_config", "start_xy_m must contain two finite coordinates")
    start_yaw = data.get("start_yaw_rad")
    if start_yaw is not None and not finite_pair([start_yaw, 0]):
        raise ActionRejection("invalid_config", "start_yaw_rad must be finite")
    deadline = data["deadline_s"]
    if type(deadline) is not int or deadline <= 0:
        raise ActionRejection("invalid_config", "deadline_s must be a positive integer")
    if not isinstance(data["actions"], list) or not data["actions"]:
        raise ActionRejection("invalid_config", "actions must be a nonempty list")
    actions = []
    for index, raw in enumerate(data["actions"], start=1):
        request_id = f"request-{index}"
        if isinstance(raw, dict):
            if set(raw) - {"yaw_rad"} != {"position_xy_m"} or not finite_pair(raw["position_xy_m"]):
                raise ActionRejection("invalid_goal", f"actions[{index - 1}]: expected two finite map coordinates")
            yaw = raw.get("yaw_rad")
            if yaw is not None and (data.get("finish_position") is not True or not finite_pair([yaw, 0])):
                raise ActionRejection("invalid_goal", "a finite terminal yaw requires finish_position")
            actions.append(MapPositionRequest(request_id, tuple(raw["position_xy_m"]), yaw))
            continue
        try:
            actions.append(parse_action(raw, task_id=data["task_id"], request_id=request_id))
        except ActionRejection as exc:
            raise ActionRejection(exc.reason, f"actions[{index - 1}]: {exc}") from exc
    stops = [i for i, item in enumerate(actions) if isinstance(item, ActionIntent) and item.action == "stop"]
    if stops != [len(actions) - 1]:
        raise ActionRejection("invalid_config", "the sequence must end with its only stop")
    finish_position = data.get("finish_position", False)
    if type(finish_position) is not bool:
        raise ActionRejection("invalid_config", "finish_position must be a boolean")
    if finish_position and (len(actions) != 2 or not isinstance(actions[0], MapPositionRequest)):
        raise ActionRejection("invalid_config", "finish_position requires one map position followed by Stop")
    return ManualConfig(data["task_id"], data["map_id"], data["geometry_sha256"], tuple(start),
                        deadline, tuple(actions), finish_position, start_yaw)


def position_rejection(start, target, spec, geometry, free_space):
    from camra_navigation.maps.feasibility import grid_path

    reason = point_rejection(target, spec, geometry)
    if reason is None and grid_path(free_space, start, target) is None:
        return "no_connected_path"
    return reason


def run_actions(session, actions, spec, geometry, free_space, receipts, *, capture=None):
    monitor = session.monitor
    accept = {"position": monitor.accept_position, "heading": monitor.accept_heading,
              "stop": monitor.accept_stop}
    rejection = None
    for index, action in enumerate(actions, start=1):
        if rejection is not None and index < len(actions):
            continue
        state = monitor.states[0]
        pose = PoseSample(monitor.tick, time.monotonic(), state.x, state.y, state.yaw)
        goal_id = f"goal-{index}"
        if isinstance(action, MapPositionRequest):
            goal = LocalGoal(goal_id, action.request_id, pose.pose_tick, "position",
                             x_m=action.position_xy_m[0], y_m=action.position_xy_m[1], yaw_rad=action.yaw_rad)
        else:
            goal = target_from_action(action, pose, goal_id=goal_id)
        receipt = {"action": asdict(action), "pose": asdict(pose), "goal": asdict(goal)}
        receipts.append(receipt)
        try:
            if goal.kind == "position":
                reason = position_rejection((pose.x_m, pose.y_m), (goal.x_m, goal.y_m),
                                            spec, geometry, free_space)
                if reason is not None:
                    raise ActionRejection(reason, "static map rejected the local position target")
            event = accept[goal.kind](goal)
        except ActionRejection as exc:
            receipt.update(status="rejected", reason=exc.reason, detail=str(exc))
            if goal.kind == "stop":
                return "rejected", exc.reason
            rejection = ("rejected", exc.reason)
            continue
        receipt.update(status=event.status, reason=event.reason)
        if event.status != "accepted":
            if goal.kind == "stop":
                return event.status, event.reason
            rejection = (event.status, event.reason)
            continue
        while monitor.active[0] and monitor.goal is not None:
            session.step()
            if capture is not None:
                capture(monitor)
        event = monitor.feedback[-1]
        receipt["outcome"] = asdict(event)
        if event.status != "completed":
            return event.status, event.reason
        if monitor.labels[0] is not None:
            return monitor.task_state()["task_status"], monitor.labels[0]
    return rejection or ("completed", "sequence_completed")


def run_trial(config, context, low, spec, row, trial, prereg, net, method, mode, device,
              horizon, recorder_class, recompute, *, camera=False, choose_budget=None):
    import numpy as np
    from camra_navigation.frames import wrap_angle
    from camra_navigation.maps.feasibility import build_free_space

    from .position_navigation import HEADING_TOLERANCE_RAD, POSITION_RADIUS_M, PositionSession, ZERO_COMMAND
    from .rgb_camera import IsaacRGB

    geometry = context["geom"]
    free_space = build_free_space(spec, geometry)
    yaw = config.start_yaw_rad
    reset = low.reset(start=config.start_xy_m, yaw=row["scene"]["robot_spawn_yaw_rad"] if yaw is None else yaw)
    for _ in range(50):
        low.policy_step(ZERO_COMMAND)
    warmup_ticks = low.tick
    low.evidence.clear()
    initial = low.states()[0]
    persist(trial / "reset.json", {"task_reset": reset, "warmup_ticks": warmup_ticks,
                                 "pose_after_warmup": vars(initial)})
    budget = row["reference_nominal_J"] if choose_budget is None else choose_budget(initial)
    deadline_ticks = horizon * 200
    recorder = recorder_class(deadline_ticks, 1, device=device, label=mode)
    session = PositionSession(
        low, net, recorder, spec, geometry, context["cm"], budget, prereg,
        task_id=config.task_id, deadline_ticks=deadline_ticks, finish_position=config.finish_position,
    )
    monitor = session.monitor
    rgb = IsaacRGB(low, trial) if camera else None
    receipts = []
    final_position_error = None
    final_heading_error = None
    begin = time.monotonic()
    try:
        if rgb is not None:
            rgb.capture(monitor)
        status, reason = run_actions(
            session, config.actions, spec, geometry, free_space, receipts,
            capture=rgb.capture if rgb is not None else None,
        )
        if config.finish_position:
            state = monitor.states[0]
            final_position_error = math.dist((state.x, state.y), config.actions[0].position_xy_m)
            if status == "completed" and final_position_error > POSITION_RADIUS_M:
                status, reason = "failed", "stop_outside_position_tolerance"
            target_yaw = config.actions[0].yaw_rad
            if target_yaw is not None:
                final_heading_error = abs(wrap_angle(state.yaw - target_yaw))
                if status == "completed" and final_heading_error > HEADING_TOLERANCE_RAD:
                    status, reason = "failed", "stop_outside_heading_tolerance"
    finally:
        elapsed_wall_s = time.monotonic() - begin
        low.env.bridge.zero_command()
        if rgb is not None:
            persist(trial / "frames.json", rgb.records)
        persist(trial / "goals.json", receipts)
        persist(trial / "feedback.json", [asdict(event) for event in monitor.feedback])
        persist(trial / "navigation.json", session.navigation_rows)
        persist(trial / "substeps.json", monitor.rows)
        persist(trial / "commands.json", low.evidence)
        energy = recorder.finish()
        with (trial / "energy.npz").open("xb") as stream:
            np.savez_compressed(stream, **{k: v for k, v in energy.items() if isinstance(v, np.ndarray)})
    audit = recompute(energy, 0)
    bridge = low.u.observation_manager.compute(update_history=False)["policy"][:, 6:9]
    command = bridge.detach().cpu().tolist()
    persist(trial / "result.json", {
        "status": status, "reason": reason, "physics_ticks": monitor.tick,
        "adapter_ticks": low.tick, "planned_actions": len(config.actions),
        "attempted_actions": len(receipts), "task_state": monitor.task_state(),
        "elapsed_wall_s": elapsed_wall_s,
        "stop_zero_tick": monitor.stop_zero_tick, "stop_confirmed_tick": monitor.stop_confirmed_tick,
        "bridge_command_at_end": command, "energy_audit": audit, "recorder_problems": energy["problems"],
        **({"final_position_error_m": final_position_error} if config.finish_position else {}),
        **({"final_heading_error_rad": final_heading_error} if final_heading_error is not None else {}),
    })
    if (energy["problems"] or not audit["steps_match"] or audit["rel_diff"] > 1e-10
            or monitor.tick != low.tick - warmup_ticks or monitor.tick != recorder.k
            or command != [[0.0, 0.0, 0.0]]):
        raise RuntimeError("manual episode clock, energy or command readback mismatch")
    return status


def main(config_path, out, device, *, camera=False, camera_landmarks=False):
    return run_isaac(config_path, out, device, load_config, run_trial,
                     camera=camera, camera_landmarks=camera_landmarks)


def run_isaac(config_path, out, device, load_run_config, run_episode, *,
              camera=False, camera_landmarks=False, mode="manual", configure_scene=None):
    out.mkdir()
    persist(out / "REQUEST.json", {
        "config": str(config_path), "host": socket.getfqdn(), "tmux_pane": os.environ.get("TMUX_PANE"),
        "cwd": str(Path.cwd()), "python": sys.executable, "argv": sys.argv, "device": device,
        "camera": camera, "camera_landmarks": camera_landmarks,
    })

    def reject(error):
        persist(out / "REJECTED.json",
                {"status": "rejected", "reason": error.reason, "detail": str(error)})
        print(f"{error.reason}: {error}", file=sys.stderr, flush=True)
        return 2

    try:
        config = load_run_config(config_path)
    except ActionRejection as error:
        return reject(error)

    from camra_navigation.maps.generator import MapSpec
    import nav045_clean_simulation as simulation
    from nav067_runtime import bind_local_locomotion, guarded_application
    from nav067_sources import E, NAV, sha
    import reproduce_navigation as baseline

    lock, prereg, _, nets = baseline.context(baseline.bundle(), nets=True)
    row = next((item for item in lock["maps"] if item["map_id"] == config.map_id), None)
    if row is None or row["geometry_hash"] != config.geometry_sha256:
        return reject(ActionRejection("unknown_map", "map ID and hash must match the frozen lock"))
    spec = MapSpec.from_dict(row["spec"])
    context = E.build_rollout_ctx("full")
    reason = point_rejection(config.start_xy_m, spec, context["geom"])
    if reason is not None:
        return reject(ActionRejection(reason, "start_xy_m is outside safe map geometry"))
    if os.environ.get("UNITREE_MODEL_DIR") != lock["asset_root"]:
        raise ValueError("UNITREE_MODEL_DIR differs from the frozen asset root")
    persist(out / "STARTED.json", {
        "config": asdict(config), "map": row, "bundle_sha256": sha(baseline.BUNDLE),
        "config_sha256": sha(config_path), "rates_hz": [10, 50, 200],
        "controller": lock["controller"], "candidate": next(
            model for model in lock["models"] if model["variant"] == "full"
        ),
        "locomotion": bind_local_locomotion(NAV),
    })

    def factory():
        from isaaclab.app import AppLauncher

        return AppLauncher(headless=True, device=device, multi_gpu=False, enable_cameras=camera,
                           kit_args=f"--portable-root {out}/kit").app

    def work():
        profile = {"binding": {"controller": lock["controller"]}}
        episode_status = None

        def episode(*args):
            nonlocal episode_status
            episode_status = run_episode(config, context, *args, camera=camera)

        camera_patch = nullcontext()
        if camera:
            from unitree_rl_lab.utils import parser_cfg
            from .rgb_camera import attach_camera

            parse_env = parser_cfg.parse_env_cfg

            def parse_with_camera(*args, **kwargs):
                cfg = parse_env(*args, **kwargs)
                if configure_scene is None:
                    attach_camera(cfg, landmarks=camera_landmarks)
                else:
                    configure_scene(cfg, config, spec)
                return cfg

            camera_patch = patch.object(parser_cfg, "parse_env_cfg", parse_with_camera)

        with (camera_patch, patch.object(simulation, "METHODS", ("full",)),
              patch.object(simulation, "MODES", (mode,)),
              patch.object(simulation, "run_trial", episode)):
            simulation.simulate(row, out, profile, prereg, nets, device, config.deadline_s)
        return 0 if episode_status == "completed" else 1

    return guarded_application(out, factory, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="manual-isaac-v1 JSON file")
    parser.add_argument("output", type=Path, help="new directory for this one episode")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--camera", action="store_true", help="sample RGB during execution")
    parser.add_argument("--camera-landmarks", action="store_true", help="add visual-only camera markers")
    args = parser.parse_args()
    if args.camera_landmarks and not args.camera:
        parser.error("--camera-landmarks requires --camera")
    sys.exit(main(args.config.resolve(), args.output.resolve(), args.device,
                  camera=args.camera, camera_landmarks=args.camera_landmarks))
