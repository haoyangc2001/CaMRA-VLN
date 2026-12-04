"""Run one live RGB and language navigation episode in Isaac."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from camra_navigation.envs.physical_v2 import DT, SubstepNavigation
from camra_navigation.frames import wrap_angle
from camra_navigation.maps.scene_adapter import map_center
from nav067_runtime import persist

from .actions import ActionRejection
from .budget_search import choose_local_budget
from .goal_manager import GoalManager, GoalTiming, SemanticReply
from .isaac_obstacles import move_box, read_scene_map
from .manual_isaac import finite_pair, run_isaac
from .navila_worker import publish
from .position_navigation import (
    HEADING_TOLERANCE_RAD, NAVIGATION_TICKS, POSITION_RADIUS_M, PositionSession, TaskEndpoint, ZERO_COMMAND,
)
from .rgb_camera import IsaacRGB, WINDOW_SIZE, attach_camera
from .speech import (
    MODEL_ID as SPEECH_MODEL_ID, MODEL_REVISION as SPEECH_MODEL_REVISION,
    WhisperTranscriber, matches_red_marker_parking,
)
from .visual_parking import VisualParking, blue_barrier_endpoint, red_marker_endpoint


BARRIER_NAME = "semantic_barrier"
BARRIER_SIZE = (0.2, 7.6, 0.5)


@dataclass(frozen=True)
class Barrier:
    insert_tick: int
    center_xy_m: tuple[float, float]


@dataclass(frozen=True)
class SemanticConfig:
    task_id: str
    map_id: str
    geometry_sha256: str
    start_xy_m: tuple[float, float]
    deadline_s: int
    endpoint: TaskEndpoint
    instruction: str
    start_yaw_rad: float | None = None
    red_marker_xyz_m: tuple[float, float, float] | None = None
    barrier: Barrier | None = None
    visual_parking: bool = False
    barrier_setback_m: float | None = None


def load_config(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ActionRejection("missing_config", str(path)) from error
    except (OSError, ValueError) as error:
        raise ActionRejection("invalid_config", str(error)) from error
    text_fields = ("task_id", "map_id", "geometry_sha256", "instruction")
    fields = {"schema", *text_fields, "start_xy_m", "deadline_s", "endpoint"}
    optional = {"start_yaw_rad", "red_marker_xyz_m", "barrier", "visual_parking", "barrier_setback_m"}
    if (not isinstance(data, dict) or set(data) - optional != fields or data["schema"] != "semantic-isaac-v1"
            or any(not isinstance(data[key], str) or not data[key].strip() for key in text_fields)
            or "<image>" in data["instruction"]):
        raise ActionRejection("invalid_config", "invalid semantic-isaac-v1 fields")
    start = data["start_xy_m"]
    endpoint = data["endpoint"]
    if (not finite_pair(start) or not isinstance(endpoint, dict)
            or set(endpoint) != {"x_m", "y_m", "yaw_rad"}
            or not finite_pair([endpoint["x_m"], endpoint["y_m"]])
            or not finite_pair([endpoint["yaw_rad"], 0])):
        raise ActionRejection("invalid_config", "invalid start or endpoint pose")
    deadline = data["deadline_s"]
    if type(deadline) is not int or deadline <= 0:
        raise ActionRejection("invalid_config", "deadline_s must be a positive integer")
    yaw = data.get("start_yaw_rad")
    marker = data.get("red_marker_xyz_m")
    if (yaw is not None and not finite_pair([yaw, 0])) or (
        marker is not None and (not isinstance(marker, list) or len(marker) != 3
                                or not finite_pair(marker[:2]) or not finite_pair([marker[2], 0]))
    ):
        raise ActionRejection("invalid_config", "invalid start yaw or marker position")
    barrier = data.get("barrier")
    if barrier is not None:
        if (not isinstance(barrier, dict) or set(barrier) != {"insert_tick", "center_xy_m"}
                or type(barrier["insert_tick"]) is not int
                or not 0 < barrier["insert_tick"] < round(deadline / DT)
                or barrier["insert_tick"] % NAVIGATION_TICKS or not finite_pair(barrier["center_xy_m"])):
            raise ActionRejection("invalid_config", "barrier insertion must use a navigation boundary")
        barrier = Barrier(barrier["insert_tick"], tuple(barrier["center_xy_m"]))
    visual_parking = data.get("visual_parking", False)
    if type(visual_parking) is not bool or (visual_parking and (marker is None or barrier is not None)):
        raise ActionRejection("invalid_config", "visual parking requires an unobstructed red-marker corridor")
    setback = data.get("barrier_setback_m")
    if "barrier_setback_m" in data and (
        barrier is None or not finite_pair([setback, 0]) or setback <= 0
    ):
        raise ActionRejection("invalid_config", "barrier setback requires a barrier and a positive distance")
    return SemanticConfig(*(data[key] for key in text_fields[:3]), tuple(start), deadline,
                          TaskEndpoint(**endpoint), data["instruction"], yaw,
                          tuple(marker) if marker is not None else None, barrier, visual_parking, setback)


def configure_scene(cfg, config, spec):
    center_x, center_y = map_center(spec)
    marker_world = None
    if config.red_marker_xyz_m is not None:
        x, y, z = config.red_marker_xyz_m
        marker_world = (x - center_x, y - center_y, z)
    attach_camera(cfg, landmarks=True, red_marker_world_xyz=marker_world,
                  depth=config.visual_parking or config.barrier_setback_m is not None)
    if config.barrier is not None:
        from isaaclab import sim as sim_utils
        from isaaclab.assets import RigidObjectCfg

        setattr(cfg.scene, BARRIER_NAME, RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + BARRIER_NAME,
            spawn=sim_utils.CuboidCfg(
                size=BARRIER_SIZE,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.15, 0.55)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.0, spec.extent[3] + BARRIER_SIZE[1], BARRIER_SIZE[2] / 2)),
        ))


class InferenceProcess:
    def __init__(self, directory, python, weights, gpu, *, lora=None):
        self.directory = directory
        devices = tuple(item.strip() for item in gpu.split(","))
        if not all(devices) or len(set(devices)) != len(devices):
            raise ValueError("NaVILA GPU identifiers must be nonempty and distinct")
        self.command = [str(python), "-B", "-u", "-m", "NaVILA_CaMRA.integration.navila_worker",
                        str(weights), str(directory), "--gpu-count", str(len(devices))]
        if lora is not None:
            self.command.extend(("--lora", str(lora)))
        repo = Path(__file__).resolve().parents[2]
        system = repo / "NaVILA_CaMRA"
        self.cwd = repo
        self.env = os.environ | {
            "PYTHONPATH": os.pathsep.join(map(str, (system / "NaVILA", system / "CaMRA/navigation/src"))),
            "CUDA_VISIBLE_DEVICES": ",".join(devices), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
        }
        self.process = None
        self.sent = self.received = 0

    @property
    def idle(self):
        return self.sent == self.received

    def __enter__(self):
        self.directory.mkdir()
        persist(self.directory / "launch.json", {"command": self.command, "cwd": str(self.cwd),
                                                "gpu": self.env["CUDA_VISIBLE_DEVICES"]})
        try:
            with (self.directory / "worker.log").open("xb") as log:
                self.process = subprocess.Popen(
                    self.command, cwd=self.cwd, env=self.env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
            deadline = time.monotonic() + 180
            while not (self.directory / "ready.json").is_file():
                self.check_running()
                if time.monotonic() >= deadline:
                    raise TimeoutError("NaVILA model startup exceeded 180 wall-clock seconds")
                time.sleep(0.05)
        except BaseException:
            self.close()
            raise
        return self

    def check_running(self):
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"NaVILA worker exited with status {code}; see inference/worker.log")

    def submit(self, request, frames):
        if not self.idle:
            raise RuntimeError("a NaVILA request is already in flight")
        sequence = self.sent + 1
        manifest = self.directory / f"{sequence:04d}-frames.json"
        publish(manifest, [row | {"path": f"../{row['path']}"} for row in frames[-WINDOW_SIZE:]])
        publish(self.directory / f"{sequence:04d}-request.json",
                {"request": asdict(request), "manifest": str(manifest)})
        self.sent = sequence

    def poll(self):
        self.check_running()
        if self.idle:
            return ()
        path = self.directory / f"{self.received + 1:04d}-reply.json"
        if not path.is_file():
            return ()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.received += 1
        return (SemanticReply(
            payload["task_id"], payload["request_id"], payload["frame_id"],
            payload["reply"]["raw_text"], payload["inference"]["finished_monotonic_s"],
        ),)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __exit__(self, *_error):
        self.close()


def run_trial(config, context, low, spec, row, trial, prereg, net, method, mode, device,
              horizon, recorder_class, recompute, *, camera, python, weights, gpu, timing,
              budget_policy="fixed", speech_weights=None, voice_instruction=None, voice_stop=None,
              voice_navigation_vocabulary=False):
    transcribe = WhisperTranscriber(speech_weights) if speech_weights else None
    with InferenceProcess(trial / "inference", python, weights, gpu) as worker:
        return run_episode(config, context, low, spec, row, trial, prereg, net, mode, device,
                           horizon, recorder_class, recompute, worker, timing, budget_policy=budget_policy,
                           transcribe=transcribe, voice_instruction=voice_instruction, voice_stop=voice_stop,
                           voice_navigation_vocabulary=voice_navigation_vocabulary)


def select_task_budget(policy, net, spec, context, initial, endpoint, reference_J, prereg):
    if policy == "fixed":
        return {"method": "fixed", "budget_J": reference_J, "reason": "registered_fixed_arm"}

    import torch

    target = replace(spec, goal=(endpoint.x_m, endpoint.y_m))

    def query(budget):
        monitor = SubstepNavigation(target, context["geom"], context["cm"], [initial], [budget], prereg)
        obs = torch.as_tensor(np.asarray(monitor.observation(0), dtype=np.float32)[None, :])
        with torch.no_grad():
            return tuple(value.item() for value in net.values(obs))

    return choose_local_budget(query, reference_J, fixed_budget_J=reference_J)


def run_episode(config, context, low, spec, row, trial, prereg, net, mode, device,
                horizon, recorder_class, recompute, worker, timing, *, budget_policy="fixed",
                transcribe=None, voice_instruction=None, voice_stop=None, voice_navigation_vocabulary=False):
    yaw = config.start_yaw_rad
    reset = low.reset(start=config.start_xy_m, yaw=row["scene"]["robot_spawn_yaw_rad"] if yaw is None else yaw)
    for _ in range(50):
        low.policy_step(ZERO_COMMAND)
    warmup_ticks = low.tick
    low.evidence.clear()
    initial = low.states()[0]
    persist(trial / "reset.json", {"task_reset": reset, "warmup_ticks": warmup_ticks,
                                 "pose_after_warmup": asdict(initial)})
    decision = select_task_budget(budget_policy, net, spec, context, initial, config.endpoint,
                                  row["reference_nominal_J"], prereg)
    persist(trial / "budget_decision.json", {"policy": budget_policy, **decision})
    deadline_ticks = round(horizon / DT)
    recorder = recorder_class(deadline_ticks, 1, device=device, label=mode)
    session = PositionSession(
        low, net, recorder, spec, context["geom"], context["cm"], decision["budget_J"], prereg,
        task_id=config.task_id, deadline_ticks=deadline_ticks, endpoint=config.endpoint,
        read_scene_map=partial(read_scene_map, low, spec, (BARRIER_NAME,)) if config.barrier else None,
    )
    monitor = session.monitor
    instruction = config.instruction
    speech_events = []
    initial_stop = None
    if voice_instruction is not None:
        check_parking_instruction = config.visual_parking and matches_red_marker_parking(config.instruction)
        navigation_vocabulary = voice_navigation_vocabulary or check_parking_instruction
        initial_transcript = transcribe(voice_instruction, navigation_vocabulary=navigation_vocabulary)
        if (check_parking_instruction and not initial_transcript.reason and not initial_transcript.is_stop
                and not matches_red_marker_parking(initial_transcript.text)):
            initial_transcript = replace(initial_transcript, reason="unclear_red_marker_parking")
        speech_events.append({"source": "instruction", "tick": 0,
                              "navigation_vocabulary": navigation_vocabulary, **asdict(initial_transcript)})
        if initial_transcript.reason:
            initial_stop = "voice_input_invalid"
        elif initial_transcript.is_stop:
            initial_stop = "voice_stop_requested"
        else:
            instruction = initial_transcript.text
    manager = GoalManager(session, instruction, timing=timing, protect_active_motion=True)
    rgb = IsaacRGB(low, trial)
    estimate_endpoint = red_marker_endpoint if config.visual_parking else None
    if config.barrier_setback_m is not None:
        estimate_endpoint = partial(blue_barrier_endpoint, setback_m=config.barrier_setback_m,
                                    center_y_m=map_center(spec)[1])
    parking = VisualParking() if estimate_endpoint is not None else None
    parking_records = []
    begin = time.monotonic()

    def dispatch(request):
        worker.submit(request, rgb.records)

    stop_record = None
    try:
        while not manager.finished:
            cycle_start = time.monotonic()
            if config.barrier and monitor.tick == config.barrier.insert_tick:
                actual = move_box(low, BARRIER_NAME, config.barrier.center_xy_m)
                session.sync_scene_geometry()
                persist(trial / "barrier.json", {
                    "physics_tick": monitor.tick, "adapter_tick": low.tick,
                    "physics_pose_xyzw": actual, "geometry_sha256": monitor.map_spec.geometry_hash(),
                    "islands": monitor.map_spec.islands, "size_xyz_m": BARRIER_SIZE,
                    "robot_pose": asdict(monitor.states[0]),
                })
            depth = rgb.capture(monitor)
            frame = rgb.history.frames[-1]
            parking_target = None
            if parking is not None and depth is not None:
                sample = rgb.records[-1]
                camera_xyz = np.asarray(sample["camera_pos_w"]) + np.r_[low.center - low.origins[0, :2], 0.0]
                estimate = estimate_endpoint(frame.rgb, depth, sample["intrinsics"], camera_xyz,
                                             sample["camera_quat_w_world"])
                parking_target = parking.update(estimate, monitor.states[0])
                parking_records.append({"frame_id": frame.frame_id, "tick": monitor.tick,
                                        "camera_xyz_map_m": camera_xyz.tolist(),
                                        "estimate": asdict(estimate) if estimate else None,
                                        "confirmed": parking_target is not None})
            stop_reason = initial_stop
            initial_stop = None
            if (stop_reason is None and voice_stop is not None and
                    monitor.stop_requested_tick is None and voice_stop.exists()):
                stop_reason = "voice_stop_input"
                stop_record = {"source": "stop", "tick": monitor.tick, "observed_s": time.monotonic()}
            replies = worker.poll()
            manager.step(time.monotonic(), frame=frame, replies=replies, stop=stop_reason is not None,
                         stop_reason=stop_reason or "stop_requested", parking_target=parking_target,
                         dispatch=dispatch)
            if not manager.finished:
                # Match simulation and inference clocks when the machine can keep up.
                time.sleep(max(0.0, cycle_start + NAVIGATION_TICKS * DT - time.monotonic()))
    finally:
        elapsed_wall_s = time.monotonic() - begin
        low.env.bridge.zero_command()
        persist(trial / "frames.json", rgb.records)
        if parking is not None:
            persist(trial / "visual_parking.json", parking_records)
        persist(trial / "goals.json", manager.events)
        persist(trial / "feedback.json", [asdict(event) for event in monitor.feedback])
        persist(trial / "navigation.json", session.navigation_rows)
        persist(trial / "substeps.json", monitor.rows)
        persist(trial / "commands.json", low.evidence)
        energy = recorder.finish()
        with (trial / "energy.npz").open("xb") as stream:
            np.savez_compressed(stream, **{k: v for k, v in energy.items() if isinstance(v, np.ndarray)})

    audit = recompute(energy, 0)
    command = low.u.observation_manager.compute(update_history=False)["policy"][:, 6:9].detach().cpu().tolist()
    task = monitor.task_state()
    state = monitor.states[0]
    endpoint = config.endpoint
    stop_tick, settled_tick = monitor.stop_requested_tick, monitor.stop_confirmed_tick
    status, reason = task["task_status"], task["task_reason"]
    if status == "running":
        status = "failed"
        reason = ("stop_outside_task_endpoint"
                  if monitor.stop_reason in {"stop_requested", "visual_parking_complete"} else monitor.stop_reason)
    persist(trial / "result.json", {
        "status": status, "reason": reason, "task_state": task, "instruction": instruction,
        "endpoint": asdict(endpoint), "position_error_m": math.hypot(state.x - endpoint.x_m, state.y - endpoint.y_m),
        "heading_error_rad": abs(wrap_angle(state.yaw - endpoint.yaw_rad)),
        "position_tolerance_m": POSITION_RADIUS_M, "heading_tolerance_rad": HEADING_TOLERANCE_RAD,
        "physics_ticks": monitor.tick, "adapter_ticks": low.tick, "navigation_ticks": NAVIGATION_TICKS,
        "elapsed_wall_s": elapsed_wall_s, "timing": asdict(manager.timing),
        "stop_reason": monitor.stop_reason, "stop_requested_tick": stop_tick,
        "stop_zero_tick": monitor.stop_zero_tick, "stop_confirmed_tick": settled_tick,
        "stop_to_settled_sim_s": (settled_tick - stop_tick) * DT if settled_tick is not None else None,
        "measurement_window": {"start_adapter_tick": warmup_ticks, "end_adapter_tick": low.tick,
                               "charged_steps": monitor.budgets[0].charges, "recorder_steps": recorder.k},
        "bridge_command_at_end": command, "energy_audit": audit, "recorder_problems": energy["problems"],
        "requests_sent": worker.sent, "replies_read": worker.received,
        "pending_request": asdict(manager.pending) if manager.pending else None,
    })
    if stop_record is not None:
        transcript = transcribe(voice_stop)
        speech_events.append(stop_record | asdict(transcript) | {"recognized_stop": transcript.is_stop})
    if transcribe is not None:
        persist(trial / "speech.json", {
            "engine": SPEECH_MODEL_ID, "revision": SPEECH_MODEL_REVISION, "language": "en",
            "reference_text": config.instruction, "instruction": instruction, "events": speech_events,
        })
    if (energy["problems"] or not audit["steps_match"] or audit["rel_diff"] > 1e-10
            or monitor.tick != low.tick - warmup_ticks or monitor.tick != recorder.k
            or command != [[0.0, 0.0, 0.0]]):
        raise RuntimeError("semantic episode clock, energy or command readback mismatch")
    return "completed" if status == "succeeded" else status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--model-python", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-gpu", required=True, help="Comma-separated GPU identifiers for NaVILA")
    parser.add_argument("--budget-policy", choices=("fixed", "search"), default="fixed")
    parser.add_argument("--speech-weights", type=Path, help="local Whisper tiny.en snapshot directory")
    parser.add_argument("--voice-instruction", type=Path, help="initial command as a PCM WAV file")
    parser.add_argument("--voice-navigation-vocabulary", action="store_true",
                        help="prime initial speech decoding with navigation terms (automatic for the straight corridor parking task)")
    parser.add_argument("--voice-stop", type=Path, help="one stop WAV published atomically during the episode")
    parser.add_argument("--reply-timeout-s", type=float, default=GoalTiming.reply_timeout_s,
                        help="wall-clock limit for receiving a reply and for the current RGB frame")
    args = parser.parse_args()
    if bool(args.speech_weights) != bool(args.voice_instruction or args.voice_stop):
        parser.error("--speech-weights is required with --voice-instruction or --voice-stop")
    if args.voice_navigation_vocabulary and not args.voice_instruction:
        parser.error("--voice-navigation-vocabulary requires --voice-instruction")
    try:
        timing = GoalTiming(max_frame_age_s=args.reply_timeout_s, reply_timeout_s=args.reply_timeout_s)
    except ValueError as error:
        parser.error(str(error))
    # Preserve the venv entry point instead of resolving its interpreter symlink.
    episode = partial(run_trial, python=args.model_python.absolute(),
                      weights=args.weights.resolve(), gpu=args.model_gpu, timing=timing,
                      budget_policy=args.budget_policy, speech_weights=args.speech_weights,
                      voice_instruction=args.voice_instruction, voice_stop=args.voice_stop,
                      voice_navigation_vocabulary=args.voice_navigation_vocabulary)
    sys.exit(run_isaac(args.config.resolve(), args.output.resolve(), args.device, load_config, episode,
                       camera=True, camera_landmarks=True, mode="semantic", configure_scene=configure_scene))
