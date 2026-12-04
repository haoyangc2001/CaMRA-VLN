"""Move a registered Isaac collider between candidate checks at navigation boundaries."""

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

import nav045_clean_simulation as simulation
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV
import reproduce_navigation as baseline

from ..actions import LocalGoal, PoseSample
from ..isaac_obstacles import read_scene_map
from ..position_navigation import PositionSession, ZERO_COMMAND


BOX = "candidate_probe_barrier"
START = (-7.0, 0.0)
TARGET = (7.0, 0.0)
PARKED_Y = 10.0
STAGES = (("open", 0.0, PARKED_Y), ("blocked", -2.5, 0.0),
          ("open_again", 0.0, PARKED_Y), ("buffer", -5.0, 0.0))


def probe(low, spec, row, trial, prereg, net, method, mode, device, horizon, recorder_class, recompute):
    from camra_navigation.envs.clean_v3 import rigid_body_transform

    low.reset(start=START, yaw=row["scene"]["robot_spawn_yaw_rad"])
    for _ in range(50):
        low.policy_step(ZERO_COMMAND)
    ctx = E.build_rollout_ctx("full")
    recorder = recorder_class(200 * horizon, 1, device=device, label=mode)
    session = PositionSession(
        low, net, recorder, spec, ctx["geom"], ctx["cm"], row["reference_nominal_J"], prereg,
        task_id="NC-017", deadline_ticks=200 * horizon,
        read_scene_map=lambda: read_scene_map(low, spec, (BOX,)),
    )
    monitor = session.monitor
    body = low.u.scene[BOX]
    evidence = []
    for stage, x, y in STAGES:
        box_pose = body.data.default_root_state[:, :7].clone()
        box_pose[0, 0] = low.origins[0, 0] + x - low.center[0]
        box_pose[0, 1] = low.origins[0, 1] + y - low.center[1]
        body.write_root_pose_to_sim(box_pose)
        actual = rigid_body_transform(body)
        assert math.isclose(float(actual[0]), float(box_pose[0, 0]), abs_tol=1e-6)
        assert math.isclose(float(actual[1]), float(box_pose[0, 1]), abs_tol=1e-6)

        state = monitor.states[0]
        pose = PoseSample(monitor.tick, time.monotonic(), state.x, state.y, state.yaw)
        target = LocalGoal(stage, stage, pose.pose_tick, "position", *TARGET)
        verdict = session.check_candidate(target, pose)
        obs = list(monitor.observation(0))
        assert verdict.geometry_sha256 == monitor.map_spec.geometry_hash()
        assert verdict.geometry_tick == pose.pose_tick == low.tick - session.adapter_tick_at_start
        assert verdict.remaining_budget_J == monitor.budgets[0].z_J
        assert verdict.reason == {"blocked": "no_connected_path", "buffer": "unsafe_start"}.get(stage)
        item = {
            "stage": stage, "physx_transform_xyzw": actual.tolist(), "islands": monitor.map_spec.islands,
            "pose": asdict(pose), "goal": asdict(target), "verdict": asdict(verdict),
            "budget_status": verdict.budget_status, "observation": obs,
        }
        session.step()
        assert session.navigation_rows[-1]["geometry_sha256"] == verdict.geometry_sha256
        rows = monitor.rows[-20:]
        assert len(rows) == 20
        assert not any(record["events"]["collision"] for record in rows)
        assert any(record["danger"] for record in rows) == (stage == "buffer")
        item["navigation"] = session.navigation_rows[-1]
        item["physics_rows"] = rows
        evidence.append(item)
    assert evidence[0]["verdict"]["geometry_sha256"] == evidence[2]["verdict"]["geometry_sha256"]
    assert evidence[0]["observation"] != evidence[1]["observation"]
    assert monitor.first_buffer_tick == 61
    assert [item["verdict"]["geometry_tick"] for item in evidence] == [0, 20, 40, 60]

    end = monitor.states[0]
    pose = PoseSample(monitor.tick, time.monotonic(), end.x, end.y, end.yaw)
    verdict, feedback = session.accept_candidate(LocalGoal("stop", "stop", monitor.tick, "stop"), pose)
    assert verdict.accepted and feedback.status == "accepted"
    while monitor.goal is not None and monitor.active[0]:
        session.step()
    assert monitor.stop_confirmed_tick is not None
    energy = recorder.finish()
    audit = recompute(energy, 0)
    assert not energy["problems"] and audit["steps_match"] and audit["rel_diff"] <= 1e-10
    persist(trial / "candidate_audit.json", {
        "stages": evidence, "stop_confirmed_tick": monitor.stop_confirmed_tick,
        "first_buffer_tick": monitor.first_buffer_tick, "energy_audit": audit,
        "charges": monitor.budgets[0].charges, "physics_ticks": monitor.tick,
    })


def main(out, device):
    out.mkdir()
    lock, prereg, row, nets = baseline.context(baseline.bundle(), nets=True)
    assert row["map_id"] == "l1_empty-s5001"
    assert os.environ["UNITREE_MODEL_DIR"] == lock["asset_root"]
    persist(out / "REQUEST.json", {
        "host": socket.getfqdn(), "tmux": os.environ["TMUX_PANE"], "cwd": str(Path.cwd()),
        "python": sys.executable, "argv": sys.argv, "device": device, "map": row,
        "start": START, "target": TARGET, "stages": STAGES, "locomotion": bind_local_locomotion(NAV),
    })

    def factory():
        from isaaclab.app import AppLauncher

        return AppLauncher(headless=True, device=device, multi_gpu=False,
                           kit_args=f"--portable-root {out}/kit").app

    def work():
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from unitree_rl_lab.utils import parser_cfg

        parse = parser_cfg.parse_env_cfg

        def with_barrier(*args, **kwargs):
            cfg = parse(*args, **kwargs)
            setattr(cfg.scene, BOX, RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + BOX,
                spawn=sim_utils.CuboidCfg(
                    size=(0.2, 7.6, 0.5),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, PARKED_Y, 0.25)),
            ))
            return cfg

        profile = {"binding": {"controller": lock["controller"]}}
        with (patch.object(parser_cfg, "parse_env_cfg", with_barrier),
              patch.object(simulation, "METHODS", ("full",)),
              patch.object(simulation, "MODES", ("candidate",)),
              patch.object(simulation, "run_trial", probe)):
            return simulation.simulate(row, out, profile, prereg, nets, device, 40)

    return guarded_application(out, factory, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    sys.exit(main(args.output.resolve(), args.device))
