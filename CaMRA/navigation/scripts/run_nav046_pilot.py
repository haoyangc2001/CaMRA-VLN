"""Prepare, execute and review the NAV-046 disturbance wiring pilot."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from camra_calibration.profiles import (
    FRICTION_RANGE, MASS_RANGE, PROFILE_IDS, PUSH_INTERVAL_RANGE, PUSH_VEL_RANGE,
    sample_applied,
)
from camra_navigation.envs.perturbation_v1 import INERTIA_ATOL, verify_snapshot
import run_nav045_clean as clean
from audit_nav045_clean import verify_slot
from nav043_process_cleanup_v2 import stop_group
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV, ROOT, load, sha
from prepare_nav043_tiger12_pair import PYTHON, check_hashes
from run_nav043_tiger12_pair import approved, gpu_ready, launch_environment
from run_nav043_tiger12_pair_l40 import require_assigned_cuda


ENTRY = Path(__file__).resolve()
ORIGINAL = NAV / "config/nav046_perturbation_pilot_v1.json"
PROPOSAL = NAV / "config/nav046_perturbation_pilot_recovery_v2.json"
RESOURCES = NAV / "config/nav046_perturbation_pilot_recovery_approval_v2.json"
PROTOCOL = NAV.parent / "calibration/config/calibration_protocol_v1.0.2.json"
RESULT = NAV / "reports/perturbation_effectiveness.json"
FIRST_OUTPUT = clean.OUTPUT.with_name("nav046_tiger12_perturbation_pilot_v1")
OUTPUT = FIRST_OUTPUT.with_name("nav046_tiger12_perturbation_pilot_recovery_v2")
LEVEL = "L2_single_detour"
HORIZON = 90.
# The first application used 17.691 seconds and no explicit physics steps.
MAX_SECONDS = 3582
MAX_STEPS = 6 * (200 + round(HORIZON * 200)) + 800


def definition():
    check_hashes({PROTOCOL: "da76c72e8d0bcda1373a750b7e95778fea11290a9023c63acc7a1a68e97c711e"})
    definitions = load(PROTOCOL)["profiles"]
    assert tuple(row["id"] for row in definitions) == PROFILE_IDS
    for row in definitions:
        if "friction_range" in row:
            assert row["friction_range"] == list(FRICTION_RANGE)
        if "added_mass_kg_range" in row:
            assert row["added_mass_kg_range"] == list(MASS_RANGE)
        if "push_interval_s_range" in row:
            assert row["push_interval_s_range"] == list(PUSH_INTERVAL_RANGE)
            assert row["push_velocity_xy_mps_range"] == list(PUSH_VEL_RANGE)

    lock, prereg, nets = clean.context(released=False, load_nets=True)
    assert clean.next_ready(load(clean.PLAN)) == "NAV-046"
    _, maps, _ = approved()
    row = next(m for m in maps["maps"] if m["level"] == LEVEL)
    slot = next(s for s in load(clean.PILOT)["slots"] if s["level"] == LEVEL)
    assert slot["map_id"] == row["spec"]["map_id"] and slot["status"] == "REVIEWED"
    assert math.isfinite(slot["budget_J"]) and slot["budget_J"] > 0.
    trials = [
        {"id": f"{i:02d}_{profile}", "profile": profile, "seed": 100}
        for i, profile in enumerate((*PROFILE_IDS, "clean"), 1)
    ]
    for trial in trials:
        trial["sample"] = sample_applied(trial["profile"], trial["seed"], HORIZON).to_dense_dict()
    sources = [ENTRY, ENTRY.with_name("nav046_perturbed_simulation.py"),
               NAV / "src/camra_navigation/envs/perturbation_v1.py",
               PROTOCOL, clean.LOCK, clean.PILOT]
    pilot = {
        "task": "NAV-046", "purpose": "integration_only", "method": "full",
        "host": lock["host"], "python": PYTHON, "output_root": str(OUTPUT),
        "map": {**row, "map_id": slot["map_id"], "reference_nominal_J": slot["budget_J"]},
        "budget_source": "Fixed J selected and executed in NAV-043 on the same map",
        "models": lock["models"], "controller": lock["controller"],
        "gpu": lock["gpus"][LEVEL], "asset_root": lock["asset_root"],
        "execution_horizon_s": HORIZON, "actor_observation_horizon_s": 45.,
        "warmup_s": 1, "environment_seed": 100, "trials": trials,
        "limits": {"applications": 1, "episodes": len(trials), "gpu_seconds": MAX_SECONDS,
                   "explicit_steps": MAX_STEPS, "W_queries": 0, "training_updates": 0},
        "sources": {str(path.relative_to(ROOT)): sha(path) for path in sources},
    }
    check_hashes({ORIGINAL: "e0db8019a7b8bc4c63c5a3657118dabedc75b4016e7d024efe73b5af6cd20abd"})
    approved_scope = load(ORIGINAL)
    approved_scope["output_root"] = str(OUTPUT)
    approved_scope["limits"]["gpu_seconds"] = MAX_SECONDS
    for path in (ENTRY, NAV / "src/camra_navigation/envs/perturbation_v1.py"):
        entry = str(path.relative_to(ROOT))
        approved_scope["sources"][entry] = pilot["sources"][entry]
    if pilot != approved_scope:
        raise ValueError("launch configuration changes the approved scope or pilot implementation")
    return pilot, prereg, nets["full"]


def require_registration(pilot):
    quota = load(RESOURCES) if RESOURCES.is_file() else {}
    if (quota.get("task") != "NAV-046" or quota.get("status") != "approved"
            or quota.get("original_proposal_sha256") != sha(ORIGINAL)
            or quota.get("proposal_sha256") != sha(PROPOSAL)
            or quota.get("limits") != pilot["limits"]):
        raise ValueError("NAV-046 trial quota has not been approved and registered")
    first_exit = load(FIRST_OUTPUT / "EXIT.json")
    first_physics = load(FIRST_OUTPUT / "physics.json")
    if (not (FIRST_OUTPUT / "ERROR.json").is_file() or (FIRST_OUTPUT / "FINISHED.json").exists()
            or first_physics["explicit_calls"] != 0
            or first_exit["gpu_seconds"] + MAX_SECONDS > 3600):
        raise ValueError("NAV-046 first attempt does not match the registered recovery limits")


def worker(pilot, prereg, net):
    owner = load(OUTPUT / "OWNER.json")
    gpu = pilot["gpu"]
    if (owner["proposal_sha256"] != sha(PROPOSAL) or owner["pid"] != os.getppid()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu["physical_gpu_uuid"]
            or os.environ.get("UNITREE_MODEL_DIR") != pilot["asset_root"]):
        raise ValueError("registered coordinator, asset root or GPU mismatch")
    persist(OUTPUT / "ENTRY.json", {"pid": os.getpid(), "source": bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device="cuda:0", multi_gpu=False,
                           kit_args=f"--portable-root {OUTPUT}/kit").app

    def run():
        from isaaclab.sim import SimulationContext
        from nav046_perturbed_simulation import simulate

        original = SimulationContext.step
        calls, cuda = 0, None

        def counted(sim, *args, **kwargs):
            nonlocal calls, cuda
            if calls >= MAX_STEPS:
                raise RuntimeError("pilot physical step limit reached")
            calls += 1
            result = original(sim, *args, **kwargs)
            if calls == 201:
                cuda = require_assigned_cuda(gpu)
                persist(OUTPUT / "CUDA_READY.json", {"cuda_uuids": cuda})
            return result

        SimulationContext.step = counted
        try:
            simulate(pilot, OUTPUT, pilot["controller"], prereg, net, "cuda:0")
        finally:
            SimulationContext.step = original
            persist(OUTPUT / "physics.json", {"explicit_calls": calls, "cuda_uuids": cuda})

    guarded_application(OUTPUT, factory, run)


def coordinate(pilot):
    gpu = gpu_ready(pilot["gpu"])
    OUTPUT.mkdir()
    persist(OUTPUT / "OWNER.json", {
        "pid": os.getpid(), "tmux_pane": os.environ["TMUX_PANE"],
        "proposal_sha256": sha(PROPOSAL), "resource_sha256": sha(RESOURCES), "gpu": gpu,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "worktree_status": subprocess.check_output(["git", "status", "--short"], text=True),
    })
    env = launch_environment(pilot["gpu"])
    env.update(UNITREE_MODEL_DIR=pilot["asset_root"], OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMNI_KIT_ACCEPT_EULA="YES")
    argv = [PYTHON, "-B", "-u", str(ENTRY), "--worker"]
    started = time.monotonic()
    with (OUTPUT / "stdout.log").open("x") as log:
        process = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    cleanup = None
    try:
        persist(OUTPUT / "PROCESS.json", {"pid": process.pid, "argv": argv})
        process.wait(timeout=MAX_SECONDS - 15)
    finally:
        if process.poll() is None:
            cleanup = stop_group(process)
        persist(OUTPUT / "EXIT.json", {"exit_code": process.returncode,
            "gpu_seconds": time.monotonic() - started, "cleanup": cleanup})


def verify_effects(trial, expected, baseline, steps):
    import numpy as np

    reset = load(trial / "clean_reset.json")
    assert reset["tick"] == 0 and not baseline["noise"]
    verify_snapshot(reset["actual"], baseline)
    np.testing.assert_allclose(reset["root_velocity"], 0., rtol=0., atol=1e-6)
    recorded = load(trial / "profile.json")
    assert recorded["planned"] == expected and recorded["tick"] == 0
    readback = recorded["applied_before_warmup"]
    assert readback["friction"]["ok"] and readback["mass"]["ok"]
    material = [expected["friction"], expected["friction"], expected["restitution"]]
    actual = readback["actual"]
    np.testing.assert_allclose(actual["materials"], np.broadcast_to(
        material, np.shape(actual["materials"])), rtol=0., atol=1e-6)
    index = readback["mass"]["body_id"]
    masses = np.array(baseline["masses_kg"])
    inertias = np.array(baseline["inertias"])
    masses[index] += expected["added_mass_kg"]
    inertias[index] *= masses[index] / baseline["masses_kg"][index]
    np.testing.assert_allclose(actual["masses_kg"], masses, rtol=0., atol=1e-5)
    np.testing.assert_allclose(actual["inertias"], inertias, rtol=0., atol=INERTIA_ATOL)
    noise = expected["obs_noise"] or {}
    assert actual["noise"] == readback["noise"] == noise
    evidence = load(trial / "disturbance.json")
    verify_snapshot(evidence["actual_at_end"], actual)
    for window in ("warmup_noise", "navigation_noise"):
        assert evidence[window].keys() == noise.keys()
        for name, (lo, hi) in noise.items():
            seen = evidence[window][name]
            assert seen["changed"] and lo - 1e-6 <= seen["min"] <= seen["max"] <= hi + 1e-6
    due = [(tick, event) for event in expected["push_events"]
           for tick in [next((i for i in range(0, steps, 4)
                              if i * .005 + .01 >= event[0]), None)] if tick is not None]
    for proof, (tick, (time_s, vx, vy)) in zip(evidence["pushes"], due, strict=True):
        assert proof["ok"] and proof["tick"] == tick and proof["scheduled_s"] == time_s
        actual_delta = np.subtract(proof["velocity_after"], proof["velocity_before"])
        np.testing.assert_allclose(actual_delta, proof["velocity_change"], rtol=0., atol=1e-6)
        np.testing.assert_allclose(actual_delta, [vx, vy, 0., 0., 0., 0.], rtol=0., atol=1e-4)
    if expected["push_events"] and not due:
        raise ValueError("episode ended before any scheduled push could be verified")
    return {"profile": expected["profile_id"], "pushes_verified": len(due),
            "pushes_after_terminal": len(expected["push_events"]) - len(due),
            "noise_terms_verified": sorted(noise), "clean_reset_verified": True}


def audit(pilot, prereg):
    owner = load(OUTPUT / "OWNER.json")
    assert owner["proposal_sha256"] == sha(PROPOSAL) and owner["resource_sha256"] == sha(RESOURCES)
    terminal = load(OUTPUT / "EXIT.json")
    physics = load(OUTPUT / "physics.json")
    assert terminal["exit_code"] == 0 and terminal["gpu_seconds"] <= MAX_SECONDS
    assert not (OUTPUT / "ERROR.json").exists()
    assert load(OUTPUT / "FINISHED.json") == {
        "map_id": pilot["map"]["map_id"], "trials": len(pilot["trials"])}
    assert physics["cuda_uuids"] == [pilot["gpu"]["physical_gpu_uuid"]]
    baseline = load(OUTPUT / "runtime.json")["clean_baseline"]
    ctx = E.build_rollout_ctx("full")
    rows = []
    for row in pilot["trials"]:
        app = OUTPUT / row["id"]
        result = verify_slot(app, pilot["map"], prereg, ctx, "common_budget", "full", HORIZON)
        effects = verify_effects(app / "common_budget/full", row["sample"], baseline,
                                 result["physics_steps"])
        rows.append({"trial": row["id"], **result, **effects})
    assert sum(200 + row["physics_steps"] for row in rows) <= physics["explicit_calls"] <= MAX_STEPS
    persist(RESULT, {"task": "NAV-046", "verdict": "PASS_WIRING", "output_root": str(OUTPUT),
        "proposal_sha256": sha(PROPOSAL), "original_exit": terminal, "physics": physics,
        "performance_evidence": False, "trials": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    for action in ("prepare", "check", "run", "worker", "audit"):
        flags.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    clean.require_host()
    pilot, prereg, net = definition()
    if args.prepare:
        persist(PROPOSAL, pilot)
        return
    if load(PROPOSAL) != pilot:
        raise ValueError("proposal does not match frozen inputs")
    if args.check:
        bind_local_locomotion(NAV)
        print({"proposal_sha256": sha(PROPOSAL), "trials": len(pilot["trials"]),
               "proposal_checked": True, "output_exists": OUTPUT.exists()}, flush=True)
        return
    require_registration(pilot)
    if args.run:
        coordinate(pilot)
        audit(pilot, prereg)
    elif args.worker:
        worker(pilot, prereg, net)
    else:
        audit(pilot, prereg)


if __name__ == "__main__":
    main()
