"""Freeze, execute and audit the fixed-policy perturbation comparison."""
import argparse
from datetime import datetime
import fcntl
import math
import os
import subprocess
import time

import run_nav045_clean as clean
import run_nav046_pilot as pilot
from build_split_manifest import layout_hash
from camra_calibration.power import PowerModel
from camra_navigation.maps.scene_adapter import build_scene
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV, ROOT, load, sha
from prepare_nav043_tiger12_pair import PYTHON, check_hashes, pinned_json
from prepare_nav044_clean_references import clean_reference


ENTRY = NAV / "scripts/run_nav047_perturbed.py"
LOCK = NAV / "config/nav047_perturbed_lock_v1.json"
OUTPUT = clean.OUTPUT.with_name("nav047_tiger12_perturbed_v1")
REVIEW = NAV / "reports/perturbed_comparison.json"
PREREG = NAV / "config/experiment_prereg_v1.json"
PILOT_REG = NAV / "config/nav046_remaining_v3.json"
SIMULATION = ENTRY.with_name("nav047_perturbed_simulation.py")
AUDIT = ENTRY.with_name("audit_nav047_perturbed.py")


def definition(*, nets=False):
    clean.require_host()
    prior, prereg, models = clean.context(released=False, load_nets=nets)
    report, pilot_reg = load(pilot.RESULT), load(PILOT_REG)
    if (report["verdict"] != "PASS_WIRING"
            or report["registration_sha256"] != sha(PILOT_REG)
            or len(report["trials"]) != 6
            or not all(row["clean_reset_verified"] for row in report["trials"])
            or pilot_reg["models"] != prior["models"]
            or pilot_reg["controller"] != prior["controller"]):
        raise ValueError("NAV-046 evidence or model scope mismatch")
    check_hashes({ROOT / path: digest for path, digest in pilot_reg["sources"].items()})
    split = load(clean.SPLIT)
    owners = clean.verify_splits(split)
    design = load(clean.REFERENCE)["design_assumptions"]
    formal = load(PREREG)
    historical = formal["evaluation"]["final_perturbed"]
    profiles = tuple(item["id"] for item in load(pilot.PROTOCOL)["profiles"])
    if profiles != pilot.PROFILE_IDS or profiles != tuple(dict.fromkeys(
            row["profile"] for row in report["trials"])):
        raise ValueError("profile order or identities differ from the verified v2 conditions")
    maps, slots = [], []
    scope = split["splits"]["final_perturbed"]
    ctx = E.build_rollout_ctx("full")
    power = PowerModel.from_dict(load(E.POWER))
    horizon = prior["execution_horizon_s"]
    for entry in scope["maps"]:
        level, seed, map_id = (entry[k] for k in ("level", "seed", "map_id"))
        if owners[level, seed] != "final_perturbed":
            raise ValueError("map is not in the registered split")
        reference = clean_reference(entry, ctx["design"], ctx["geom"], power,
                                    design["reference_command_speed_mps"],
                                    design["reference_turn_rate_rad_s"])
        seconds = reference["route_m"] / design["progress_mps"] + design["allowance_s"]
        required = math.ceil(seconds / design["round_up_s"]) * design["round_up_s"]
        if max(required, reference["reference_command_duration_s"]) > horizon:
            raise ValueError(f"registered reference exceeds execution horizon: {map_id}")
        spec = E.M.build(level, seed, ctx["design"])
        if layout_hash(spec) != entry["layout_hash"]:
            raise ValueError(f"layout identity mismatch: {map_id}")
        maps.append({**reference, "spec": spec.to_dict(), "scene": build_scene(spec, 0, 1).as_dict(),
                     "profiles": {profile: pilot.sample_applied(profile, seed, horizon).to_dense_dict()
                                  for profile in profiles}})
        for profile in profiles:
            for mode in prior["modes"]:
                for method in prior["methods"]:
                    slots.append({"id": f"{profile}--{mode}--{method}", "map_id": map_id,
                                  "profile": profile, "mode": mode, "method": method})
    if (len(maps) != historical["maps"] or historical["attempts_per_map_method"] != 1
            or len(profiles) != historical["profiles"]
            or len(slots) != len(prior["modes"]) * historical["episodes_total"]
            or len(slots) != 120):
        raise ValueError("comparison does not match the approved 120 main slots")
    sources = [ENTRY, SIMULATION, AUDIT, PILOT_REG, pilot.RESULT, clean.LOCK, clean.GATE,
               PREREG, clean.SPLIT, pilot.PROTOCOL, NAV / "config/budget_comparison_contract_v1.json"]
    gate = load(clean.GATE)
    lock = {
        "schema": "camra-nav047-perturbed-lock-v1", "task": "NAV-047",
        "split": "final_perturbed", "status": "released_fixed_candidate_research_comparison",
        "host": prior["host"], "python": PYTHON, "output_root": str(OUTPUT),
        "maps": maps, "slots": slots, "models": prior["models"], "controller": prior["controller"],
        "methods": prior["methods"], "modes": prior["modes"], "profiles": list(profiles),
        "asset_root": prior["asset_root"], "gpus": prior["gpus"], "warmup_s": prior["warmup_s"],
        "execution_horizon_s": horizon, "actor_observation_horizon_s": prior["actor_observation_horizon_s"],
        "common_budget": prior["common_budget"], "selected_budget": prior["selected_budget"],
        "online_budget": prior["online_budget"], "safety_scoring": prior["safety_scoring"],
        "pairing": "Map seed determines fixed profile samples, environment seed, and per-slot Torch seed.",
        "max_wall_seconds": None, "max_main_slots": 120, "max_W_queries": 300,
        "attempt_policy": "One main slot; resume unstarted slots in a new application directory. Preserve all claimed slots.",
        "statistics": formal["statistics"], "G4": gate["G4"],
        "NAV_066_scientific_verdict": gate["NAV_066_scientific_verdict"],
        "sources": {str(path.relative_to(ROOT)): sha(path) for path in sources},
    }
    return lock, prereg, models


def context(*, nets=False, active=True):
    lock, prereg, models = definition(nets=nets)
    if lock != pinned_json(LOCK):
        raise ValueError("formal disturbance lock mismatch")
    plan = load(clean.PLAN)
    if active and clean.next_ready(plan) != "NAV-047":
        raise ValueError("NAV-047 must be the next eligible task")
    return lock, prereg, models


def pending_slots(lock, row):
    path = OUTPUT / row["map_id"]
    claimed = set()
    for app in sorted(path.glob("app-*")):
        if not (app / "EXIT.json").is_file():
            raise ValueError(f"prior application stop must be verified: {app}")
        exit_row = load(app / "EXIT.json")
        if exit_row["exit_code"] is None or not exit_row["group_absent"]:
            raise ValueError(f"prior process cleanup unconfirmed: {app}")
        claimed.update(slot["id"] for slot in lock["slots"] if (app / slot["id"]).exists())
    return [slot for slot in lock["slots"] if slot["map_id"] == row["map_id"]
            and slot["id"] not in claimed]


def worker(lock, prereg, nets, row, out):
    launch = load(out / "STARTED.json")
    owner = load(OUTPUT / "OWNER.json")
    gpu = lock["gpus"][row["level"]]
    if (launch["lock_sha256"] != sha(LOCK) or owner["lock_sha256"] != sha(LOCK)
            or launch["coordinator_pid"] != os.getppid()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu["physical_gpu_uuid"]
            or os.environ.get("UNITREE_MODEL_DIR") != lock["asset_root"]):
        raise ValueError("worker inputs differ from recorded placement")
    allowed = [slot for slot in lock["slots"] if slot["map_id"] == row["map_id"]]
    missing = launch["slots"]
    if not missing or missing != [slot for slot in allowed if slot in missing]:
        raise ValueError("worker slots not registered")
    persist(out / "ENTRY.json", {"pid": os.getpid(), "source": bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device="cuda:0", multi_gpu=False,
                           kit_args=f"--portable-root {out}/kit").app

    def work():
        from isaaclab.sim import SimulationContext
        from nav047_perturbed_simulation import simulate

        original = SimulationContext.step
        calls, cuda = 0, None

        def counted(sim, *args, **kwargs):
            nonlocal calls, cuda
            if calls >= launch["max_explicit_steps"]:
                raise RuntimeError("registered explicit physics step bound reached")
            calls += 1
            result = original(sim, *args, **kwargs)
            if calls == 201:
                cuda = clean.require_assigned_cuda(gpu)
                persist(out / "CUDA_READY.json", {"pid": os.getpid(), "cuda_uuids": cuda})
            return result

        SimulationContext.step = counted
        try:
            simulate(lock, row, missing, out, prereg, nets, "cuda:0")
        finally:
            SimulationContext.step = original
            persist(out / "physics.json", {"explicit_calls": calls, "cuda_uuids": cuda})

    guarded_application(out, factory, work)


def launch_map(lock, row, slots):
    gpu = lock["gpus"][row["level"]]
    measured_gpu = clean.gpu_ready(gpu)
    parent = OUTPUT / row["map_id"]
    parent.mkdir(exist_ok=True)
    number = len(list(parent.glob("app-*")))
    out = parent / f"app-{number:02d}"
    out.mkdir()
    limit = len(slots) * (200 + round(lock["execution_horizon_s"] * 200)) + 800
    argv = [PYTHON, "-B", "-u", str(ENTRY), "--worker", row["map_id"], out.name]
    persist(out / "STARTED.json", {
        "lock_sha256": sha(LOCK), "coordinator_pid": os.getpid(),
        "slots": slots, "max_explicit_steps": limit, "gpu": measured_gpu, "argv": argv})
    env = clean.launch_environment(gpu)
    env.update(UNITREE_MODEL_DIR=lock["asset_root"], OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMNI_KIT_ACCEPT_EULA="YES")
    with (out / "stdout.log").open("x") as log:
        process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return process, out, time.monotonic()


def record_exit(process, out, started, cleanup=None):
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        absent = True
    else:
        absent = False
    persist(out / "EXIT.json", {
        "exit_code": process.returncode, "gpu_seconds": time.monotonic() - started,
        "cleanup": cleanup, "group_absent": absent})
    print("EXIT", out, process.returncode, flush=True)
    return absent


def coordinate(lock, *, resume):
    if resume:
        if load(OUTPUT / "OWNER.json")["lock_sha256"] != sha(LOCK):
            raise ValueError("existing output belongs to a different lock")
    else:
        OUTPUT.mkdir()
        persist(OUTPUT / "OWNER.json", {
            "lock_sha256": sha(LOCK), "python": PYTHON, "host": lock["host"],
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "tmux_pane": os.environ["TMUX_PANE"], "cwd": str(ROOT)})
    pending = [(row, pending_slots(lock, row)) for row in lock["maps"]]
    pending = [(row, slots) for row, slots in pending if slots]
    running = {}
    try:
        while pending or running:
            for level, (process, out, started) in list(running.items()):
                if process.poll() is not None:
                    del running[level]
                    if not record_exit(process, out, started):
                        raise RuntimeError(f"process group still present: {out}")
            for row, slots in pending[:]:
                level = row["level"]
                if level in running:
                    continue
                process, out, started = launch_map(lock, row, slots)
                running[level] = process, out, started
                persist(out / "PROCESS.json", {"pid": process.pid})
                print("STARTED", row["map_id"], out.name, len(slots), process.pid, flush=True)
                pending.remove((row, slots))
            if running:
                time.sleep(2.)
    finally:
        for process, out, started in running.values():
            cleanup = None if process.poll() is not None else pilot.stop_group(process)
            record_exit(process, out, started, cleanup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze", "check", "run", "resume", "audit"):
        actions.add_argument(f"--{flag}", action="store_true")
    actions.add_argument("--worker", nargs=2, metavar=("MAP_ID", "APP"))
    args = parser.parse_args()
    if args.freeze:
        lock, _, _ = definition(nets=True)
        if any(path.exists() for path in (LOCK, LOCK.with_suffix(".json.sha256"), OUTPUT, REVIEW)):
            raise ValueError("a registered lock or output already exists")
        if clean.next_ready(load(clean.PLAN)) != "NAV-047":
            raise ValueError("NAV-047 is not eligible")
        persist(LOCK, lock)
        with LOCK.with_suffix(".json.sha256").open("x") as stream:
            stream.write(sha(LOCK) + "\n")
        return 0
    lock, prereg, nets = context(nets=args.check or bool(args.worker), active=not args.audit)
    if args.check:
        bind_local_locomotion(NAV)
        assert not OUTPUT.exists() and not REVIEW.exists()
        for gpu in lock["gpus"].values():
            clean.gpu_ready(gpu)
        print("Sources, 120 slots, both networks, profile definitions and three GPUs verified.")
        return 0
    if args.worker:
        map_id, name = args.worker
        row = next(row for row in lock["maps"] if row["map_id"] == map_id)
        if not name.startswith("app-") or not name[4:].isdigit():
            raise ValueError("invalid application identifier")
        worker(lock, prereg, nets, row, OUTPUT / map_id / name)
        return 0
    from audit_nav047_perturbed import audit

    lock_file = OUTPUT.with_suffix(".running.lock")
    with lock_file.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.run or args.resume:
            coordinate(lock, resume=args.resume)
        return audit(lock, prereg, OUTPUT, REVIEW, sha(LOCK))


if __name__ == "__main__":
    raise SystemExit(main())
