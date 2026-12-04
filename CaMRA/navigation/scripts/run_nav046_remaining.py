"""Complete the unverified NAV-046 trials and audit both attempts."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

import run_nav046_pilot as pilot
from nav067_runtime import bind_local_locomotion, guarded_application, persist


NAV = pilot.NAV
ROOT = pilot.ROOT
ENTRY = Path(__file__).resolve()
SIMULATION = ENTRY.with_name("nav046_perturbed_simulation.py")
REGISTRATION = NAV / "config/nav046_remaining_v3.json"
PREVIOUS = pilot.OUTPUT
OUTPUT = PREVIOUS.with_name("nav046_tiger12_perturbation_remaining_v3")
RUN_DIR = Path(pilot.PYTHON).parents[2]
PARTIAL_REVIEW = RUN_DIR / "nav046-recovery-saved-review-v2.json"
SEALED_SIMULATION = RUN_DIR / "nav046-first-attempt-sources" / SIMULATION.name
REMAINING_IDS = ("04_push_only", "05_combined", "06_clean")


def context(load_nets):
    pilot.clean.require_host()
    previous = pilot.load(pilot.PROPOSAL)
    pilot.require_registration(previous)
    previous_sources = {
        (SEALED_SIMULATION if ROOT / path == SIMULATION else ROOT / path): digest
        for path, digest in previous["sources"].items()
    }
    pilot.check_hashes(previous_sources)
    review = pilot.load(PARTIAL_REVIEW)
    terminal = pilot.load(PREVIOUS / "EXIT.json")
    assert review["verdict"] == "PARTIAL_EVIDENCE"
    assert review["output_root"] == str(PREVIOUS)
    assert review["proposal_sha256"] == pilot.sha(pilot.PROPOSAL)
    assert terminal == review["original_exit"] and terminal["cleanup"]["cleanup_confirmed"]
    assert [row["trial"] for row in review["trials"]] == [row["id"] for row in previous["trials"]]
    assert [row["status"] for row in review["trials"]] == [
        "REVIEWED", "REVIEWED", "REVIEWED", "INCOMPLETE", "NOT_STARTED", "NOT_STARTED"]
    for row in review["trials"][:3]:
        files = PREVIOUS / row["trial"] / "common_budget/full"
        assert {f.name: pilot.sha(f) for f in files.iterdir() if f.is_file()} == row["artifact_sha256"]
    assert pilot.load(PREVIOUS / "OWNER.json")["resource_sha256"] == pilot.sha(pilot.RESOURCES)
    assert pilot.clean.next_ready(pilot.load(pilot.clean.PLAN)) == "NAV-046"
    lock, prereg, nets = pilot.clean.context(released=False, load_nets=load_nets)
    assert previous["models"] == lock["models"] and previous["controller"] == lock["controller"]
    trials = previous["trials"][3:]
    assert tuple(row["id"] for row in trials) == REMAINING_IDS
    for row in trials:
        sampled = pilot.sample_applied(row["profile"], row["seed"], previous["execution_horizon_s"])
        assert row["sample"] == sampled.to_dense_dict()
    config = {
        **previous,
        "output_root": str(OUTPUT),
        "trials": trials,
        "limits": {**previous["limits"], "episodes": len(trials), "gpu_seconds": None,
                   "explicit_steps": len(trials) * (200 + round(pilot.HORIZON * 200)) + 800},
        "sources": {**previous["sources"], str(ENTRY.relative_to(ROOT)): pilot.sha(ENTRY),
                    str(SIMULATION.relative_to(ROOT)): pilot.sha(SIMULATION)},
        "prior_evidence": {
            "config_sha256": pilot.sha(pilot.PROPOSAL),
            "review_sha256": pilot.sha(PARTIAL_REVIEW),
            "exit_sha256": pilot.sha(PREVIOUS / "EXIT.json"),
            "baseline_sha256": pilot.sha(PREVIOUS / "runtime.json"),
        },
    }
    return config, prereg, nets["full"] if nets is not None else None


def run_worker(config, prereg, net):
    gpu = config["gpu"]
    owner = pilot.load(OUTPUT / "OWNER.json")
    assert owner["registration_sha256"] == pilot.sha(REGISTRATION) and owner["pid"] == os.getppid()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu["physical_gpu_uuid"]
    assert os.environ["UNITREE_MODEL_DIR"] == config["asset_root"]
    persist(OUTPUT / "ENTRY.json", {"pid": os.getpid(), "source": bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher

        return AppLauncher(headless=True, device="cuda:0", multi_gpu=False,
                           kit_args=f"--portable-root {OUTPUT}/kit").app

    def work():
        from isaaclab.sim import SimulationContext
        from nav046_perturbed_simulation import simulate

        original = SimulationContext.step
        calls, cuda = 0, None

        def counted(sim, *args, **kwargs):
            nonlocal calls, cuda
            if calls >= config["limits"]["explicit_steps"]:
                raise RuntimeError("registered physics steps exhausted")
            calls += 1
            result = original(sim, *args, **kwargs)
            if calls == 201:
                cuda = pilot.require_assigned_cuda(gpu)
                persist(OUTPUT / "CUDA_READY.json", {"cuda_uuids": cuda})
            return result

        SimulationContext.step = counted
        try:
            simulate(config, OUTPUT, config["controller"], prereg, net, "cuda:0")
        finally:
            SimulationContext.step = original
            persist(OUTPUT / "physics.json", {"explicit_calls": calls, "cuda_uuids": cuda})

    guarded_application(OUTPUT, factory, work)


def coordinate(config):
    gpu = pilot.gpu_ready(config["gpu"])
    OUTPUT.mkdir()
    persist(OUTPUT / "OWNER.json", {
        "pid": os.getpid(), "tmux_pane": os.environ["TMUX_PANE"], "gpu": gpu,
        "host": config["host"], "cwd": str(ROOT), "python": pilot.PYTHON,
        "started_at": datetime.now().astimezone().isoformat(),
        "registration_sha256": pilot.sha(REGISTRATION),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "worktree_status": subprocess.check_output(["git", "status", "--short"], text=True),
    })
    env = pilot.launch_environment(config["gpu"])
    env.update(UNITREE_MODEL_DIR=config["asset_root"], OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMNI_KIT_ACCEPT_EULA="YES")
    argv = [pilot.PYTHON, "-B", "-u", str(ENTRY), "--worker"]
    started = time.monotonic()
    with (OUTPUT / "stdout.log").open("x") as log:
        process = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    cleanup = None
    try:
        persist(OUTPUT / "PROCESS.json", {"pid": process.pid, "argv": argv})
        process.wait()
    finally:
        if process.poll() is None:
            cleanup = pilot.stop_group(process)
        persist(OUTPUT / "EXIT.json", {"exit_code": process.returncode,
                 "gpu_seconds": time.monotonic() - started, "cleanup": cleanup})


def audit(config, prereg):
    assert pilot.load(OUTPUT / "OWNER.json")["registration_sha256"] == pilot.sha(REGISTRATION)
    exit_record = pilot.load(OUTPUT / "EXIT.json")
    assert exit_record["exit_code"] == 0 and not (OUTPUT / "ERROR.json").exists()
    assert pilot.load(OUTPUT / "FINISHED.json") == {
        "map_id": config["map"]["map_id"], "trials": len(config["trials"])}
    physics = pilot.load(OUTPUT / "physics.json")
    assert physics["cuda_uuids"] == [config["gpu"]["physical_gpu_uuid"]]
    old_baseline = pilot.load(PREVIOUS / "runtime.json")["clean_baseline"]
    baseline = pilot.load(OUTPUT / "runtime.json")["clean_baseline"]
    pilot.verify_snapshot(baseline, old_baseline)
    ctx = pilot.E.build_rollout_ctx("full")
    new_rows = []
    for row in config["trials"]:
        app = OUTPUT / row["id"]
        reviewed = pilot.verify_slot(
            app, config["map"], prereg, ctx, "common_budget", "full", pilot.HORIZON)
        effects = pilot.verify_effects(app / "common_budget/full", row["sample"],
                                      baseline, reviewed["physics_steps"])
        new_rows.append({"trial": row["id"], **reviewed, **effects,
                         "output_root": str(OUTPUT)})
        print("REVIEWED", row["id"], flush=True)
    assert (sum(200 + row["physics_steps"] for row in new_rows)
            <= physics["explicit_calls"] <= config["limits"]["explicit_steps"])
    previous = pilot.load(PARTIAL_REVIEW)
    rows = [{**row, "output_root": str(PREVIOUS)} for row in previous["trials"][:3]] + new_rows
    persist(pilot.RESULT, {
        "task": "NAV-046", "verdict": "PASS_WIRING", "performance_evidence": False,
        "registration_sha256": pilot.sha(REGISTRATION), "prior_evidence": config["prior_evidence"],
        "original_exit": previous["original_exit"], "remaining_exit": exit_record,
        "remaining_physics": physics, "trials": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("register", "check", "run", "worker", "audit"):
        modes.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    config, prereg, net = context(load_nets=args.check or args.worker)
    if args.register:
        persist(REGISTRATION, config)
        return
    assert config == pilot.load(REGISTRATION), "remaining-run registration mismatch"
    if args.check:
        assert not OUTPUT.exists() and not pilot.RESULT.exists()
        bind_local_locomotion(NAV)
        print("Checked three remaining slots and their prior evidence", flush=True)
    elif args.run:
        coordinate(config)
        audit(config, prereg)
    elif args.worker:
        run_worker(config, prereg, net)
    else:
        audit(config, prereg)


if __name__ == "__main__":
    main()
