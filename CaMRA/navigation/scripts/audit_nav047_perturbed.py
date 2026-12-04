"""Audit every registered NAV-047 slot against saved physical data."""
from statistics import mean
import time

import numpy as np

from audit_nav045_clean import verify_slot
from camra_navigation.envs.perturbation_v1 import INERTIA_ATOL, verify_snapshot
from nav067_runtime import persist
from nav067_sources import E, load, sha


def verify_effects(trial, expected, baseline, steps):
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
        active_noise = noise if window == "warmup_noise" or steps else {}
        assert evidence[window].keys() == active_noise.keys()
        for name, (lo, hi) in active_noise.items():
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
    return {"profile": expected["profile_id"], "pushes_verified": len(due),
            "pushes_after_terminal": len(expected["push_events"]) - len(due),
            "warmup_noise_terms": sorted(evidence["warmup_noise"]),
            "navigation_noise_terms": sorted(evidence["navigation_noise"]),
            "clean_reset_verified": True}


def summarize(rows):
    driven = [row for row in rows if row["status"] == "REVIEWED"]
    arrived = [row for row in driven if row["goal_reached"]]
    rejected = sum(row["status"] == "REJECTED" for row in rows)
    return {
        "planned": len(rows), "business": len(driven) + rejected,
        "driven": len(driven), "rejected": rejected,
        "missing": len(rows) - len(driven) - rejected,
        "collision_free_arrivals": len(arrived),
        "arrivals_outside_safety_buffer": sum(not row["scored_danger_ticks"] for row in arrived),
        "safe_within_budget": sum(row["safe_within_budget"] for row in driven),
        "collisions": sum(row["collision"] for row in driven),
        "buffer_entries": sum(bool(row["scored_danger_ticks"]) for row in driven),
        "falls": sum(row["fall"] for row in driven),
        "out_of_bounds": sum(row["out_of_bounds"] for row in driven),
        "timeouts": sum(row["label"] == "timeout" for row in driven),
        "stagnation": sum(row["label"] == "stagnation" for row in driven),
        "overspent": sum(row["overspend_J"] > 0 for row in driven),
        "mean_initial_budget_J": mean(row["budget_J"] for row in driven) if driven else None,
        "mean_actual_work_J": mean(row["measured_J"] for row in driven) if driven else None,
        "mean_arrival_work_J": mean(row["measured_J"] for row in arrived) if arrived else None,
    }


def audit(lock, prereg, output, report, lock_sha):
    assert load(output / "OWNER.json")["lock_sha256"] == lock_sha
    contexts = {method: E.build_rollout_ctx(method) for method in lock["methods"]}
    by_map = {row["map_id"]: row for row in lock["maps"]}
    slots = []
    apps = {}
    for mid, row in by_map.items():
        baseline = None
        for app in sorted((output / mid).glob("app-*")):
            launch = load(app / "STARTED.json")
            exit_row = load(app / "EXIT.json")
            assert launch["lock_sha256"] == lock_sha and exit_row["group_absent"]
            record = {"exit": exit_row, "launch": launch}
            if (app / "ERROR.json").exists():
                record["error"] = load(app / "ERROR.json")
            if (app / "runtime.json").exists():
                runtime = load(app / "runtime.json")
                found = runtime["clean_baseline"]
                if baseline is None:
                    baseline = found
                else:
                    verify_snapshot(found, baseline)
                record["runtime_sha256"] = sha(app / "runtime.json")
            if (app / "physics.json").exists():
                physics = load(app / "physics.json")
                assert physics["explicit_calls"] <= launch["max_explicit_steps"]
                record["physics"] = physics
            if (app / "FINISHED.json").exists():
                record["finished"] = load(app / "FINISHED.json")
                assert record["finished"] == {
                    "map_id": mid, "slots": [slot["id"] for slot in launch["slots"]]}
            apps[app] = record
    for slot in lock["slots"]:
        mid, method, mode, profile = (slot[k] for k in ("map_id", "method", "mode", "profile"))
        row = by_map[mid]
        registered = [app for app, info in apps.items() if app.parent.name == mid
                      and slot in info["launch"]["slots"]]
        attempts = [app for app in registered if (app / slot["id"]).exists()]
        assert len(attempts) <= 1
        item = {**slot, "applications": [str(app) for app in registered]}
        if attempts:
            app, = attempts
            root = app / slot["id"]
            trial = root / mode / method
            item["trial"] = str(trial)
            if all(path.is_file() for path in (
                    root / "SLOT.json", trial / "result.json", trial / "disturbance.json")):
                assert load(root / "SLOT.json") == slot
                assert sha(root / "runtime.json") == apps[app]["runtime_sha256"]
                gpu = lock["gpus"][row["level"]]
                assert load(app / "CUDA_READY.json")["cuda_uuids"] == [gpu["physical_gpu_uuid"]]
                result = verify_slot(root, row, prereg, contexts[method], mode, method,
                                     lock["execution_horizon_s"])
                effects = verify_effects(trial, row["profiles"][profile],
                                         load(root / "runtime.json")["clean_baseline"],
                                         result.get("physics_steps", 0))
                item.update(result, **effects)
            else:
                item.update(status="MISSING", reason="claimed_trial_incomplete")
        else:
            item.update(status="MISSING", reason="not_started")
        slots.append(item)
        print("REVIEW", mid, slot["id"], item["status"], item.get("label"), flush=True)
    for app, info in apps.items():
        driven = [slot for slot in slots if slot.get("trial")
                  and slot["trial"].startswith(str(app) + "/")
                  and slot["status"] != "MISSING"]
        minimum = sum(200 + slot.get("physics_steps", 0) for slot in driven)
        if "physics" in info:
            assert minimum <= info["physics"]["explicit_calls"]
        info["reviewed_slots"] = len(driven)
        info["normal_exit"] = (info["exit"]["exit_code"] == 0 and "error" not in info
                               and "finished" in info and "physics" in info)
    assert sum(slot.get("W_queries", 0) for slot in slots) <= lock["max_W_queries"]
    complete = all(slot["status"] in {"REVIEWED", "REJECTED"} for slot in slots)
    # Any interrupted application remains visible in the report. Complete slot
    # evidence from it can still be audited after confirmed process cleanup.
    metrics = {
        mode: {method: summarize([row for row in slots
                                  if row["mode"] == mode and row["method"] == method])
               for method in lock["methods"]}
        for mode in lock["modes"]
    }
    payload = {
        "task": "NAV-047", "lock_sha256": lock_sha, "comparison_complete": complete,
        "G4": lock["G4"], "NAV_066_scientific_verdict": lock["NAV_066_scientific_verdict"],
        "metrics": metrics, "slots": slots, "applications": {str(app): data for app, data in apps.items()},
    }
    path = report if complete else output / f"PARTIAL-REVIEW-{time.time_ns()}.json"
    if path.exists():
        assert load(path) == payload
    else:
        persist(path, payload)
    print(path, flush=True)
    return 0 if complete else 1
