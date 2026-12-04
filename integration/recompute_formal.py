"""Offline recomputation of NC-024 v1's six registered Isaac episodes."""

import argparse
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from camra_navigation.envs.nominal import wall_polygons
from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps import geometry as G
from nav067_sources import E
from .actions import parse_action
from .visual_parking import VisualParking, red_marker_endpoint


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def geometry_metrics(states, spec, geom, inserted_spec, insert_tick):
    """Recompute events over each interval and clearance at each sampled pose."""
    walls = wall_polygons(spec.extent)
    obstacles = tuple(ob.polygon() for ob in spec.obstacles())
    later = tuple(ob.polygon() for ob in inserted_spec.obstacles())
    inflated = tuple(p.inflate(geom.inflation_radius_m) for p in obstacles)
    later_inflated = tuple(p.inflate(geom.inflation_radius_m) for p in later)
    xmin, xmax, ymin, ymax = spec.extent
    # Exact footprint distances to the four boundary walls while inside the map.
    yaw = states[:, 2]
    x, y = geom.footprint.vertices.T
    vx = states[:, 0, None] + np.cos(yaw)[:, None] * x - np.sin(yaw)[:, None] * y
    vy = states[:, 1, None] + np.sin(yaw)[:, None] * x + np.cos(yaw)[:, None] * y
    margins = np.stack((vx.min(axis=1) - xmin, xmax - vx.max(axis=1),
                        vy.min(axis=1) - ymin, ymax - vy.max(axis=1)), axis=1)
    wall_clearance = np.maximum(margins.min(axis=1), 0)
    clearance = wall_clearance.copy()
    collisions, buffer = [], []
    for tick in range(1, len(states)):
        old, new = states[tick - 1], states[tick]
        active = later if tick > insert_tick else obstacles
        expanded = later_inflated if tick > insert_tick else inflated
        # A swept footprint is contained in the centre segment enlarged by
        # the circumscribed radius plus the frozen angular sweep inflation.
        turn = abs(math.remainder(new[2] - old[2], 2 * math.pi))
        radius = geom.r_fp_m * (1 + turn / 2)
        boundary = min(G.boundary_margin(p[:2], spec.extent, geom) for p in (old, new))
        danger = boundary <= 0 or any(G.segment_intersects_polygon(old[:2], new[:2], p)
                                      for p in expanded)
        buffer.append(danger)
        candidates = []
        if boundary + geom.inflation_radius_m <= radius:
            candidates.extend(walls)
        for polygon in active:
            # Distance from the centre segment to a polygon is bounded
            # below by endpoint distance minus centre displacement.
            lower = float(polygon.distance(old[None, :2])[0]) - math.dist(old[:2], new[:2])
            if lower <= radius:
                candidates.append(polygon)
            # The distance from the footprint to any obstacle is bounded
            # below by centre distance minus the footprint radius.
            lower = float(polygon.distance(new[None, :2])[0]) - geom.r_fp_m
            if lower < clearance[tick]:
                clearance[tick] = min(clearance[tick], G.physical_clearance(new[:2], new[2], polygon, geom))
        collisions.append(any(G.physical_collision_during_step(old[:2], old[2], new[:2], new[2], p, geom)
                              for p in candidates))
    # Sample at the actual insertion boundary, after the collider has moved.
    if later and insert_tick < len(states):
        p = states[insert_tick]
        clearance[insert_tick] = min(clearance[insert_tick],
            *(G.physical_clearance(p[:2], p[2], poly, geom) for poly in later))
    for polygon in obstacles:
        clearance[0] = min(clearance[0], G.physical_clearance(states[0, :2], states[0, 2], polygon, geom))
    min_tick = int(np.argmin(clearance))
    return {
        "collision": collisions, "buffer": buffer,
        "out_of_bounds": (margins[1:] < 0).any(axis=1).tolist(),
        "minimum_clearance_m": float(clearance[min_tick]), "minimum_clearance_tick": min_tick,
    }


def recompute_visual_parking(trial, frames, goals, feedback, stop_tick, scoring):
    """Replay the saved camera input and verify which estimate took control."""
    records = read(trial / "visual_parking.json")
    assert len(records) == len(frames)
    parking = VisualParking()
    confirmed = {}
    for frame, record in zip(frames, records):
        assert (record["frame_id"], record["tick"]) == (frame["frame_id"], frame["sim_tick"])
        with Image.open(trial / frame["path"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        depth = np.load(trial / frame["depth_path"], allow_pickle=False)
        estimate = red_marker_endpoint(
            rgb, depth, frame["intrinsics"], np.asarray(record["camera_xyz_map_m"]),
            frame["camera_quat_w_world"],
        )
        expected = record["estimate"]
        assert (estimate is None) == (expected is None)
        if estimate is not None:
            fields = ("x_m", "y_m", "yaw_rad")
            close([getattr(estimate, key) for key in fields], [expected[key] for key in fields])
        target = parking.update(estimate, SimpleNamespace(**frame["base_pose"]))
        assert (target is not None) == record["confirmed"]
        if target is not None:
            confirmed[frame["sim_tick"]] = expected

    accepted = [g for g in goals if g["reason"] == "visual_parking_target" and g["status"] == "accepted"]
    assert len(accepted) <= 1
    if not accepted:
        assert stop_tick is None
        return None
    goal = accepted[0]
    tick, candidate = goal["tick"], goal["candidate"]
    assert candidate["pose_tick"] == tick and candidate["kind"] == "position"
    estimate = confirmed[tick]
    close([candidate[key] for key in estimate], list(estimate.values()))
    events = [f for f in feedback if f["goal_id"] == candidate["goal_id"]]
    assert any(f["status"] == "accepted" and f["sim_tick"] == tick for f in events)
    if stop_tick is not None:
        assert any(
            f["status"] == "completed" and tick < f["sim_tick"] <= stop_tick
            and f["distance_m"] <= scoring["end_position_m"] for f in events
        )
    return {"tick": tick, "estimate": estimate}


def recompute(root, config_path, slot, registration, geom):
    case = root / slot["output"]
    trial = case / "semantic/full"
    scene_path = config_path.parent / slot["scene_config"]
    scene = read(scene_path)
    started = read(case / "STARTED.json")
    assert started["config_sha256"] == digest(scene_path)
    assert started["bundle_sha256"] == registration["bindings"]["navigation_bundle_sha256"]
    assert read(case.parent / "exit.json")["code"] == 0
    assert not (case / "ERROR.json").exists() and (case / "FINISHED.json").is_file()
    spec = MapSpec.from_dict(started["map"]["spec"])
    assert spec.geometry_hash() == scene["geometry_sha256"]
    result = read(trial / "result.json")
    rows = read(trial / "substeps.json")
    reset = read(trial / "reset.json")
    initial = reset["pose_after_warmup"]
    initial_state = [initial[k] for k in ("x", "y", "yaw", "vx", "vy", "wz", "height")] + initial["quat"]
    states = np.asarray([initial_state, *(row["state"] for row in rows)])
    n = len(rows)
    ticks = np.arange(1, n + 1)
    dt = read(case / "runtime.json")["physics_dt_s"]
    assert dt == 0.005 and reset["warmup_ticks"] == 200
    assert n == result["physics_ticks"] and ticks.tolist() == [row["physics_tick"] for row in rows]
    close(ticks * dt, [row["t_s"] for row in rows])
    assert result["measurement_window"]["charged_steps"] == result["measurement_window"]["recorder_steps"] == n
    commands = read(trial / "commands.json")
    nav = read(trial / "navigation.json")
    assert [row["physics_tick"] for row in nav] == list(range(0, n, 20))
    cursor = 0
    applied = np.asarray([row["applied"] for row in rows])
    for command in commands:
        a = command["tick_before"] - 200
        b = command["tick_after"] - 200
        assert a == cursor and 0 < b-a <= 4 and b-a == command["substeps"]
        close(command["command_seen"], command["command_written"])
        # Substeps record the Python command before the bridge's float32 conversion.
        np.testing.assert_array_equal(
            applied[a:b].astype(np.float32), np.repeat(command["command_seen"], b-a, axis=0)
        )
        cursor = b
    assert cursor == n

    budget = read(trial / "budget_decision.json")
    z0 = budget["budget_J"]
    assert budget["policy"] == slot["budget_policy"]
    if slot["budget_policy"] == "search":
        assert budget["method"] == "bisection"
        search = budget["search"]
        a, b = search["interval_J"]
        assert 0 < b-a <= registration["budgets"]["search"]["bisection_tol_J"]
        assert z0 == b and any(row["z_J"] == b and row["feasible"] for row in search["trace"])
        assert any(row["z_J"] == a and not row["feasible"] for row in search["trace"])
    else:
        assert z0 == registration["budgets"]["fixed"]["initial_J"]
    with np.load(trial / "energy.npz", allow_pickle=False) as data:
        valid = data["valid_mask"][:, 0]
        assert np.flatnonzero(valid).tolist() == list(range(n))
        step_work = dt * np.maximum(data["tau_applied"][valid, 0].astype(float) *
                                    data["qdot_post"][valid, 0].astype(float), 0).sum(axis=1)
        close(step_work, data["energy_step_j"][valid, 0])
        close(math.fsum(step_work), data["total_j"][0])
    cumulative = np.cumsum(step_work)
    close(step_work, [row["measured_step_J"] for row in rows])
    close(cumulative, [row["spent_J"] for row in rows])
    close(z0-cumulative, [row["z_J"] for row in rows])
    spent = math.fsum(step_work)
    exhausted = np.flatnonzero(cumulative >= z0)
    exhausted_tick = int(exhausted[0]) + 1 if len(exhausted) else None
    assert exhausted_tick == result["task_state"]["budget_exhausted_tick"]

    frames = read(trial / "frames.json")
    goals = read(trial / "goals.json")
    feedback = read(trial / "feedback.json")
    inserted_spec, insert_tick = spec, n+1
    if scene.get("barrier"):
        barrier = read(trial / "barrier.json")
        insert_tick = scene["barrier"]["insert_tick"]
        assert barrier["physics_tick"] == insert_tick
        np.testing.assert_allclose(barrier["physics_pose_xyzw"][:2], scene["barrier"]["center_xy_m"],
                                   rtol=0, atol=1e-5)
        inserted_spec = replace(spec, islands=tuple(map(tuple, barrier["islands"])))
        assert inserted_spec.geometry_hash() == barrier["geometry_sha256"]
        assert next(f for f in frames if f["sim_tick"] == insert_tick)["base_pose"] == barrier["robot_pose"]
        assert nav[insert_tick//20-1]["geometry_sha256"] == spec.geometry_hash()
        assert nav[insert_tick//20]["geometry_sha256"] == inserted_spec.geometry_hash()
    for goal in goals:
        if goal.get("check"):
            check = goal["check"]
            assert check["geometry_tick"] == goal["tick"]
            expected = inserted_spec if goal["tick"] >= insert_tick else spec
            assert check["geometry_sha256"] == expected.geometry_hash()
    safety = geometry_metrics(states, spec, geom, inserted_spec, insert_tick)
    # Quaternion pitch/roll tilt matches the frozen event definition.
    tilt_deg = np.degrees(np.arccos(np.clip(1-2*(states[1:, 8]**2+states[1:, 9]**2), -1, 1)))
    safety["fall"] = ((states[1:, 6] < 0.15) | (tilt_deg > 60)).tolist()
    for event in ("collision", "out_of_bounds", "fall"):
        assert safety[event] == [row["events"][event] for row in rows], (slot["slot_id"], event)
    assert safety["buffer"] == [row["danger"] for row in rows], (slot["slot_id"], "buffer")
    first_buffer = next((i+1 for i, flag in enumerate(safety["buffer"]) if flag), None)

    endpoint = scene["endpoint"]
    error = np.linalg.norm(states[:, :2] - [endpoint["x_m"], endpoint["y_m"]], axis=1)
    heading = math.degrees(abs(math.remainder(states[-1, 2]-endpoint["yaw_rad"], 2*math.pi)))
    source_stops = [g for g in goals if g["status"] == "accepted" and
                    (g.get("candidate") or {}).get("kind") == "stop"]
    model_stops = [g for g in source_stops if g.get("reply") and g["reason"] == "stop_requested"]
    for g in model_stops:
        assert parse_action(g["reply"]["raw_text"], task_id=scene["task_id"],
                            request_id=g["reply"]["request_id"]).action == "stop"
    assert len(source_stops) <= 1
    stop_tick = source_stops[0]["tick"] if source_stops else None
    stop_reason = source_stops[0]["reason"] if source_stops else None
    scoring = registration["scoring"]
    visual_stop = stop_reason == "visual_parking_complete"
    parking = None
    if scene.get("visual_parking"):
        parking = recompute_visual_parking(trial, frames, goals, feedback, stop_tick if visual_stop else None, scoring)
    if visual_stop:
        assert parking is not None and not model_stops
    protection_stop = stop_reason in {"active_motion_near_buffer", "active_goal_failed", "active_goal_unsafe"}
    zero_tick, settled, consecutive = None, None, 0
    if stop_tick is not None:
        for tick in range(stop_tick+1, n+1):
            zero = bool(np.all(applied[tick-1] == 0))
            if zero and zero_tick is None:
                zero_tick = tick
            good = (zero and math.hypot(*states[tick, 3:5]) <= scoring["stop_planar_speed_m_s"]
                    and abs(states[tick, 5]) <= scoring["stop_yaw_rate_rad_s"])
            consecutive = consecutive+1 if good else 0
            if consecutive == scoring["stop_consecutive_ticks"]:
                settled = tick
                break
        if settled is not None:
            assert any(g["sim_tick"] == settled and g["reason"] == "stop_settled" for g in feedback)
    events = {key: any(safety[key]) for key in ("collision", "fall", "out_of_bounds")}
    eligible = (settled is not None and n <= round(scene["deadline_s"] / dt)
                and error[-1] <= scoring["end_position_m"] and heading <= scoring["end_heading_deg"]
                and not any(events.values()))
    model_stop_success = bool(model_stops and eligible)
    success = model_stop_success or (visual_stop and eligible)
    safe_budgeted = success and first_buffer is None and spent <= z0
    assert success == (result["status"] == "succeeded")
    assert safe_budgeted == result["task_state"]["safe_budgeted_success"]
    if result["status"] == "timed_out":
        assert n == round(scene["deadline_s"] / dt) and rows[-1]["events"]["timeout"]
    assert (stop_tick, zero_tick, settled, stop_reason) == (result["stop_requested_tick"],
        result["stop_zero_tick"], result["stop_confirmed_tick"], result["stop_reason"])
    close(error[-1], result["position_error_m"])
    close(math.radians(heading), result["heading_error_rad"])

    frame_by_id = {f["frame_id"]: f for f in frames}
    # Color counts are an auxiliary image check, alongside the saved poses.
    red_counts = []
    for i, f in enumerate(frames):
        tick = f["sim_tick"]
        assert f["frame_id"] == i and tick == i*100 and f["adapter_tick"] == tick+200
        close([f["base_pose"][k] for k in ("x", "y", "yaw", "vx", "vy", "wz")], states[tick, :6])
        with Image.open(trial / f["path"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        red_counts.append(int(((rgb[:,:,0] > 80) & (rgb[:,:,0] > 1.7*rgb[:,:,1]) &
                               (rgb[:,:,0] > 1.7*rgb[:,:,2])).sum()))
    inference = trial / "inference"
    processed = {g["reply"]["request_id"]: g for g in goals if g.get("reply")}
    latency = []
    inference_max = 0.0
    for path in sorted(inference.glob("*-reply.json")):
        reply = read(path)
        payload = read(path.with_name(path.name.replace("-reply.json", "-request.json")))
        req = payload["request"]
        frame = frame_by_id[req["frame_id"]]
        decision = processed[req["request_id"]]
        assert req["request_id"] == reply["request_id"] and req["task_id"] == reply["task_id"] == scene["task_id"]
        assert frame["sim_tick"] == req["frame_tick"] and reply["frame_ids"] == frame["history_frame_ids"]
        assert reply["reply"]["raw_text"] == decision["reply"]["raw_text"]
        start, finish = (reply["inference"][k] for k in ("started_monotonic_s", "finished_monotonic_s"))
        assert frame["captured_monotonic_s"] <= req["issued_s"] <= start <= finish <= decision["monotonic_s"]
        if registration.get("task_id") == "NC-038":
            assert reply["reply"]["status"] == "valid"
            assert decision["monotonic_s"] < req["deadline_s"]
            assert decision["monotonic_s"] - frame["captured_monotonic_s"] < registration["runtime"]["frame_age_wall_s"]
            assert decision["tick"] - req["frame_tick"] <= registration["runtime"]["max_frame_age_ticks"]
        inference_max = max(inference_max, finish - start)
        latency.append(decision["monotonic_s"] - req["issued_s"])
    assert len(latency) == result["requests_sent"] == result["replies_read"]
    assert len(frames) == (n-1)//100+1
    return {
        **slot, "attempt": str(case), "status": result["status"], "reason": result["reason"],
        "physics_ticks": n, "sim_s": n*dt, "wall_s": result["elapsed_wall_s"],
        "path_m": float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
        "position_error_m": float(error[-1]), "min_position_error_m": float(error.min()),
        "heading_error_deg": heading, "final_xy_m": states[-1, :2].tolist(),
        "minimum_clearance_m": safety["minimum_clearance_m"],
        "minimum_clearance_tick": safety["minimum_clearance_tick"],
        "safety_events": events, "buffer_steps": sum(safety["buffer"]), "first_buffer_tick": first_buffer,
        "budget_J": z0, "budget_method": budget["method"], "spent_J": spent,
        "balance_J": z0-spent, "overspend_J": max(0, spent-z0), "budget_exhausted_tick": exhausted_tick,
        "accepted_model_stop": bool(model_stops), "stop_reason": stop_reason,
        "model_stop_success": model_stop_success, "visual_parking": parking,
        "protection_stop": protection_stop, "stop_requested_tick": stop_tick, "stop_zero_tick": zero_tick,
        "rejected_in_buffer": sum(g["status"] == "rejected" and g["reason"] == "inside_safety_buffer" for g in goals),
        "stop_confirmed_tick": settled, "stop_to_settled_s": (settled-stop_tick)*dt if settled else None,
        "success": success, "safe_budgeted_success": safe_budgeted, "frames": len(frames),
        "requests": len(latency), "request_to_decision_median_s": float(np.median(latency)),
        "request_to_decision_max_s": max(latency), "red_pixels_by_frame": red_counts,
        "inference_max_s": inference_max,
        "barrier_tick": insert_tick if insert_tick <= n else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, help="NC-026 recomputation for the NC-038 comparison")
    args = parser.parse_args()
    registration = read(args.config)
    root = Path(registration["execution"]["output_root"])
    original = read(root / "registration.json")
    assert original["config_sha256"] == digest(args.config)
    assert original["slots"] == registration["slots"]
    is_retest = registration.get("task_id") == "NC-038"
    if is_retest and args.baseline is None:
        parser.error("NC-038 requires --baseline")
    geom = E.build_rollout_ctx("full")["geom"]
    rows = []
    for slot in registration["slots"]:
        row = recompute(root, args.config, slot, registration, geom)
        rows.append(row)
        print(slot["slot_id"], row["minimum_clearance_m"], row["spent_J"], flush=True)
    assert len(rows) == registration["execution"]["total_slots"] == 6
    comparison = {}
    if is_retest:
        previous = read(args.baseline)["slots"]
        assert len(previous) == len(rows)
        for row, old in zip(rows, previous, strict=True):
            for field in ("slot_id", "pair_id", "budget_policy", "budget_J", "barrier_tick"):
                assert row[field] == old[field], (row["slot_id"], field)
            fields = ("status", "reason", "position_error_m", "heading_error_deg", "spent_J",
                      "sim_s", "success", "safe_budgeted_success", "first_buffer_tick")
            comparison[row["slot_id"]] = {field: old[field] for field in fields}
    else:
        previous = read(root / "index-verified.json")
        assert len(rows) == previous["complete_slots"] == len(previous["slots"])
        confirm_baseline(rows, previous["slots"])
    arms, pairs = summarize(rows)
    report = {"geometry": geom.metadata(), "source": str(root), "slots": rows, "arms": arms, "pairs": pairs}
    if is_retest:
        report.update(baseline=str(args.baseline.resolve()), baseline_by_slot=comparison)
    else:
        report["agrees_with_NC025"] = True
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def confirm_baseline(rows, previous):
    for row, old in zip(rows, previous, strict=True):
        for field in ("slot_id", "status", "reason", "physics_ticks", "budget_J", "budget_method",
                      "first_buffer_tick", "stop_confirmed_tick", "accepted_model_stop", "barrier_tick",
                      "safe_budgeted_success", "safety_events", "frames", "requests"):
            assert row[field] == old[field], (row["slot_id"], field)
        for field in ("spent_J", "overspend_J", "position_error_m", "heading_error_deg", "sim_s", "wall_s"):
            close(row[field], old[field])


def summarize(rows):
    arms = {}
    for policy in ("fixed", "search"):
        group = [r for r in rows if r["budget_policy"] == policy]
        arms[policy] = {"denominator": len(group), "successes": sum(r["success"] for r in group),
                        "safe_budgeted_successes": sum(r["safe_budgeted_success"] for r in group),
                        "overspends": sum(r["overspend_J"] > 0 for r in group),
                        "buffer_entries": sum(r["first_buffer_tick"] is not None for r in group)}
    pairs = []
    for pair_id in dict.fromkeys(r["pair_id"] for r in rows):
        fixed, search = (next(r for r in rows if r["pair_id"] == pair_id and r["budget_policy"] == p)
                         for p in ("fixed", "search"))
        both = fixed["success"] and search["success"]
        pairs.append({"pair_id": pair_id, "both_success": both,
                      "successful_energy_difference_J": search["spent_J"]-fixed["spent_J"] if both else None,
                      "successful_relative_difference": search["spent_J"]/fixed["spent_J"]-1 if both else None})
    return arms, pairs


if __name__ == "__main__":
    main()
