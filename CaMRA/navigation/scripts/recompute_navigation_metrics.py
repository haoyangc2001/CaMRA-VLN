"""Read-only audit of the frozen NAV-045 and NAV-047 physical comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import math
from pathlib import Path
from statistics import NormalDist, mean

from audit_nav045_clean import verify_slot
from nav067_runtime import persist
from nav067_sources import E, NAV, ROOT, load, sha
from prepare_nav043_tiger12_pair import pinned_json
import run_nav045_clean as clean


PREREG = NAV / "config/experiment_prereg_v1.json"
PERTURBED = NAV / "config/nav047_perturbed_lock_v1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proportion(count, denominator, confidence):
    interval = None
    if denominator:
        p = count / denominator
        z = NormalDist().inv_cdf((1 + confidence) / 2)
        scale = 1 + z ** 2 / denominator
        midpoint = (p + z ** 2 / (2 * denominator)) / scale
        half_width = z * math.sqrt(p * (1 - p) / denominator
                                   + z ** 2 / (4 * denominator ** 2)) / scale
        interval = [max(0., midpoint - half_width), min(1., midpoint + half_width)]
    return {"count": count, "denominator": denominator,
            "value": count / denominator if denominator else None, "wilson": interval}


def summarize(rows, confidence):
    driven = [r for r in rows if r["status"] == "REVIEWED"]
    successes = [r for r in driven if r["goal_reached"]]
    rejected = sum(r["status"] == "REJECTED" for r in rows)
    business = len(driven) + rejected
    budgets = [r["budget_J"] for r in driven]
    costs = [r["measured_J"] for r in driven]
    return {
        "planned": len(rows), "business": business, "driven": len(driven),
        "rejected": rejected, "missing": len(rows) - business,
        "physical_failures": len(driven) - len(successes),
        "labels": {label: sum(r["label"] == label for r in driven)
                   for label in sorted({r["label"] for r in driven})},
        "SR": proportion(len(successes), business, confidence),
        "CR": proportion(sum(r["collision"] for r in driven), business, confidence),
        "BVR": proportion(sum(r["overspend_J"] > 0 for r in driven), len(driven), confidence),
        "outside_common_buffer": sum(not r["scored_danger_ticks"] for r in successes),
        "actor_internal_danger": sum(bool(r["actor_danger_ticks"]) for r in driven),
        "safe_within_budget": sum(r["safe_within_budget"] for r in driven),
        "nominal_model_cost_uncalculable": sum(r["model_cost_J"] is None for r in driven),
        "mean_budget_J": mean(budgets) if budgets else None,
        "mean_overspend_J": mean(r["overspend_J"] for r in driven) if driven else None,
        "mean_work_J": mean(costs) if costs else None,
        "mean_success_work_J": mean(r["measured_J"] for r in successes) if successes else None,
        "MC_m": min((r["boundary_or_obstacle_clearance_m"] for r in driven), default=None),
    }


def model_cost(trial, context, steps, budget):
    cm = context["cm"]
    cm.reset()
    nominal, adjusted = 0., 0.
    first_exhaustion = None
    for i, row in enumerate(load(trial / "navigation.json")):
        ticks = min(20, steps - 20 * i)
        command = row["command"][0]
        inside, _ = cm.model.in_domain([command, command])
        if not inside:
            return {"nominal_cost_J": None, "model_cost_J": None,
                    "model_budget_first_negative_tick": None,
                    "model_cost_reason": "applied_command_outside_domain"}
        record = cm.step(command)
        step_cost = record.cost_model_J / 20
        for tick in range(1, ticks + 1):
            if first_exhaustion is None and adjusted + step_cost * tick > budget:
                first_exhaustion = 20 * i + tick
        nominal += record.cost_nom_J * ticks / 20
        adjusted += step_cost * ticks
    return {"nominal_cost_J": nominal, "model_cost_J": adjusted,
            "model_budget_first_negative_tick": first_exhaustion}


def audit_map(job):
    split, lock, prereg, map_row, slots, prior, applications = job
    mid = map_row["map_id"]
    output = Path(lock["output_root"])
    contexts = {method: E.build_rollout_ctx(method) for method in lock["methods"]}
    attempts = []
    for slot in slots:
        mode, method, profile = (slot[k] for k in ("mode", "method", "profile"))
        key = (mid, profile, mode, method)
        previous = prior[key]
        if split == "final_clean":
            found = [output / mid] if (output / mid).is_dir() else []
            registered = found
        else:
            registered = [app for app in applications if app.parent.name == mid
                          and slot in load(app / "STARTED.json")["slots"]]
            found = [app / slot["id"] for app in registered if (app / slot["id"]).exists()]
        require(len(found) <= 1, f"multiple attempts for {key}")
        row = {**slot, "level": map_row["level"], "map_seed": map_row["seed"],
               "applications": [str(app) for app in registered],
               "attempts": [str(root / mode / method) for root in found]}
        if found and (trial := found[0] / mode / method).joinpath("result.json").is_file():
            rebuilt = verify_slot(found[0], map_row, prereg, contexts[method],
                                  mode, method, lock["execution_horizon_s"])
            for name, value in rebuilt.items():
                require(previous.get(name) == value, f"saved review mismatch: {key}, {name}")
            row.update(rebuilt)
            decision = load(trial / "decision.json")
            row["critic_decision"] = decision.get("decision")
            row["nominal_rollout_feasible"] = None
            if rebuilt["status"] == "REVIEWED":
                steps, budget = (rebuilt[k] for k in ("physics_steps", "budget_J"))
                row.update(model_cost(trial, contexts[method], steps, budget))
                observations = load(trial / "substeps.json")
                row["actual_budget_first_negative_tick"] = next(
                    (r["physics_tick"] for r in observations if r["z_J"] < 0), None)
                row["first_event_ticks"] = {
                    name: next((r["physics_tick"] for r in observations if r["events"][name]), None)
                    for name in observations[-1]["events"]
                }
        else:
            require(previous["status"] == "MISSING", f"previously audited data missing: {key}")
            row.update(status="MISSING", reason=previous["reason"])
        attempts.append(row)
    print(split, mid, len(attempts), flush=True)
    return attempts


def audit_split(executor, lock_path, report_path, prereg, statistics):
    lock = pinned_json(lock_path)
    output = Path(lock["output_root"])
    lock_sha = sha(lock_path)
    previous = load(report_path)
    require(load(output / "OWNER.json")["lock_sha256"] == previous["lock_sha256"] == lock_sha,
            f"lock does not match saved output: {output}")
    split = lock["split"]
    profiles = lock["profiles"] if split == "final_perturbed" else [lock["profile"]]
    maps = {r["map_id"]: r for r in lock["maps"]}

    def slot_key(row):
        return row["map_id"], row.get("profile", lock.get("profile")), row["mode"], row["method"]

    expected = set(product(maps, profiles, lock["modes"], lock["methods"]))
    prior = {slot_key(r): r for r in previous["slots"]}
    require(set(prior) == expected and len(prior) == len(previous["slots"]),
            f"saved report does not match registered slots: {split}")
    if split == "final_perturbed":
        slots = lock["slots"]
        applications = sorted(app for mid in maps for app in (output / mid).glob("app-*"))
        require(set(map(str, applications)) == previous["applications"].keys(),
                "perturbed application index mismatch")
    else:
        slots = [{"map_id": m, "profile": p, "mode": b, "method": a}
                 for m, p, b, a in product(maps, profiles, lock["modes"], lock["methods"])]
        applications = []
        require(len(slots) == lock["slots"], "clean slot count mismatch")
    require({slot_key(r) for r in slots} == expected and len(slots) == len(expected),
            f"incomplete or duplicate registered slots: {split}")
    jobs = [(split, lock, prereg, row, [s for s in slots if s["map_id"] == mid],
             {key: value for key, value in prior.items() if key[0] == mid}, applications)
            for mid, row in maps.items()]
    rows = [row for batch in executor.map(audit_map, jobs) for row in batch]
    groups = {}
    paired = {}
    confidence = statistics["confidence_level"]
    for mode in lock["modes"]:
        groups[mode] = {}
        for method in lock["methods"]:
            sample = [r for r in rows if (r["mode"], r["method"]) == (mode, method)]
            groups[mode][method] = {
                "all": summarize(sample, confidence),
                "by_map": {m: summarize([r for r in sample if r["map_id"] == m], confidence)
                           for m in maps},
                "by_profile": {p: summarize([r for r in sample if r["profile"] == p], confidence)
                               for p in profiles},
            }
        matches = []
        indexed = {(r["map_id"], r["profile"], r["method"]): r for r in rows if r["mode"] == mode}
        for mid, profile in product(maps, profiles):
            full, base = (indexed[mid, profile, method] for method in ("full", "uncalibrated"))
            if all(r["status"] == "REVIEWED" and r["goal_reached"] for r in (full, base)):
                matches.append({"map_id": mid, "profile": profile,
                                "full_minus_uncalibrated_J": full["measured_J"] - base["measured_J"]})
        paired[mode] = {
            "registered_pairs": len(maps) * len(profiles), "both_arrived": len(matches),
            "mean_difference_J": mean(r["full_minus_uncalibrated_J"] for r in matches) if matches else None,
            "pairs": matches,
        }
    return {"lock_sha256": lock_sha, "original_review_sha256": sha(report_path),
            "groups": groups, "paired_success_work": paired, "slots": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    clean.require_host()
    require(not args.output.exists(), "output already exists")
    plan = load(ROOT / "doc/plan/20261109_camra_navigation_implementation.json")
    require(clean.next_ready(plan) == "NAV-049", "NAV-049 must be the next eligible task")
    lock, prereg, _ = clean.context(released=False, load_nets=False)
    perturbed = pinned_json(PERTURBED)
    statistics = load(PREREG)["statistics"]
    require(perturbed["statistics"] == statistics and lock["models"] == perturbed["models"],
            "formal comparisons do not share the same statistics or fixed candidates")
    for name, pin in perturbed["sources"].items():
        require(sha(ROOT / name) == pin, f"frozen input changed: {name}")
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        splits = {
            split: audit_split(executor, path, NAV / "reports" / name, prereg, statistics)
            for split, path, name in (
                ("final_clean", clean.LOCK, "clean_comparison.json"),
                ("final_perturbed", PERTURBED, "perturbed_comparison.json"),
            )
        }
    persist(args.output, {
        "task": "NAV-049", "script_sha256": sha(__file__), "statistics": statistics,
        "scope": "Separate frozen physical comparisons; no new nominal execution or critic inference.",
        "intervals": {
            "proportions": "Preregistered Wilson bounds are descriptive; repeated profiles within a map are correlated.",
            "continuous_training_seed_bootstrap": None,
            "reason": "One fixed training seed per method; between-seed variability is unidentified.",
            "paired_comparison": "Descriptive within-map/profile differences among pairs where both arrived.",
        },
        "candidate_seeds": {model["variant"]: model["seed"] for model in lock["models"]},
        "nominal_feasibility": "No independent nominal rollout in the physical locks. Critic decisions and applied-command model costs are reported directly; nominal rollout feasibility remains null.",
        "minimum_clearance": "Frozen conservative footprint-radius clearance from 200 Hz post-step poses; swept geometry checks feed collision and buffer-entry counts.",
        "splits": splits,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
