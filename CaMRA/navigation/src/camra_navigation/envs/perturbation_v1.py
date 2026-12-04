"""Apply registered v2 profiles around the unchanged direct physics loop."""
from __future__ import annotations

import copy

import numpy as np
import torch

from camra_calibration.profiles import AppliedProfile, TRAINING_OBS_NOISE

# Match the frozen v2 calibration's inertia readback tolerance.
INERTIA_ATOL = 1e-6


def verify_snapshot(actual, expected):
    for field in ("materials", "masses_kg", "noise"):
        if actual[field] != expected[field]:
            raise ValueError(f"perturbation leaked into {field}")
    measured = np.asarray(actual["inertias"])
    reference = np.asarray(expected["inertias"])
    if measured.shape != reference.shape or not np.allclose(
            measured, reference, rtol=0., atol=INERTIA_ATOL):
        raise ValueError("perturbation leaked into inertias")


class PolicyNoise:
    """Switch the native Isaac observation noise at episode boundaries."""

    def __init__(self, manager):
        names = manager.active_terms["policy"]
        terms = manager._group_obs_term_cfgs["policy"]
        self.terms = dict(zip(names, terms, strict=True))
        self.native_noise = {name: term.noise for name, term in self.terms.items()
                             if term.noise is not None}
        actual = {name: (cfg.n_min, cfg.n_max) for name, cfg in self.native_noise.items()}
        if actual != TRAINING_OBS_NOISE:
            raise ValueError("runtime v2 policy noise differs from the registered profile")
        self.evidence = {}
        self.configure(None)

    def configure(self, expected):
        if expected is not None and expected != TRAINING_OBS_NOISE:
            raise ValueError("unknown v2 noise profile")
        self.evidence = {}
        for name, term in self.terms.items():
            term.noise = None
            if expected is not None and name in self.native_noise:
                native = self.native_noise[name]
                term.noise = copy.copy(native)
                term.noise.func = self._observe(name, native.func)
        return self.active_ranges()

    def active_ranges(self):
        return {name: [term.noise.n_min, term.noise.n_max]
                for name, term in self.terms.items() if term.noise is not None}

    def _observe(self, name, native):
        def record(values, cfg):
            if name in self.evidence:
                return native(values, cfg)
            original = values.clone()
            noisy = native(values, cfg)
            difference = noisy - original
            self.evidence[name] = {
                "min": float(difference.min()),
                "max": float(difference.max()),
                "changed": bool(torch.any(difference != 0)),
            }
            return noisy

        return record


class Perturbation:
    """Keep one episode's explicit profile, readbacks and measured-window pushes."""

    def __init__(self, robot, noise, clean, apply_friction, apply_mass, apply_push):
        if clean.profile_id != "clean" or clean.check_invariants():
            raise ValueError("a registered clean baseline is required")
        self.robot = robot
        self.noise = noise
        self.clean = clean
        self.apply_friction = apply_friction
        self.apply_mass = apply_mass
        self.apply_push = apply_push
        self.profile = clean
        self.pushes = []
        self.next_push = 0
        self.restore()
        self.baseline = self.snapshot()

    def snapshot(self):
        view = self.robot.root_physx_view
        return {
            "materials": view.get_material_properties()[0].tolist(),
            "masses_kg": view.get_masses()[0].tolist(),
            "inertias": view.get_inertias()[0].tolist(),
            "noise": self.noise.active_ranges(),
        }

    def restore(self):
        self.set_profile(self.clean)

    def verify_clean(self):
        actual = self.snapshot()
        verify_snapshot(actual, self.baseline)
        if self.noise.evidence or self.pushes or self.next_push:
            raise ValueError("perturbation state leaked into the clean reset")
        return actual

    def set_profile(self, profile: AppliedProfile):
        if profile.check_invariants():
            raise ValueError("profile violates the registered v2 conditions")
        friction = self.apply_friction(self.robot, [0], profile.friction, profile.restitution)
        mass = self.apply_mass(self.robot, [0], profile.added_mass_kg)
        if not friction["ok"] or not mass["ok"]:
            raise ValueError("v2 material or mass readback does not match the profile")
        noise = self.noise.configure(profile.obs_noise)
        self.profile = profile
        self.pushes = []
        self.next_push = 0
        return {"friction": friction, "mass": mass, "noise": noise,
                "actual": self.snapshot()}

    def before_policy(self, measured_tick):
        """Use the v2 50 Hz midpoint rule on the 200 Hz measurement clock."""
        events = self.profile.push_events
        if self.next_push == len(events):
            return
        time_s = measured_tick * .005
        scheduled_s, vx, vy = events[self.next_push]
        if scheduled_s > time_s + .01:
            return
        before = self.robot.root_physx_view.get_root_velocities()[0].clone()
        proof = self.apply_push(self.robot, 0, vx, vy)
        after = self.robot.root_physx_view.get_root_velocities()[0].clone()
        expected = before.new_tensor([vx, vy, 0., 0., 0., 0.])
        actual = after - before
        self.pushes.append({**proof, "scheduled_s": scheduled_s, "tick": measured_tick,
                            "velocity_before": before.tolist(), "velocity_after": after.tolist(),
                            "velocity_change": actual.tolist()})
        if not proof["ok"] or not torch.allclose(actual, expected, atol=1e-4, rtol=0.):
            raise ValueError("applied root velocity change does not match the v2 push")
        self.next_push += 1
