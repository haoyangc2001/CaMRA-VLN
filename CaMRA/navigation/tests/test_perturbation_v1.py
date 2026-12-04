"""Exercise profile switching and measured-window pushes without opening Isaac."""
from types import SimpleNamespace

import pytest
import torch

from camra_calibration.profiles import TRAINING_OBS_NOISE, sample_applied
from camra_navigation.envs.perturbation_v1 import Perturbation, PolicyNoise


def make_noise():
    def add_offset(values, cfg):
        return values + cfg.n_max * .5

    configs = [SimpleNamespace(noise=SimpleNamespace(n_min=lo, n_max=hi, func=add_offset))
               for lo, hi in TRAINING_OBS_NOISE.values()]
    return PolicyNoise(SimpleNamespace(active_terms={"policy": list(TRAINING_OBS_NOISE)},
                                       _group_obs_term_cfgs={"policy": configs}))


@pytest.fixture
def disturbance():
    view = SimpleNamespace(materials=torch.zeros(1, 2, 3), masses=torch.ones(1, 2),
                           inertias=torch.ones(1, 2, 9), velocity=torch.zeros(1, 6))
    for field, name in (("materials", "material_properties"), ("masses", "masses"),
                        ("inertias", "inertias"), ("velocity", "root_velocities")):
        setattr(view, f"get_{name}", lambda field=field: getattr(view, field))

    def friction(robot, ids, value, restitution):
        view.materials[ids] = torch.tensor([value, value, restitution])
        return {"ok": True}

    def mass(robot, ids, delta):
        view.masses[ids, 0] = 1. + delta
        view.inertias[ids, 0] = 1. + delta
        return {"ok": True}

    def push(robot, env_id, vx, vy):
        view.velocity[env_id, :2] += torch.tensor([vx, vy])
        return {"ok": True}

    return Perturbation(SimpleNamespace(root_physx_view=view), make_noise(),
                        sample_applied("clean", 100, 90.), friction, mass, push)


def test_combined_to_clean_restores_material_mass_noise_and_pending_push(disturbance):
    combined = sample_applied("combined", 100, 90.)
    applied = disturbance.set_profile(combined)
    assert applied["actual"]["masses_kg"] != disturbance.baseline["masses_kg"]
    assert applied["actual"]["materials"] != disturbance.baseline["materials"]
    for name, term in disturbance.noise.terms.items():
        term.noise.func(torch.zeros(1, 3), term.noise)
        assert disturbance.noise.evidence[name]["changed"]
    disturbance.restore()
    assert disturbance.verify_clean() == disturbance.baseline
    assert all(term.noise is None for term in disturbance.noise.terms.values())
    disturbance.before_policy(2000)
    assert disturbance.pushes == []


def test_push_is_applied_at_first_due_policy_boundary_only(disturbance):
    profile = sample_applied("push_only", 100, 90.)
    disturbance.set_profile(profile)
    scheduled, vx, vy = profile.push_events[0]
    tick = next(i for i in range(0, 2000, 4) if i * .005 + .01 >= scheduled)
    disturbance.before_policy(tick - 4)
    assert disturbance.pushes == []
    disturbance.before_policy(tick)
    disturbance.before_policy(tick + 4)
    assert len(disturbance.pushes) == 1
    proof = disturbance.pushes[0]
    assert proof["tick"] == tick
    assert proof["velocity_change"] == pytest.approx([vx, vy, 0., 0., 0., 0.])


def test_clean_verification_detects_material_leak(disturbance):
    view = disturbance.robot.root_physx_view
    view.materials[0, 0, 0] = .3
    with pytest.raises(ValueError, match="leaked"):
        disturbance.verify_clean()


def test_clean_verification_accepts_inertia_roundoff_and_detects_residue(disturbance):
    inertia = disturbance.robot.root_physx_view.inertias
    inertia[0, 1, 0] += 2e-7
    assert disturbance.verify_clean()["inertias"] != disturbance.baseline["inertias"]
    inertia[0, 1, 0] += 1e-4
    with pytest.raises(ValueError, match="inertias"):
        disturbance.verify_clean()
