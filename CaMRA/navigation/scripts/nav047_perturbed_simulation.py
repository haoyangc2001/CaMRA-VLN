"""Run paired NAV-047 slots with the verified NAV-046 Isaac setup."""
import sys

from audit_nav043_exploration import review_runtime
from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps.scene_adapter import build_scene
from nav045_clean_simulation import run_trial
from nav046_perturbed_simulation import ProfiledTrial
from nav067_collider_readback import read_box, read_ground
from nav067_sources import NAV, load, write_new


def simulate(config, row, slots, out, prereg, nets, device):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import unitree_rl_lab.tasks  # noqa: F401
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPlaneTerrainCfg
    from unitree_rl_lab.utils.external_command import DEFAULT_LIMITS, ExternalCommandWrapper
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
    from camra_calibration.profiles import sample_applied
    from camra_navigation.envs.clean_v3 import configure_clean, IsaacSubstepAdapter
    from camra_navigation.envs.perturbation_v1 import PolicyNoise, Perturbation
    from camra_navigation.evaluation.recorder import NavEnergyRecorder, offline_recompute

    sys.path.insert(0, str(NAV.parent / "calibration/sim"))
    from profiles_sim import apply_friction, apply_mass, apply_push, configure_env_for_profile

    horizon = config["execution_horizon_s"]
    spec = MapSpec.from_dict(row["spec"])
    layout = build_scene(spec, 0, 1)
    if (spec.geometry_hash() != row["geometry_hash"] or spec.to_dict() != row["spec"]
            or layout.as_dict() != row["scene"]):
        raise ValueError("formal perturbation map identity mismatch")
    seed = row["seed"]
    clean = sample_applied("clean", seed, horizon)
    combined = sample_applied("combined", seed, horizon)

    cfg = parse_env_cfg("CaMRA-Go2-Velocity", device=device, num_envs=1,
                        use_fabric=True, entry_point_key="env_cfg_entry_point")
    cfg.seed = seed
    cfg.episode_length_s = horizon + 1.
    # Isaac discards native noise terms at initialization if corruption is disabled.
    # Keep their definitions available, then switch them off before the first reset.
    setup = configure_clean(cfg, configure_env_for_profile, combined)
    tile = float(layout.env_spacing_m)
    gen = cfg.scene.terrain.terrain_generator
    gen.size, gen.num_rows, gen.num_cols, gen.border_width = (tile, tile), 1, 1, 1.
    gen.sub_terrains = {"flat": MeshPlaneTerrainCfg(size=(tile, tile))}
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.env_spacing = tile
    material = cfg.scene.terrain.physics_material
    material.static_friction, material.dynamic_friction, material.restitution = 1., 1., 0.
    boxes = [*layout.wall_boxes, *layout.island_boxes]
    for index, box in enumerate(boxes):
        setattr(cfg.scene, f"nav_box_{index}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/nav_box_{index}",
            spawn=sim_utils.CuboidCfg(
                size=(box.size_x, box.size_y, box.height),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(box.center_x, box.center_y, box.z_center), rot=box.quat_wxyz)))
    raw = gym.make("CaMRA-Go2-Velocity", cfg=cfg)
    try:
        env = ExternalCommandWrapper(raw, limits=DEFAULT_LIMITS, enforce_limits=True, on_reset="zero")
        u = raw.unwrapped
        noise = PolicyNoise(u.observation_manager)
        env.reset()
        policy = torch.jit.load(config["controller"]["bundle"] + "/exported/policy.pt", map_location=device).eval()
        low = IsaacSubstepAdapter(env, policy, map_center=layout.map_center)
        disturbance = Perturbation(low.robot, noise, clean, apply_friction, apply_mass, apply_push)
        baseline = disturbance.set_profile(clean)
        stage = u.sim.stage
        runtime = {
            "config": {**setup, "profile_id": "clean", "obs_corruption_enabled": False, "obs_noise": None},
            "initialization_config": setup,
            "event_modes": u.event_manager.available_modes,
            "event_terms": u.event_manager.active_terms,
            "friction": baseline["friction"], "mass": baseline["mass"],
            "clean_baseline": baseline["actual"],
            "physics_dt_s": u.sim.get_physics_dt(), "decimation": u.cfg.decimation,
            "scene": layout.as_dict(), "actual_origins": low.origins.tolist(),
            "ground_material": {"static": 1., "dynamic": 1., "restitution": 0.},
            "ground_material_usd_readback": [
                {**proof, "static_dynamic_restitution": proof["values"]}
                for proof in read_ground(stage, cfg.scene.terrain.prim_path)],
            "colliders": [
                {**proof, "position_error_m": proof["errors"]["physx_position_m"],
                 "enabled_collision_prims": [proof["cube_path"]]}
                for index, box in enumerate(boxes)
                for proof in [read_box(stage, u.scene[f"nav_box_{index}"], box, low.origins, 0)]],
        }
        write_new(out / "runtime.json", runtime)
        runtime = load(out / "runtime.json")
        review_runtime(runtime, {"map_id": spec.map_id})
        completed = []
        for slot in slots:
            mode, method = slot["mode"], slot["method"]
            profile = sample_applied(slot["profile"], seed, horizon)
            if profile.to_dense_dict() != row["profiles"][slot["profile"]]:
                raise ValueError("disturbance differs from the frozen descriptor")
            root = out / slot["id"]
            trial = root / mode / method
            trial.mkdir(parents=True)
            write_new(root / "runtime.json", runtime)
            write_new(root / "SLOT.json", slot)
            # Start each paired rollout with the same seed for native observation noise.
            torch.manual_seed(seed)
            adapter = ProfiledTrial(low, disturbance, profile, trial)
            print("SLOT_STARTED", slot["id"], flush=True)
            try:
                run_trial(adapter, spec, row, trial, prereg, nets[method], method, mode,
                          device, horizon, NavEnergyRecorder, offline_recompute)
            finally:
                if adapter.warmup_noise is None:
                    # A rejected budget does not enter the navigation window.
                    adapter.warmup_noise = disturbance.noise.evidence
                    disturbance.noise.evidence = {}
                adapter.save_evidence()
            completed.append(slot["id"])
            print("SLOT_SAVED", slot["id"], flush=True)
    finally:
        raw.close()
    write_new(out / "FINISHED.json", {"map_id": spec.map_id, "slots": completed})
