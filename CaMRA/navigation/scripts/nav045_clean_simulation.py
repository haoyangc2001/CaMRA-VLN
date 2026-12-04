"""Run both frozen methods and budget modes on a registered clean map."""
import sys
from nav067_sources import E, NAV, write_new, sha
from evaluate_navigation_v2 import next_command
from nav043_budget import decide
from nav043_measured_budget import MeasuredNavigation, recorder_work

MODES = ('common_budget', 'method_selected_budget')
METHODS = ('uncalibrated', 'full')


from camra_navigation.maps.generator import MapSpec


def simulate(row, out, manifest, prereg, nets, device, horizon):
    import gymnasium as gym
    import numpy as np
    import torch
    import isaaclab_tasks  # noqa: F401
    import unitree_rl_lab.tasks  # noqa: F401
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPlaneTerrainCfg
    from unitree_rl_lab.utils.external_command import DEFAULT_LIMITS, ExternalCommandWrapper
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
    from camra_calibration.profiles import sample_applied
    # The existing clean profile implementation stays byte-for-byte unchanged.
    sys.path.insert(0, str(NAV.parent/'calibration/sim'))
    from profiles_sim import configure_env_for_profile, apply_friction, apply_mass
    from camra_navigation.envs.clean_v3 import configure_clean, IsaacSubstepAdapter, rigid_body_transform
    from camra_navigation.evaluation.recorder import NavEnergyRecorder, offline_recompute
    from camra_navigation.maps.scene_adapter import build_scene
    from pxr import Usd, UsdPhysics, UsdShade

    spec = MapSpec.from_dict(row['spec'])
    if spec.geometry_hash() != row['geometry_hash'] or spec.to_dict() != row['spec']:
        raise ValueError('runtime clean map identity mismatch')
    layout = build_scene(spec,0,1)
    if layout.as_dict() != row['scene']:
        raise ValueError('runtime scene identity mismatch')
    boxes = [*layout.wall_boxes,*layout.island_boxes]
    cfg = parse_env_cfg('CaMRA-Go2-Velocity',device=device,num_envs=1,
                        use_fabric=True,entry_point_key='env_cfg_entry_point')
    cfg.seed = 100
    cfg.episode_length_s = horizon + 1.
    applied = sample_applied('clean',100,duration_s=horizon)
    config_proof = configure_clean(cfg,configure_env_for_profile,applied)
    tile = float(layout.env_spacing_m)
    gen = cfg.scene.terrain.terrain_generator
    gen.size,gen.num_rows,gen.num_cols,gen.border_width = (tile,tile),1,1,1.
    gen.sub_terrains = {'flat':MeshPlaneTerrainCfg(size=(tile,tile))}
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.env_spacing = tile
    material = cfg.scene.terrain.physics_material
    material.static_friction,material.dynamic_friction,material.restitution = 1.,1.,0.
    for j,box in enumerate(boxes):
        setattr(cfg.scene,'nav_box_'+str(j),RigidObjectCfg(
            prim_path='{ENV_REGEX_NS}/nav_box_'+str(j),
            spawn=sim_utils.CuboidCfg(size=(box.size_x,box.size_y,box.height),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(box.center_x,box.center_y,box.z_center),rot=box.quat_wxyz)))
    raw = gym.make('CaMRA-Go2-Velocity',cfg=cfg)
    env = ExternalCommandWrapper(raw,limits=DEFAULT_LIMITS,enforce_limits=True,on_reset='zero')
    u = raw.unwrapped
    robot = u.scene['robot']
    v2 = torch.jit.load(manifest['binding']['controller']['bundle']+'/exported/policy.pt',map_location=device).eval()
    low = IsaacSubstepAdapter(env,v2,map_center=layout.map_center)
    env.reset()
    friction = apply_friction(robot,[0],applied.friction,applied.restitution)
    mass = apply_mass(robot,[0],applied.added_mass_kg)
    if not friction['ok'] or not mass['ok']:
        raise ValueError('clean material/mass readback failed')
    collider_proof=[]
    stage = u.sim.stage
    for j,box in enumerate(boxes):
        body = u.scene['nav_box_'+str(j)]
        p = rigid_body_transform(body)
        target=np.array([box.center_x+low.origins[0,0],box.center_y+low.origins[0,1],box.z_center])
        error=float(np.max(np.abs(p[:3]-target)))
        prim=stage.GetPrimAtPath('/World/envs/env_0/nav_box_'+str(j))
        enabled=[str(node.GetPath()) for node in Usd.PrimRange(prim)
                 if node.HasAPI(UsdPhysics.CollisionAPI) and
                 UsdPhysics.CollisionAPI(node).GetCollisionEnabledAttr().Get()]
        if error>1e-4 or not enabled:
            raise ValueError('actual map collider pose/enabled mismatch')
        collider_proof.append({'box':box.as_dict(),'position_error_m':error,'enabled_collision_prims':enabled})
    ground_materials=[]
    ground=stage.GetPrimAtPath(cfg.scene.terrain.prim_path)
    for node in Usd.PrimRange(ground):
        if not node.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bound,_=UsdShade.MaterialBindingAPI(node).ComputeBoundMaterial(materialPurpose='physics')
        if bound:
            api=UsdPhysics.MaterialAPI(bound.GetPrim())
            actual=[api.GetStaticFrictionAttr().Get(),api.GetDynamicFrictionAttr().Get(),
                    api.GetRestitutionAttr().Get()]
            if actual != [1.,1.,0.]:
                raise ValueError('actual ground material differs from fixed clean profile')
            ground_materials.append({'collision_prim':str(node.GetPath()),
                'material':str(bound.GetPath()),'static_dynamic_restitution':actual})
    if not ground_materials:
        raise ValueError('actual ground material evidence missing')
    runtime={'config':config_proof,'event_modes':u.event_manager.available_modes,
        'event_terms':u.event_manager.active_terms,'friction':friction,'mass':mass,
        'scene':layout.as_dict(),'actual_origins':low.origins.tolist(),'colliders':collider_proof,
        'physics_dt_s':u.sim.get_physics_dt(),'decimation':u.cfg.decimation,
        'ground_material':{'static':material.static_friction,'dynamic':material.dynamic_friction,
                           'restitution':material.restitution},
        'ground_material_usd_readback':ground_materials}
    write_new(out/'runtime.json',runtime)
    try:
        for mode in MODES:
            for method in METHODS:
                trial = out/mode/method
                trial.mkdir(parents=True)
                run_trial(low, spec, row, trial, prereg, nets[method], method, mode, device, horizon,
                          NavEnergyRecorder, offline_recompute)
    finally:
        env.close()
    write_new(out/'FINISHED.json', {'map_id': spec.map_id})
    return 0


def run_trial(low, spec, row, trial, prereg, net, method, mode, device, horizon,
              recorder_class, recompute):
    layout_yaw = row['scene']['robot_spawn_yaw_rad']
    reset = low.reset(start=spec.start, yaw=layout_yaw)
    for _ in range(50):
        low.policy_step([[0., 0., 0.]])
    initial = low.states()[0]
    warmup = {'policy_calls': low.policy_calls, 'physics_steps': low.tick,
              'state_at_window_start': [vars(initial)]}
    low.evidence.clear()
    write_new(trial/'warmup.json', {'reset': reset, 'warmup': warmup})
    ctx = E.build_rollout_ctx(method)
    if mode == 'method_selected_budget':
        decision = decide(net, spec, ctx, initial, row['reference_nominal_J'], prereg, trial)
        budget = decision['selected_budget_J']
        reason = decision['reason']
    else:
        budget = row['reference_nominal_J']
        reason = 'fixed_reference'
        write_new(trial/'decision.json', {'initial_state': vars(initial), 'query_count': 0,
                                        'selected_budget_J': budget, 'reason': reason})
    result = {'method': method, 'map_id': spec.map_id, 'rejected': budget is None,
              'budget_mode': mode, 'z0_J': budget, 'decision_reason': reason}
    if budget is None:
        write_new(trial/'result.json', result)
        print('REJECTED', spec.map_id, method, reason, flush=True)
        return

    write_new(trial/'NAVIGATION_STARTED.json', {
        'z0_J': budget, 'initial_state': vars(initial),
        'decision_sha256': sha(trial/'decision.json')})
    max_ticks = round(horizon * 200)
    recorder = recorder_class(max_ticks, 1, device=device, expected_steps=max_ticks,
                              label='measured_budget')
    monitor = MeasuredNavigation(spec, ctx['geom'], ctx['cm'], initial, budget, prereg,
                                 lambda tick: recorder_work(recorder, tick))
    monitor.horizon = horizon
    recorder.begin_window()
    navigation = []
    try:
        while monitor.active[0]:
            obs, action, command = next_command(net, monitor)
            navigation.append({'navigation_step': len(navigation), 'physics_tick': monitor.tick,
                'observation': obs.tolist(), 'normalized_action': action.tolist(),
                'command': command.tolist(), 'z_J': monitor.budgets[0].z_J})
            if (len(navigation) - 1) % 100 == 0:
                print('PROGRESS', spec.map_id, mode, method, round(monitor.times[0], 3),
                      round(monitor.budgets[0].z_J, 3), flush=True)
            for _ in range(5):
                if not monitor.active[0]:
                    break
                low.policy_step(command, monitor=monitor, recorder=recorder)
    except BaseException:
        write_new(trial/'PARTIAL_substeps.json', monitor.rows)
        write_new(trial/'PARTIAL_commands.json', low.evidence)
        write_new(trial/'PARTIAL_navigation.json', navigation)
        raise

    energy = recorder.finish()
    audit = recompute(energy, 0)
    import numpy as np

    with (trial/'energy.npz').open('xb') as stream:
        np.savez_compressed(stream, **{k: v for k, v in energy.items() if isinstance(v, np.ndarray)})
    write_new(trial/'substeps.json', monitor.rows)
    write_new(trial/'commands.json', low.evidence)
    write_new(trial/'navigation.json', navigation)
    if energy['problems'] or not audit['steps_match'] or audit['rel_diff'] > 1e-10:
        raise ValueError('actual 200Hz energy audit failed')
    terminal = monitor.terminal[0]
    work = float(energy['total_j'][0])
    result.update(label=terminal['label'], t_s=terminal['t_s'], safety_y=terminal['safety_y'],
                  z_J_end=terminal['z_J'], measured_joint_work_J=work, energy_audit=audit,
                  terminal=terminal, physics_steps=monitor.tick, navigation_steps=len(navigation),
                  policy_steps=len(low.evidence))
    write_new(trial/'result.json', result)
    print('EPISODE', spec.map_id, mode, method, result['label'], result['t_s'], work, flush=True)
