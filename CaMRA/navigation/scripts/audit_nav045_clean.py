"""Recompute NAV-045 outcomes from saved actions, states and joint work."""
import math

import numpy as np

from audit_nav043_exploration import review_runtime
from audit_nav043_measured90 import possible_colliders
from camra_navigation.budget.accounting import consistent_e_ref
from camra_navigation.budget.guarded import select_guarded_budget
from camra_navigation.envs.physical_v2 import PhysicalState
from camra_navigation.maps import geometry
from camra_navigation.maps.generator import MapSpec
from nav043_measured_budget import MeasuredNavigation
from nav067_sources import E, load, sha


def verify_slot(app, row, prereg, ctx, mode, method, horizon):
    trial = app/mode/method
    result = load(trial/'result.json')
    assert result['method'] == method and result['budget_mode'] == mode
    spec = MapSpec.from_dict(row['spec'])
    assert result['map_id'] == spec.map_id
    runtime = load(app/'runtime.json')
    review_runtime(runtime, {'map_id': spec.map_id})
    assert runtime['scene'] == row['scene']
    saved = load(trial/'decision.json')
    warmup = load(trial/'warmup.json')
    assert warmup['warmup']['physics_steps'] == 200 and warmup['warmup']['policy_calls'] == 50
    assert warmup['reset']['previous_action_max'] == 0.
    assert warmup['warmup']['state_at_window_start'] == [saved['initial_state']]
    initial = PhysicalState(**saved['initial_state'])
    if mode == 'method_selected_budget':
        assert sha(trial/'decision.json') == load(trial/'decision.pin.json')['sha256']
        assert saved['query_count'] == len(saved['query_observations']) == 5
        assert not saved['physical_actions_started']
        assert saved['nominal_reference_J'] == row['reference_nominal_J']
        original_queries = iter(saved['decision']['trace'])

        def query(budget):
            item = next(original_queries)
            assert item['budget_J'] == budget
            return tuple(math.nan if item[key] is None else item[key] for key in ('vc_norm', 'vh'))

        decision = select_guarded_budget(query, consistent_e_ref(row['reference_nominal_J'], method))
        assert decision == saved['decision']
        for item, obs in zip(decision['trace'], saved['query_observations'], strict=True):
            monitor = MeasuredNavigation(spec, ctx['geom'], ctx['cm'], initial,
                                         item['budget_J'], prereg, None)
            np.testing.assert_array_equal(np.asarray(monitor.observation(0), dtype=np.float32), obs)
        budget, reason = decision['selected_budget_J'], decision['reason']
    else:
        budget, reason = row['reference_nominal_J'], 'fixed_reference'
        assert saved['query_count'] == 0 and saved['selected_budget_J'] == budget
    assert result['z0_J'] == budget and result['decision_reason'] == reason
    summary = {'level': row['level'], 'map_id': spec.map_id, 'budget_J': budget,
               'mode': mode, 'method': method, 'W_queries': saved['query_count']}
    if budget is None:
        assert result['rejected'] and result['decision_reason'] == reason
        assert not (trial/'NAVIGATION_STARTED.json').exists()
        return {**summary, 'status': 'REJECTED', 'reason': reason,
                'artifact_sha256': {p.name: sha(p) for p in trial.iterdir() if p.is_file()}}

    assert not result['rejected']
    assert load(trial/'NAVIGATION_STARTED.json') == {'z0_J': budget,
        'initial_state': saved['initial_state'], 'decision_sha256': sha(trial/'decision.json')}
    rows = load(trial/'substeps.json')
    navigation = load(trial/'navigation.json')
    commands = load(trial/'commands.json')
    with np.load(trial/'energy.npz', allow_pickle=False) as energy:
        applied = energy['tau_applied'].astype(float)
        velocity = energy['qdot_post'].astype(float)
        n = len(rows)
        assert energy['valid_mask'].shape == (n, 1) and energy['valid_mask'].all()
        work = np.maximum(applied * velocity, 0.).sum(axis=-1)[:, 0] * .005
        np.testing.assert_allclose(work, energy['energy_step_j'][:, 0], atol=1e-12, rtol=1e-12)

    assert 0 < n <= round(horizon * 200) and result['physics_steps'] == n
    assert len(navigation) == result['navigation_steps'] == (n + 19)//20
    assert len(commands) == result['policy_steps'] == (n + 3)//4
    np.testing.assert_allclose([r['z_J'] for r in rows], budget-np.cumsum(work),
                               rtol=0., atol=1e-9)
    np.testing.assert_allclose([r['t_s'] for r in rows], np.arange(1,n+1)*.005,
                               rtol=0., atol=1e-8)
    np.testing.assert_allclose([r['measured_step_J'] for r in rows], work, atol=1e-12, rtol=1e-12)
    actual = float(work.sum())
    np.testing.assert_allclose(actual, result['measured_joint_work_J'], rtol=0., atol=1e-9)
    np.testing.assert_allclose(result['z_J_end'], budget-actual, rtol=0., atol=1e-9)
    assert all(r['label'] is None for r in rows[:-1]) and rows[-1] == result['terminal']
    assert result['label'] == rows[-1]['label'] and result['t_s'] == rows[-1]['t_s']
    assert result['safety_y'] == rows[-1]['safety_y']

    # Rebuild every observation and safety event while feeding the raw saved work.
    m = MeasuredNavigation(spec, ctx['geom'], ctx['cm'], initial, budget, prereg,
                           lambda tick: float(work[tick-1]))
    m.horizon = horizon
    candidates = possible_colliders(initial, rows, m)
    scoring_geometry = E.build_rollout_ctx('full')['geom']
    safe_boundary = geometry.boundary_margin((initial.x, initial.y), spec.extent, scoring_geometry)
    common_danger_ticks = 0
    obstacles = tuple(obstacle.polygon() for obstacle in spec.obstacles())
    inflated = tuple(poly.inflate(scoring_geometry.inflation_radius_m) for poly in obstacles)
    min_clearance = math.inf
    previous = (initial.x, initial.y)
    command = None
    max_input_error = 0.
    for i, substep in enumerate(rows):
        if i % 20 == 0:
            row_input = navigation[i//20]
            assert row_input['physics_tick'] == i and row_input['navigation_step'] == i//20
            max_input_error = max(max_input_error, abs(row_input['z_J'] - m.budgets[0].z_J))
            expected = np.asarray(m.observation(0), dtype=np.float32)
            np.testing.assert_allclose(row_input['observation'], expected, atol=1e-7, rtol=0.)
            m.set_commands(row_input['command'])
            command = row_input['command']
        assert substep['applied'] == command[0]
        data = substep['state']
        m._raw = candidates[i]
        current = tuple(data[:2])
        boundary = geometry.boundary_margin(current, spec.extent, scoring_geometry)
        common_danger_ticks += int(min(safe_boundary, boundary) <= 0 or any(
            geometry.segment_intersects_polygon(previous, current, poly) for poly in inflated))
        clearance = min([boundary + scoring_geometry.delta_m, *(
            geometry.nominal_margin(current, poly, scoring_geometry) + scoring_geometry.delta_m
            for poly in obstacles)])
        min_clearance = min(min_clearance, clearance)
        previous, safe_boundary = current, boundary
        m.advance([PhysicalState(*data[:7], tuple(data[7:]))], physics_tick=i+1)
        rebuilt = m.rows[-1]
        for key in ('physics_tick','events','label','danger','safety_y','goal_distance_m'):
            assert substep[key] == rebuilt[key], (spec.map_id, i, key)
    assert max_input_error <= 1e-9
    assert not m.active[0]
    for i, proof in enumerate(commands):
        assert proof['tick_before'] == 200 + i*4
        assert proof['tick_after'] == min(200 + (i+1)*4, 200+n)
        assert proof['substeps'] == proof['tick_after'] - proof['tick_before']
        assert abs(proof['sim_time_after']-proof['sim_time_before']-.005*proof['substeps']) <= 1e-7
        np.testing.assert_allclose(proof['command_written'], proof['command_seen'], atol=1e-6, rtol=0.)
        np.testing.assert_array_equal(proof['command_written'], navigation[i//5]['command'])

    collision, fall, outside = (any(r['events'][key] for r in rows)
                                for key in ('collision','fall','out_of_bounds'))
    danger_ticks = sum(r['danger'] for r in rows)
    physical_success = result['label'] == 'goal_reached' and not (collision or fall or outside)
    hashes = {p.name: sha(p) for p in sorted(trial.iterdir()) if p.is_file()}
    return {**summary, 'status': 'REVIEWED', 'label': result['label'], 't_s': result['t_s'],
            'measured_J': actual, 'remaining_J': result['z_J_end'], 'collision': collision,
            'fall': fall, 'out_of_bounds': outside, 'actor_danger_ticks': danger_ticks,
            'scored_danger_ticks': common_danger_ticks, 'boundary_or_obstacle_clearance_m': min_clearance,
            'goal_reached': physical_success, 'overspend_J': max(0., actual - budget),
            'safe_within_budget': physical_success and actual <= budget and common_danger_ticks == 0,
            'physics_steps': n, 'navigation_steps': len(navigation), 'artifact_sha256': hashes}
