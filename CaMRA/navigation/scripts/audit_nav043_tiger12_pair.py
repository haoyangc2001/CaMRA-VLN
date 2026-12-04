"""Recompute the six-slot pilot from saved traces without Isaac or inference."""
from pathlib import Path

import numpy as np

from audit_nav043_exploration import audit_nominal_trace, review_runtime
from audit_nav043_saved_applicability import command_summary
from camra_navigation.budget.accounting import consistent_e_ref
from camra_navigation.budget.guarded import select_guarded_budget
from camra_navigation.envs.physical_v2 import PhysicalState, SubstepNavigation
from camra_navigation.maps.generator import MapSpec
from nav043_timeout import TimeoutNavigation
from nav067_remaining_audit import audit_episode
from nav067_sources import E, NAV, load, sha


def residuals(rows, energy, full):
    alpha, delta = full['cm'].alpha, full['geom'].delta_m
    table = load(NAV/'config/geometry_margin_closedloop_v1.json')['table_q90_by_prefix_s']
    work = np.maximum(energy['tau_applied'].astype(float) * energy['qdot_post'].astype(float),
                      0.).sum(axis=-1)[:, 0] * .005
    np.testing.assert_allclose(work, energy['energy_step_j'][:, 0], atol=1e-12, rtol=1e-12)
    actual = np.cumsum(work)
    nominal = np.cumsum([row['cost_nom_J'] for row in rows])
    distance = np.asarray([row['deviation_m'] for row in rows])

    def prefix(n, seconds):
        nominal_J = float(nominal[n-1])
        actual_J = float(actual[n-1])
        grid = distance[19:n:20]
        return {
            't_s': rows[n-1]['t_s'], 'active_ticks': n,
            'goal_distance_m': rows[n-1]['goal_distance_m'], 'safety_y': rows[n-1]['safety_y'],
            'z_J': rows[n-1]['z_J'], 'measured_work_J': actual_J, 'nominal_work_J': nominal_J,
            'relative_work_error': actual_J / nominal_J - 1. if nominal_J >= 1. else None,
            'below_frozen_alpha_numeric': actual_J <= (1.+alpha)*nominal_J if nominal_J >= 1. else None,
            'max_position_error_200Hz_m': float(distance[:n].max()),
            'max_position_error_10Hz_m': float(grid.max()) if len(grid) else None,
            'below_frozen_delta_at_10Hz_numeric': bool(grid.max() <= delta) if len(grid) else None,
            'old_table_numeric_limit_m': table.get(str(seconds)),
        }

    return {
        'prefixes_s': {str(t): prefix(t*200, t) if len(rows) >= t*200 else {'complete':False}
                       for t in (5, 10, 20, 30, 45, 60, 90)},
        'through_45s_or_terminal': prefix(min(len(rows), 9000), None),
        'terminal': prefix(len(rows), None),
        'command_domain': command_summary([row['applied'] for row in rows], len(rows)*.005),
        'old_table_max_duration_s': 30,
        'old_margin_90s_validated': False,
    }


def review_slot(trial, method, row, spec, prereg, full, reg):
    ctx = full if method == 'full' else E.build_rollout_ctx(method)
    saved = load(trial/'decision.json')
    pin = sha(trial/'decision.json')
    assert pin == load(trial/'decision.pin.json')['sha256']
    observations = saved['query_observations']
    assert saved['query_count'] == len(observations) == reg['budget']['queries_per_slot_max']
    assert saved['nominal_reference_J'] == row['e_ref_nominal_J']
    assert saved['physical_actions_started'] is False
    warmup = load(trial/'warmup.json')
    assert warmup['warmup']['state_at_window_start'] == [saved['initial_state']]
    assert warmup['warmup']['physics_steps'] == 200 and warmup['warmup']['policy_calls'] == 50
    assert warmup['reset']['previous_action_max'] == 0.
    initial = PhysicalState(**saved['initial_state'])
    trace = iter(saved['decision']['trace'])

    def query(z):
        item = next(trace)
        assert item['budget_J'] == z
        return tuple(float('nan') if item[k] is None else item[k] for k in ('vc_norm','vh'))

    reference = consistent_e_ref(row['e_ref_nominal_J'], method)
    assert reference == row['e_ref_consistent_J'][method]
    decision = select_guarded_budget(query, reference)
    assert decision == saved['decision']
    for item, obs in zip(decision['trace'], observations, strict=True):
        monitor = SubstepNavigation(spec,ctx['geom'],ctx['cm'],[initial],[item['budget_J']],prereg)
        np.testing.assert_array_equal(np.asarray(monitor.observation(0),dtype=np.float32), obs)

    result = load(trial/'result.json')
    assert result['method'] == method and result['map_id'] == spec.map_id
    z = decision['selected_budget_J']
    base = {'level':row['level'], 'method':method, 'W_queries':len(observations)}
    if z is None:
        assert result['rejected'] and result['decision_reason'] == decision['reason']
        assert not any((trial/name).exists() for name in
                       ('NAVIGATION_STARTED.json','NOMINAL_STARTED.json','nominal.json','energy.npz'))
        return {**base, 'status':'REJECTED', 'reason':decision['reason']}

    assert not result['rejected'] and result['z0_J'] == z
    assert result['warmup'] == warmup['warmup'] and result['reset'] == warmup['reset']
    assert load(trial/'NAVIGATION_STARTED.json') == {
        'decision_sha256':pin, 'z0_J':z, 'initial_state':saved['initial_state']}
    audited = audit_episode(trial)
    rows = load(trial/'substeps.json')
    navigation = load(trial/'navigation.json')
    assert len(rows) <= 18000 and len(navigation) <= 900
    monitor = TimeoutNavigation(spec,ctx['geom'],ctx['cm'],[initial],[z],prereg)
    unified = monitor if method == 'full' else TimeoutNavigation(
        spec,full['geom'],full['cm'],[initial],[z],prereg)
    full_danger_ticks = 0
    physical_collision = fall = outside = False
    for i, tick in enumerate(rows):
        if i % 20 == 0:
            nav = navigation[i//20]
            assert nav['physics_tick'] == i and nav['navigation_step'] == i//20
            np.testing.assert_array_equal(np.asarray(monitor.observation(0),dtype=np.float32),
                                          nav['observation'])
        data = tick['state']
        state = PhysicalState(*data[:7], tuple(data[7:]))
        monitor.set_commands([tick['applied']])
        monitor.advance([state], physics_tick=i+1)
        assert monitor.rows[-1] == tick, (method, i+1)
        if unified is not monitor:
            unified.set_commands([tick['applied']])
            unified.advance([state], physics_tick=i+1)
            assert unified.rows[-1]['events'] == tick['events']
        full_danger_ticks += int(unified.rows[-1]['danger'])
        physical_collision |= tick['events']['collision']
        fall |= tick['events']['fall']
        outside |= tick['events']['out_of_bounds']

    nom = load(trial/'nominal.json')
    assert load(trial/'NOMINAL_STARTED.json') == {'z0_J':z, 'initial_state':saved['initial_state']}
    assert nom['initial_state'] == saved['initial_state'] and nom['z0_J'] == z
    nominal_steps = audit_nominal_trace(nom,spec,ctx,z,prereg,initial)
    assert 0 < nominal_steps <= 450
    assert nom['feasible'] == (nom['label']=='goal_reached' and nom['trace'][-1]['z_J']>=0
                               and nom['trace'][-1]['safety_y']==0.)
    with np.load(trial/'energy.npz', allow_pickle=False) as energy:
        diagnostics = residuals(rows, energy, full)
    safe = not (physical_collision or fall or outside)
    arrived = audited['label'] == 'goal_reached' and audited['t_s'] <= 90.+1e-9
    mechanical = audited['actual_work_J']
    internal = audited['internal_model_cost_J']
    return {**base, **audited, 'status':'REVIEWED', 'selected_k':decision['selected_k'],
            'raw_collision':physical_collision, 'fall':fall, 'raw_boundary_exit':outside,
            'physical_success_90s':arrived and safe and mechanical <= z,
            'physical_success_45s':arrived and safe and mechanical <= z and audited['t_s'] <= 45.+1e-9,
            'method_danger_ticks':sum(r['danger'] for r in rows),
            'full_margin_danger_ticks':full_danger_ticks, 'full_margin_safety_y':unified.y[0],
            'method_internal_success':arrived and safe and monitor.y[0]==0. and monitor.budgets[0].z_J>=0.,
            'measured_budget_utilization':mechanical/z, 'measured_overspend_J':max(0.,mechanical-z),
            'internal_budget_utilization':internal/z, 'internal_overspend_J':max(0.,internal-z),
            'nominal_45s':{k:nom[k] for k in ('label','t_s','cost_model_J','feasible')},
            'nominal_steps':nominal_steps, 'residuals':diagnostics}


def review_application(app, row, prereg, reg):
    spec = MapSpec.from_dict(row['spec'])
    assert spec.geometry_hash() == row['geometry_hash']
    runtime = load(app/'runtime.json')
    review_runtime(runtime, {'map_id':spec.map_id})
    assert runtime['scene'] == row['scene']
    full = E.build_rollout_ctx('full')
    methods = reg['method_order']
    trials = load(app/'FINISHED.json')['episodes']
    assert [result['method'] for result in trials] == methods
    reports = []
    for method, result in zip(methods, trials, strict=True):
        trial = app/method
        assert result == load(trial/'result.json')
        reports.append(review_slot(trial,method,row,spec,prereg,full,reg))
    calls = load(app/'physical_step_accounting.json')['calls']
    assert 400+sum(r.get('physics_ticks',0) for r in reports) <= calls
    assert calls <= reg['limits']['per_application_physics_calls']
    assert load(app/'EXIT.json')['exit_code'] == 0
    return {'level':row['level'], 'explicit_calls':calls, 'slots':reports}


def summarize(root, reg):
    completed = (root/'FINISHED.json').is_file()
    terminal = load(root/('FINISHED.json' if completed else 'HELD.json'))
    rows = []
    calls = 0
    for level in reg['level_order']:
        app = root/level
        reviewed = app/'SAVED_REVIEW.json'
        if reviewed.is_file():
            document = load(reviewed)
            rows.extend(document['slots'])
            calls += document['explicit_calls']
            continue
        for method in reg['method_order']:
            trial = app/method
            rows.append({'level':level, 'method':method, 'status':'UNVERIFIED',
                         'trial_started':trial.is_dir(),
                         'result_saved':(trial/'result.json').is_file()})
    limits = reg['limits']
    assert len(rows) == limits['planned_slots']
    assert calls <= limits['explicit_physics_calls']
    assert sum(r.get('W_queries',0) for r in rows) <= limits['W_queries']
    assert sum(r.get('nominal_steps',0) for r in rows) <= limits['nominal_navigation_steps']
    full = [row for row in rows if row['method']=='full']
    target = completed and all(r.get('physical_success_90s') and r['safety_y']==0. for r in full)
    return {'execution':terminal, 'batch_complete':completed, 'slots':rows,
            'audited_explicit_physics_calls':calls, 'pilot_target_met':target,
            'G5_pass':False, 'margin_90s_validated':False,
            'artifacts':{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*'))
                         if p.is_file() and p.name != 'REVIEW.json'}}
