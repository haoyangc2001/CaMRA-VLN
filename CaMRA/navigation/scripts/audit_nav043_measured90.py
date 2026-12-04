"""Recompute the measured-work pilot from saved Isaac traces."""
import math
from datetime import datetime

import numpy as np

from audit_nav043_exploration import review_runtime
from camra_calibration.geometry import DEFAULT_ARC_VERTICES
from camra_navigation.budget.accounting import consistent_e_ref
from camra_navigation.budget.guarded import select_guarded_budget
from camra_navigation.envs.physical_v2 import PhysicalState
from camra_navigation.maps.generator import MapSpec
from nav043_measured_budget import MeasuredNavigation
from nav067_runtime import persist
from nav067_sources import E, LEVELS, load, sha
from run_nav043_measured90 import CONFIG, OUTPUT, context


def possible_colliders(initial, rows, monitor):
    """Exclude only polygons disjoint from a box enclosing the frozen sweep."""
    # The sweep of the endpoint footprints adds at most a half-turn inflation.
    # Include the outer radius of the polygon used to approximate that disc.
    disc_scale = 1. / math.cos(math.pi / DEFAULT_ARC_VERTICES)
    reach = monitor.geom.r_fp_m * (1. + .5 * math.pi * disc_scale) + 1e-9
    start = np.asarray([(initial.x, initial.y), *(row['state'][:2] for row in rows[:-1])])
    end = np.asarray([row['state'][:2] for row in rows])
    lower = np.minimum(start, end) - reach
    upper = np.maximum(start, end) + reach
    polygons = monitor._raw
    xmin, xmax, ymin, ymax = np.asarray([poly.bounds() for poly in polygons]).T
    overlaps = ((upper[:, 0, None] >= xmin) & (lower[:, 0, None] <= xmax)
                & (upper[:, 1, None] >= ymin) & (lower[:, 1, None] <= ymax))
    return [tuple(poly for poly, keep in zip(polygons, row, strict=True) if keep)
            for row in overlaps]


def verify_slot(app, row, prereg, ctx, gpu):
    trial = app/'full'
    result = load(trial/'result.json')
    assert result == load(app/'FINISHED.json')
    spec = MapSpec.from_dict(row['spec'])
    assert result['map_id'] == spec.map_id
    runtime = load(app/'runtime.json')
    review_runtime(runtime, {'map_id': spec.map_id})
    assert runtime['scene'] == row['scene']
    physics = load(app/'physics.json')
    assert physics['cuda_uuids'] == [gpu['physical_gpu_uuid']]
    saved = load(trial/'decision.json')
    assert sha(trial/'decision.json') == load(trial/'decision.pin.json')['sha256']
    assert saved['query_count'] == len(saved['query_observations']) == 5
    assert not saved['physical_actions_started']
    warmup = load(trial/'warmup.json')
    assert warmup['warmup']['physics_steps'] == 200 and warmup['warmup']['policy_calls'] == 50
    assert warmup['reset']['previous_action_max'] == 0.
    assert warmup['warmup']['state_at_window_start'] == [saved['initial_state']]
    initial = PhysicalState(**saved['initial_state'])
    original_queries = iter(saved['decision']['trace'])

    def query(budget):
        item = next(original_queries)
        assert item['budget_J'] == budget
        return tuple(math.nan if item[key] is None else item[key] for key in ('vc_norm','vh'))

    assert saved['nominal_reference_J'] == row['e_ref_nominal_J']
    decision = select_guarded_budget(query, consistent_e_ref(row['e_ref_nominal_J'], 'full'))
    assert decision == saved['decision']
    for item, obs in zip(decision['trace'], saved['query_observations'], strict=True):
        m = MeasuredNavigation(spec, ctx['geom'], ctx['cm'], initial, item['budget_J'], prereg, None)
        np.testing.assert_array_equal(np.asarray(m.observation(0), dtype=np.float32), obs)

    budget = decision['selected_budget_J']
    assert result['z0_J'] == budget
    summary = {'level': row['level'], 'map_id': spec.map_id, 'budget_J': budget,
               'explicit_calls': physics['explicit_calls'], 'W_queries': saved['query_count']}
    if budget is None:
        assert result['rejected'] and result['decision_reason'] == decision['reason']
        assert not (trial/'NAVIGATION_STARTED.json').exists()
        return {**summary, 'status': 'REJECTED', 'reason': decision['reason']}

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

    assert 0 < n <= 18000 and result['physics_steps'] == n
    assert len(navigation) == result['navigation_steps'] == (n + 19)//20
    assert len(commands) == result['policy_steps'] == (n + 3)//4
    assert 200 + n <= physics['explicit_calls']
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
    candidates = possible_colliders(initial, rows, m)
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
            'fall': fall, 'out_of_bounds': outside, 'danger_ticks': danger_ticks,
            'safety_y': result['safety_y'], 'success_90s': physical_success and actual <= budget,
            'safe_success_90s': physical_success and actual <= budget and danger_ticks == 0,
            'safe_success_45s': physical_success and actual <= budget and danger_ticks == 0
                and result['t_s'] <= 45.+1e-9,
            'max_actor_balance_readback_error_J': max_input_error,
            'physics_steps': n, 'navigation_steps': len(navigation), 'artifact_sha256': hashes}


def main():
    config, maps, _, prereg, _, count = context()
    owner = load(OUTPUT/'OWNER.json')
    assert owner['registration_sha256'] == sha(CONFIG) and count == owner['protected_hashes_checked']
    terminal = load(OUTPUT/'FINISHED.json')
    ctx = E.build_rollout_ctx('full')
    slots = []
    for level in LEVELS:
        app = OUTPUT/level
        assert terminal['exit'][level] == load(app/'EXIT.json')
        assert terminal['exit'][level]['exit_code'] == 0
        row = next(row for row in maps['maps'] if row['level'] == level)
        slots.append(verify_slot(app, row, prereg, ctx, config['gpus'][level]))
        assert slots[-1]['explicit_calls'] <= config['max_calls_per_map']
        print(level, slots[-1]['status'], slots[-1].get('label'), flush=True)
    gpu_seconds = sum(e['gpu_seconds'] for e in terminal['exit'].values())
    assert gpu_seconds <= config['max_gpu_seconds']
    report = {'audited_at': datetime.now().astimezone().isoformat(),
              'registration_sha256': sha(CONFIG), 'output_root': str(OUTPUT),
              'execution_horizon_s': 90., 'actor_horizon_s': 45., 'slots': slots,
              'audit_source_sha256': sha(__file__),
              'explicit_calls': sum(s['explicit_calls'] for s in slots), 'allocated_gpu_seconds': gpu_seconds,
              'all_three_safe_within_budget': all(s.get('safe_success_90s') for s in slots),
              'NAV_043_pass': False, 'G5_pass': False}
    persist(OUTPUT/'REVIEW.json', report)
    print(OUTPUT/'REVIEW.json', flush=True)


if __name__ == '__main__':
    main()
