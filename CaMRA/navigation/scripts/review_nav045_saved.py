"""Review the original NAV-045 trajectories with the correct reset pairing check."""
import math
import os
from itertools import combinations

import run_nav045_clean as run
from audit_nav045_clean import verify_slot
from nav067_runtime import persist
from nav067_sources import E, load, sha


def verify_reset_pairing(app, combinations_in_order):
    records = [load(app/mode/method/'warmup.json') for mode, method in combinations_in_order]
    resets = [dict(record['reset']) for record in records]
    created = [reset.pop('direct_reset_buffer_initialized') for reset in resets]
    assert created == [True, False, False, False]
    assert all(reset == resets[0] for reset in resets)
    assert resets[0]['reset_buffer_after_reset'] == [False]
    states = [record['warmup']['state_at_window_start'][0] for record in records]
    pairs = list(combinations(states, 2))
    assert all(math.isfinite(state[key]) for state in states
               for key in ('x', 'y', 'yaw', 'vx', 'vy', 'wz', 'height'))
    return {
        'created_direct_reset_buffer': created,
        'identical_reset_configuration': resets[0],
        'actual_warmup_states': states,
        'max_xy_difference_m': max(math.hypot(a['x']-b['x'], a['y']-b['y']) for a, b in pairs),
        'max_yaw_difference_rad': max(abs(math.remainder(a['yaw']-b['yaw'], math.tau))
                                      for a, b in pairs),
        'max_planar_velocity_difference_mps': max(math.hypot(a['vx']-b['vx'], a['vy']-b['vy'])
                                                 for a, b in pairs),
    }


def main():
    run.require_host()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('use CPU-only visibility for the saved review')
    lock, prereg, _ = run.context(released=True, load_nets=False)
    root = run.OUTPUT
    output = root/'REVIEW.json'
    if output.exists():
        raise FileExistsError(output)
    lock_sha = sha(run.LOCK)
    for marker in ('OWNER.json', 'COORDINATOR-00.json', 'FINISHED.json'):
        assert load(root/marker)['lock_sha256'] == lock_sha
    assert len(list(root.glob('COORDINATOR-*.json'))) == 1
    terminal = load(root/'STOPPED-00.json')
    assert not terminal['failures']
    assert set(terminal['exits']) == {row['map_id'] for row in lock['maps']}
    order = [(mode, method) for mode in run.MODES for method in run.METHODS]
    contexts = {method: E.build_rollout_ctx(method) for method in run.METHODS}
    report = {'lock_sha256': lock_sha, 'G4': load(run.G4)['verdict'],
              'review_source_sha256': sha(__file__), 'original_audit_exit': 1,
              'compared_in_order': order, 'application_records': {}, 'slots': [], 'metrics': {}}
    for row in lock['maps']:
        mid = row['map_id']
        app = root/mid
        exit_record = load(app/'EXIT.json')
        assert exit_record == terminal['exits'][mid]
        assert exit_record['exit_code'] == 0 and exit_record['cleanup'] is None
        assert 0 < exit_record['gpu_seconds'] <= lock['max_gpu_seconds_per_map']
        assert load(app/'FINISHED.json')['map_id'] == mid
        physics = load(app/'physics.json')
        assert physics['cuda_uuids'] == [lock['gpus'][row['level']]['physical_gpu_uuid']]
        assert physics['explicit_calls'] <= lock['max_calls_per_map']
        pairing = verify_reset_pairing(app, order)
        slots = [verify_slot(app, row, prereg, contexts[method], mode, method,
                             lock['execution_horizon_s']) for mode, method in order]
        assert physics['explicit_calls'] >= 800 + sum(slot.get('physics_steps', 0) for slot in slots)
        report['slots'].extend(slots)
        report['application_records'][mid] = {**physics, **exit_record, 'pairing': pairing,
                                             'runtime_sha256': sha(app/'runtime.json')}
        print('REVIEWED', mid, len(slots), flush=True)
    for mode, method in order:
        slots = [row for row in report['slots'] if (row['mode'], row['method']) == (mode, method)]
        assert len(slots) == 6
        driven = [row for row in slots if row['status'] == 'REVIEWED']
        counts = {'planned': len(slots), 'driven': len(driven), 'missing': 0,
                  'rejected': sum(row['status'] == 'REJECTED' for row in slots)}
        for field in ('goal_reached', 'safe_within_budget', 'collision', 'fall', 'out_of_bounds'):
            counts[field] = sum(row[field] for row in driven)
        counts['timeouts'] = sum(row['label'] == 'timeout' for row in driven)
        counts['stagnation'] = sum(row['label'] == 'stagnation' for row in driven)
        counts['overspent'] = sum(row['overspend_J'] > 0 for row in driven)
        counts['safe_arrivals'] = sum(row['goal_reached'] and row['scored_danger_ticks'] == 0
                                     for row in driven)
        counts['actual_work_mean_J'] = (sum(row['measured_J'] for row in driven)/len(driven)
                                       if driven else None)
        report['metrics'].setdefault(mode, {})[method] = counts
    assert len(report['slots']) == lock['slots']
    report['comparison_complete'] = True
    persist(output, report)
    print(output, flush=True)


if __name__ == '__main__':
    main()
