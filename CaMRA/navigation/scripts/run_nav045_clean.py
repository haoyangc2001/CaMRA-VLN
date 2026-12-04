"""Freeze, launch and review the authorized clean comparison on tiger12."""
import argparse
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from audit_nav044_preflight import PLAN, verify_measured, verify_splits
from nav043_process_cleanup_v2 import stop_group
from nav045_clean_simulation import METHODS, MODES
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV, ROOT, REGISTRATION, load, networks, sha, verify_prereg
from prepare_nav043_tiger12_pair import PYTHON, check_hashes, pinned_json
from run_nav043_tiger12_pair import gpu_ready, launch_environment
from run_nav043_tiger12_pair_l40 import require_assigned_cuda
from camra_navigation.maps.scene_adapter import build_scene

LOCK = NAV/'config/navigation_evaluation_lock_v1.json'
GATE = NAV/'reports/gate_G5.json'
OUTPUT = Path('/pub/data/caohy/work/camra_navigation/nav045_tiger12_clean_v1')
CONFIG = NAV/'config'
REPORTS = NAV/'reports'
SPLIT = CONFIG/'split_manifest_v1.json'
REFERENCE = REPORTS/'nav044_clean_reference_preparation_v1.json'
PAIR = CONFIG/'nav066_decision_prereg_v2.json'
G4 = REPORTS/'gate_G4.json'
PRECHECK = REPORTS/'gate_G5_preflight_v1.json'
PILOT = REPORTS/'nav043_tiger12_measured90_review_v1.json'
PLACEMENT = CONFIG/'nav043_tiger12_measured90_v1.json'
ISAAC = REPORTS/'nav043_tiger12_pair_cpu_preflight_v1.json'
ENTRY = Path(__file__).resolve()
HORIZON = 100.
CALLS_PER_MAP = 82000
SECONDS_PER_MAP = 9000


def require_host():
    if (socket.getfqdn() != 'tiger12.ios.ac.cn' or not os.environ.get('TMUX_PANE')
            or sys.executable != PYTHON or Path.cwd() != ROOT or not __debug__):
        raise ValueError('requires tiger12, tmux, registered interpreter, repo root and assertions')


def frozen_inputs():
    pair = pinned_json(PAIR)
    check_hashes({NAV/name: digest for name, digest in pair['implementation_hashes'].items()})
    check_hashes(pair['protected_hashes'])
    check_hashes({row['checkpoint']: row['checkpoint_sha256'] for row in pair['six_candidates']})
    prereg, train_sha = verify_prereg(REGISTRATION)
    precheck = load(PRECHECK)
    pilot = load(PILOT)
    split = load(SPLIT)
    owners = verify_splits(split)
    verify_measured(pilot, owners)
    check_hashes({ROOT/record['path']: record['sha256']
                  for record in precheck['upstream_evidence'].values()})
    check_hashes({ROOT/path: digest for path, digest in precheck['source_pins'].items()})
    references = load(REFERENCE)
    check_hashes({ROOT/path: digest for path, digest in references['sources'].items()})
    if (precheck['decision_sha256'] != sha(PAIR)
            or references['training_registration_sha256'] != train_sha
            or precheck['training_registration_sha256'] != train_sha
            or prereg['environment']['t_max_s'] != 45.
            or prereg['implementation_versions']['observation'] != 'obs-v7'
            or references['proposed_execution_horizon_s'] != HORIZON
            or load(G4)['verdict'] != 'FAIL_WITH_STABILITY'):
        raise ValueError('reference, model or upstream evidence mismatch')
    isaac = load(ISAAC)
    installed = importlib.util.find_spec('isaaclab')
    if not installed or installed.origin != isaac['isaaclab_origin']:
        raise ValueError('Isaac Lab origin mismatch')
    check_hashes({installed.origin: isaac['isaaclab_sha256']})
    return pair, prereg, split['splits']['final_clean']['maps'], references


def build_maps(entries, references):
    ref_rows = references['maps']
    if len(entries) != 6 or [e['map_id'] for e in entries] != [r['map_id'] for r in ref_rows]:
        raise ValueError('clean map coverage mismatch')
    design = E.build_rollout_ctx('full')['design']
    maps = []
    fields = ('level', 'seed', 'map_id', 'geometry_hash', 'layout_hash')
    for entry, row in zip(entries, ref_rows, strict=True):
        if any(row[key] != entry[key] for key in fields) or not row['reference_nominal_J'] > 0:
            raise ValueError('clean map reference mismatch')
        spec = E.M.build(entry['level'], entry['seed'], design)
        if spec.geometry_hash() != entry['geometry_hash']:
            raise ValueError('clean map geometry mismatch')
        maps.append({**entry, 'spec': spec.to_dict(), 'scene': build_scene(spec, 0, 1).as_dict(),
                     'reference_nominal_J': row['reference_nominal_J']})
    return maps


def freeze():
    for path in (LOCK, LOCK.with_suffix('.json.sha256'), GATE, OUTPUT):
        if path.exists():
            raise FileExistsError(path)
    pair, prereg, entries, references = frozen_inputs()
    plan = load(PLAN)
    ready = next_ready(plan)
    if ready != 'NAV-044' or plan['document']['version'] != '1.5.3':
        raise ValueError('freeze requires the research release revision with NAV-044 active')
    paths = [SPLIT, REFERENCE, PAIR, G4, PRECHECK, PILOT, PLACEMENT, ISAAC]
    paths += list((NAV/'scripts').glob('*.py'))
    paths += list((NAV/'src').rglob('*.py'))
    paths += list((NAV.parent/'calibration/src').rglob('*.py'))
    paths += [NAV.parent/'calibration/sim/profiles_sim.py']
    gpus = load(PLACEMENT)['gpus']
    if len({gpu['physical_gpu_uuid'] for gpu in gpus.values()}) != 3:
        raise ValueError('expected three distinct GPU assignments')
    nav = load(NAV/prereg['binding']['navigation_contract']['path'])
    bundle = networks(pair, prereg, nav)
    if set(bundle) != set(METHODS):
        raise ValueError('selected model pair mismatch')
    persist(LOCK, {
        'schema': 'camra-nav045-clean-lock-v1',
        'task': 'NAV-045', 'purpose': 'fixed_candidate_research_comparison',
        'host': socket.getfqdn(), 'python': sys.executable, 'output_root': str(OUTPUT),
        'sources': {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)},
        'models': pair['selected_candidates'], 'controller': nav['controller'],
        'split': 'final_clean', 'maps': build_maps(entries, references),
        'gpus': gpus, 'asset_root': load(PLACEMENT)['asset_root'],
        'methods': list(METHODS), 'modes': list(MODES), 'slots': 24,
        'profile': 'clean', 'profile_seed': 100, 'warmup_s': 1,
        'execution_horizon_s': HORIZON, 'actor_observation_horizon_s': 45.,
        'common_budget': 'k=1 times full-reference command program nominal J, identical for both methods',
        'selected_budget': 'Frozen guard, five initial W queries and one-slot reserve, with each method reference scale',
        'online_budget': 'positive joint mechanical work at 200 Hz from applied torque and post-step velocity',
        'safety_scoring': 'shared physical events and full frozen buffer; actor-side danger logged separately',
        'accounting': '24 planned slots, each executed once, rejected in business denominator, infrastructure missing shown separately',
        'resume': 'inspect original output; only audit or proceed from unclaimed map applications after a recorded stop',
        'max_calls_per_map': CALLS_PER_MAP, 'max_gpu_seconds_per_map': SECONDS_PER_MAP,
        'data_access': 'Six clean map geometries priced before release; prior model tuning and nominal validation used separate instances.',
    })
    with LOCK.with_suffix('.json.sha256').open('x') as stream:
        stream.write(sha(LOCK)+'\n')


def next_ready(plan):
    states = {t['id']: t['status'] for t in plan['tasks']}
    return next((t['id'] for t in plan['tasks'] if not t['status']
                 and all(states[d] for d in t['depends_on'])), None)


def context(*, released, load_nets):
    lock = pinned_json(LOCK)
    pair, prereg, entries, references = frozen_inputs()
    check_hashes({ROOT/path: digest for path, digest in lock['sources'].items()})
    expected = (lock['schema'] == 'camra-nav045-clean-lock-v1'
                and lock['purpose'] == 'fixed_candidate_research_comparison'
                and lock['task'] == 'NAV-045' and lock['split'] == 'final_clean'
                and lock['host'] == socket.getfqdn() and lock['python'] == sys.executable
                and lock['output_root'] == str(OUTPUT)
                and lock['profile'] == 'clean' and lock['profile_seed'] == 100 and lock['warmup_s'] == 1
                and lock['execution_horizon_s'] == HORIZON
                and lock['actor_observation_horizon_s'] == 45.
                and lock['methods'] == list(METHODS) and lock['modes'] == list(MODES)
                and lock['models'] == pair['selected_candidates']
                and lock['gpus'] == load(PLACEMENT)['gpus']
                and lock['asset_root'] == load(PLACEMENT)['asset_root']
                and lock['max_calls_per_map'] == CALLS_PER_MAP
                and lock['max_gpu_seconds_per_map'] == SECONDS_PER_MAP
                and lock['maps'] == build_maps(entries, references)
                and lock['slots'] == len(lock['maps'])*len(MODES)*len(METHODS))
    if not expected:
        raise ValueError('evaluation lock does not match frozen inputs')
    if released:
        gate = load(GATE)
        if (gate['status'] != 'PASS_NAV045_RESEARCH_RELEASE'
                or gate['lock_sha256'] != sha(LOCK)
                or gate['G4'] != load(G4)['verdict']
                or gate['released_split'] != lock['split']
                or next_ready(load(PLAN)) != 'NAV-045'):
            raise ValueError('NAV-045 research release mismatch')
    nav = load(NAV/prereg['binding']['navigation_contract']['path'])
    if lock['controller'] != nav['controller']:
        raise ValueError('locked v2 controller mismatch')
    return lock, prereg, networks(pair, prereg, nav) if load_nets else None


def available_rows(root, rows):
    return [row for row in rows if not (root/row['map_id']).exists()]


def check_output(root, resume):
    if not resume:
        if root.exists():
            raise FileExistsError(root)
        return 0
    owner = load(root/'OWNER.json')
    if owner['lock_sha256'] != sha(LOCK):
        raise ValueError('existing output uses a different lock')
    attempts = sorted(root.glob('COORDINATOR-*.json'))
    if not attempts:
        raise ValueError('cannot establish prior coordinator ownership')
    for path in attempts:
        stop = path.with_name(path.name.replace('COORDINATOR', 'STOPPED'))
        if not stop.is_file():
            raise ValueError('existing coordinator requires inspection')
        for exit_row in load(stop)['exits'].values():
            cleanup = exit_row['cleanup']
            if exit_row['exit_code'] is None or (cleanup and not cleanup['cleanup_confirmed']):
                raise ValueError('prior process cleanup unconfirmed')
    if (root/'REVIEW.json').exists():
        raise FileExistsError(root/'REVIEW.json')
    return len(attempts)


def preflight(lock, nets):
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    def rejects(check, error_type, *args, **kwargs):
        try:
            check(*args, **kwargs)
        except error_type:
            return
        raise AssertionError(f'{check.__name__} accepted a conflicting input')

    bind_local_locomotion(NAV)
    check_output(OUTPUT, False)
    changed = {**lock, 'execution_horizon_s': 90.}
    read_pin = pinned_json
    with patch(__name__+'.pinned_json', side_effect=lambda p: changed if p == LOCK else read_pin(p)):
        rejects(context, ValueError, released=False, load_nets=False)
    split = load(SPLIT)
    split['splits']['final_clean']['maps'][0] = split['splits']['development']['maps'][0]
    rejects(verify_splits, ValueError, split)
    with TemporaryDirectory(prefix='nav045-check-') as candidate:
        root = Path(candidate)
        rejects(check_output, FileExistsError, root, False)
        persist(root/'OWNER.json', {'lock_sha256': sha(LOCK)})
        persist(root/'COORDINATOR-00.json', {'pid': os.getpid()})
        rejects(check_output, ValueError, root, True)
        persist(root/'STOPPED-00.json', {'exits': {}})
        (root/lock['maps'][0]['map_id']).mkdir()
        assert check_output(root, True) == 1
        assert available_rows(root, lock['maps']) == lock['maps'][1:]
    return {
        'status': 'PASS_NAV045_RESEARCH_RELEASE',
        'lock_sha256': sha(LOCK), 'G4': load(G4)['verdict'], 'released_split': lock['split'],
        'NAV_065_readiness': load(PRECHECK)['NAV_065_readiness'],
        'NAV_066_scientific_verdict': load(PRECHECK)['NAV_066_scientific_verdict'],
        'upstream_evidence': load(PRECHECK)['upstream_evidence'],
        'source_count': len(lock['sources']), 'models_on_cpu': sorted(nets),
        'validated_slots': lock['slots'],
        'checks': ['frozen sources and model roles', 'clean identities and split conflict',
                   'mismatched horizon rejection', 'output overwrite rejection',
                   'refuse unconfirmed stop, resume only unclaimed maps'],
        'gpu_preflight': {level: gpu_ready(gpu) for level, gpu in lock['gpus'].items()},
        'at': datetime.now().astimezone().isoformat(), 'tmux_pane': os.environ['TMUX_PANE'],
        'scientific_validation': False,
    }


def worker(lock, prereg, nets, row):
    mid = row['map_id']
    out = OUTPUT/mid
    gpu = lock['gpus'][row['level']]
    owner = load(OUTPUT/'OWNER.json')
    parent = load(out/'STARTED.json')
    if (owner['lock_sha256'] != sha(LOCK) or parent['lock_sha256'] != sha(LOCK)
            or parent['coordinator_pid'] != os.getppid()
            or os.environ.get('CUDA_VISIBLE_DEVICES') != gpu['physical_gpu_uuid']
            or os.environ.get('UNITREE_MODEL_DIR') != lock['asset_root']):
        raise ValueError('worker authorization or GPU mismatch')
    persist(out/'ENTRY.json', {'pid': os.getpid(), 'map_id': mid,
                               'local_locomotion': bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device='cuda:0', multi_gpu=False,
                           kit_args=f'--portable-root {out}/kit').app

    def work():
        from isaaclab.sim import SimulationContext
        from nav045_clean_simulation import simulate

        original = SimulationContext.step
        calls = 0
        cuda = None

        def counted(sim, *args, **kwargs):
            nonlocal calls, cuda
            if calls >= CALLS_PER_MAP:
                raise RuntimeError('explicit physical step cap reached')
            calls += 1
            result = original(sim, *args, **kwargs)
            if calls == 201:
                cuda = require_assigned_cuda(gpu)
                persist(out/'CUDA_READY.json', {'pid': os.getpid(), 'cuda_uuids': cuda})
            return result

        SimulationContext.step = counted
        try:
            return simulate(row, out, {'binding': {'controller': lock['controller']}},
                            prereg, nets, 'cuda:0', HORIZON)
        finally:
            SimulationContext.step = original
            persist(out/'physics.json', {'explicit_calls': calls, 'cuda_uuids': cuda})

    return guarded_application(out, factory, work)


def coordinate(lock, *, resume):
    attempt = check_output(OUTPUT, resume)
    pending = available_rows(OUTPUT, lock['maps'])
    if not pending:
        raise ValueError('all applications already claimed; use --audit')
    probes = {level: gpu_ready(lock['gpus'][level]) for level in {r['level'] for r in pending}}
    if not resume:
        OUTPUT.mkdir()
        persist(OUTPUT/'OWNER.json', {'lock_sha256': sha(LOCK), 'python': PYTHON,
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'host': socket.getfqdn(), 'cwd': str(ROOT), 'tmux_pane': os.environ['TMUX_PANE']})
    stamp = f'{attempt:02d}'
    persist(OUTPUT/f'COORDINATOR-{stamp}.json', {'pid': os.getpid(), 'gpu': probes,
        'lock_sha256': sha(LOCK), 'command': sys.argv, 'tmux_pane': os.environ['TMUX_PANE']})
    running, exits = {}, {}
    failures = {}

    def record_exit(level, cleanup=None):
        process, started, row = running.pop(level)
        mid = row['map_id']
        exits[mid] = {'exit_code': process.returncode, 'gpu_seconds': time.monotonic()-started,
                      'cleanup': cleanup}
        persist(OUTPUT/mid/'EXIT.json', exits[mid])
        return mid

    try:
        while pending or running:
            for level, (proc, started, row) in list(running.items()):
                mid = row['map_id']
                out = OUTPUT/mid
                if proc.poll() is not None:
                    record_exit(level)
                    if proc.returncode or (out/'ERROR.json').exists() or not (out/'FINISHED.json').is_file():
                        failures[mid] = 'application_or_evidence_incomplete'
                    print('EXIT', mid, proc.returncode, flush=True)
                elif time.monotonic()-started >= SECONDS_PER_MAP - 15:
                    record_exit(level, stop_group(proc))
                    failures[mid] = 'wall_clock_limit'
                if mid in failures:
                    raise RuntimeError(f'{mid}: {failures[mid]}')
            for row in list(pending):
                level, mid = row['level'], row['map_id']
                if level in running:
                    continue
                gpu = lock['gpus'][level]
                gpu_ready(gpu)
                out = OUTPUT/mid
                out.mkdir()
                persist(out/'STARTED.json', {'lock_sha256': sha(LOCK), 'coordinator_pid': os.getpid()})
                env = launch_environment(gpu)
                env.update(UNITREE_MODEL_DIR=lock['asset_root'], OPENBLAS_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', OMNI_KIT_ACCEPT_EULA='YES')
                argv = [PYTHON, '-B', '-u', str(ENTRY), '--worker', mid]
                started = time.monotonic()
                with (out/'stdout.log').open('x') as log:
                    proc = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                running[level] = (proc, started, row)
                persist(out/'PROCESS.json', {'pid': proc.pid, 'argv': argv, 'gpu': probes[level]})
                pending.remove(row)
                print('STARTED', mid, proc.pid, flush=True)
            if running:
                time.sleep(2.)
    finally:
        for level, (proc, _, _) in list(running.items()):
            mid = record_exit(level, stop_group(proc))
            failures[mid] = 'coordinator_stopped'
        persist(OUTPUT/f'STOPPED-{stamp}.json', {'exits': exits, 'failures': failures})
    persist(OUTPUT/'FINISHED.json', {'lock_sha256': sha(LOCK), 'completed_at': datetime.now().isoformat()})


def audit(lock, prereg):
    from audit_nav045_clean import verify_slot

    owner = load(OUTPUT/'OWNER.json')
    if owner['lock_sha256'] != sha(LOCK):
        raise ValueError('output and lock mismatch')
    for path in OUTPUT.glob('COORDINATOR-*.json'):
        if not path.with_name(path.name.replace('COORDINATOR', 'STOPPED')).exists():
            raise ValueError('coordinator still active or stop evidence missing')
    slots, app_records = [], {}
    ctxs = {method: E.build_rollout_ctx(method) for method in METHODS}
    for row in lock['maps']:
        mid = row['map_id']
        out = OUTPUT/mid
        if (out/'EXIT.json').is_file() and load(out/'EXIT.json')['exit_code'] == 0:
            physics = load(out/'physics.json')
            assert physics['cuda_uuids'] == [lock['gpus'][row['level']]['physical_gpu_uuid']]
            assert physics['explicit_calls'] <= CALLS_PER_MAP
            assert load(out/'FINISHED.json')['map_id'] == mid
            app_records[mid] = {**physics, **load(out/'EXIT.json'), 'runtime_sha256': sha(out/'runtime.json')}
        map_slots = []
        for mode in MODES:
            for method in METHODS:
                trial = out/mode/method
                if (trial/'result.json').is_file():
                    slot = verify_slot(out, row, prereg, ctxs[method], mode, method, HORIZON)
                else:
                    slot = {'status': 'MISSING', 'map_id': mid, 'method': method, 'mode': mode,
                            'reason': 'application_incomplete' if out.exists() else 'application_unstarted'}
                map_slots.append(slot)
                print('REVIEW', mid, mode, method, slot['status'], slot.get('label'), flush=True)
        if mid in app_records:
            assert app_records[mid]['explicit_calls'] >= 800 + sum(s.get('physics_steps', 0) for s in map_slots)
            warmups = [load(out/mode/method/'warmup.json') for mode in MODES for method in METHODS]
            reset = warmups[0]['reset']
            assert all(w['reset'] == reset for w in warmups)
            app_records[mid]['warmup_states'] = [w['warmup']['state_at_window_start'][0] for w in warmups]
        slots.extend(map_slots)
    complete = all(row['status'] != 'MISSING' for row in slots) and len(app_records) == 6
    metrics = {}
    for mode in MODES:
        metrics[mode] = {}
        for method in METHODS:
            group = [s for s in slots if (s['mode'], s['method']) == (mode, method)]
            driven = [s for s in group if s['status'] == 'REVIEWED']
            metrics[mode][method] = {
                'planned': len(group), 'business': sum(s['status'] != 'MISSING' for s in group),
                'rejected': sum(s['status'] == 'REJECTED' for s in group),
                'missing': sum(s['status'] == 'MISSING' for s in group), 'driven': len(driven),
                'reached': sum(s['goal_reached'] for s in driven),
                'safe_within_budget': sum(s['safe_within_budget'] for s in driven),
                'collisions': sum(s['collision'] for s in driven), 'falls': sum(s['fall'] for s in driven),
                'out_of_bounds': sum(s['out_of_bounds'] for s in driven),
                'timeouts': sum(s['label'] == 'timeout' for s in driven),
                'stagnation': sum(s['label'] == 'stagnation' for s in driven),
                'overspent': sum(s['overspend_J'] > 0 for s in driven),
                'actual_work_mean_J': sum(s['measured_J'] for s in driven)/len(driven) if driven else None,
                'arrival_work_mean_J': (
                    sum(s['measured_J'] for s in driven if s['goal_reached'])
                    / sum(s['goal_reached'] for s in driven) if any(s['goal_reached'] for s in driven) else None),
                'minimum_conservative_clearance_m': min(
                    (s['boundary_or_obstacle_clearance_m'] for s in driven), default=None),
            }
    path = OUTPUT/('REVIEW.json' if complete else f'PARTIAL-REVIEW-{time.time_ns()}.json')
    persist(path, {'lock_sha256': sha(LOCK), 'G4': load(G4)['verdict'],
                   'comparison_complete': complete, 'slots': slots,
                   'metrics': metrics, 'application_records': app_records})
    print(path, flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ('freeze', 'check', 'run', 'resume', 'audit'):
        mode.add_argument('--'+flag, action='store_true')
    mode.add_argument('--worker')
    args = parser.parse_args()
    require_host()
    if args.freeze:
        return freeze()
    if args.check and os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('use CPU-only visibility for preflight')
    lock, prereg, nets = context(released=not args.check, load_nets=bool(args.check or args.worker))
    if args.check:
        report = preflight(lock, nets)
        persist(GATE, report)
        print('CHECKED', len(lock['sources']), 'sources,', lock['slots'], 'slots,', len(nets), 'models')
        return 0
    if args.audit:
        return audit(lock, prereg)
    if args.worker:
        return worker(lock, prereg, nets, next(row for row in lock['maps'] if row['map_id'] == args.worker))
    return coordinate(lock, resume=args.resume)


if __name__ == '__main__':
    raise SystemExit(main())
