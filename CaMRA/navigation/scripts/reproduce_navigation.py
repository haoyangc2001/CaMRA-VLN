"""Verify and replay one registered clean navigation slot without changing its source."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import nav045_clean_simulation as simulation
import run_nav045_clean as clean
from audit_nav045_clean import verify_slot
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import E, NAV, ROOT, REGISTRATION, load, sha
from run_nav043_tiger12_pair_l40 import require_assigned_cuda


DELIVERY = NAV / 'delivery'
BUNDLE = DELIVERY / 'navigation_bundle_manifest_v1.json'
RUN = DELIVERY / 'nav051_reproduction_v1'
METHOD = 'full'
MODE = 'method_selected_budget'
SCHEMA = 'camra-navigation-reproduction-v1'
ROLES = {'policy', 'critic_cost', 'critic_reach'}
SHARED_ROOT = Path('/home/caohy/repositories/Paper')
SOURCES = {
    'clean': clean.LOCK,
    'candidates_and_search': clean.PAIR,
    'training': NAV / 'config' / REGISTRATION,
    'closed_loop_gate': NAV / 'reports/gate_G6_closed_loop_v2.json',
    'offline_metrics': NAV / 'reports/independent_metrics_audit.json',
    'runner': Path(__file__).resolve(),
}


def entry(path):
    return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)}


def frozen_clean_context():
    original_check = clean.check_hashes

    def check_local_sources(sources):
        for name, digest in sources.items():
            path = Path(name)
            if path.is_relative_to(SHARED_ROOT):
                path = ROOT / path.relative_to(SHARED_ROOT)
                if not path.resolve().is_relative_to(ROOT):
                    raise ValueError(f'frozen source escapes the local repository: {path}')
            original_check({path: digest})

    with patch.object(clean, 'check_hashes', check_local_sources):
        return clean.context(released=False, load_nets=False)


def context(manifest, *, nets=False):
    if manifest['schema'] != SCHEMA or manifest['sources'].keys() != {*SOURCES, 'navigation_contract'}:
        raise ValueError('incomplete or unsupported navigation manifest')
    sources = {**SOURCES, 'navigation_contract': (
        NAV / load(SOURCES['training'])['binding']['navigation_contract']['path']
    )}
    for role, path in sources.items():
        if manifest['sources'][role] != entry(path):
            raise ValueError(f'version or hash mismatch: {role} ({path})')
    lock, prereg, models = frozen_clean_context()
    row = lock['maps'][0]
    baseline = Path(lock['output_root']) / row['map_id'] / MODE / METHOD
    if manifest['runtime'] != runtime(lock, row, baseline):
        raise ValueError('runtime, registered slot, or baseline evidence mismatch')
    if manifest['candidates'] != lock['models'] or any(
            set(candidate['state_dict_sha256']) != ROLES for candidate in manifest['candidates']):
        raise ValueError('candidate must bind its actor and both critics')
    if manifest['comparison'] != comparison():
        raise ValueError('comparison rule differs from the registered rule')
    if nets:
        reg = clean.pinned_json(SOURCES['candidates_and_search'])
        models = clean.networks(reg, prereg, load(sources['navigation_contract']))
    return lock, prereg, row, models


def runtime(lock, row, baseline):
    result = baseline / 'result.json'
    return {
        'python': lock['python'],
        'host': lock['host'],
        'asset_root': lock['asset_root'],
        'controller': lock['controller'],
        'clean_seed': lock['profile_seed'],
        'execution_s': lock['execution_horizon_s'],
        'observation_s': lock['actor_observation_horizon_s'],
        'rates_hz': [200, 50, 10],
        'output': str(RUN.relative_to(ROOT)),
        'map_id': row['map_id'],
        'geometry_hash': row['geometry_hash'],
        'method': METHOD,
        'mode': MODE,
        'baseline': str(baseline),
        'baseline_result_sha256': sha(result),
    }


def comparison():
    # NAV-045's verifier already defines the numerical tolerances for recomputation.
    return {
        'exact_fields': ['goal_reached', 'collision', 'fall', 'out_of_bounds',
                         'label', 'budget_J', 'W_queries'],
        'offline_energy_abs_J': 1e-9,
        'physical_energy_and_time': 'report_differences',
    }


def seal():
    lock, prereg, _ = frozen_clean_context()
    row = lock['maps'][0]
    manifest = {
        'schema': SCHEMA,
        'sources': {role: entry(path) for role, path in SOURCES.items()},
        'runtime': runtime(lock, row, Path(lock['output_root']) / row['map_id'] / MODE / METHOD),
        'candidates': lock['models'],
        'comparison': comparison(),
    }
    path = NAV / prereg['binding']['navigation_contract']['path']
    manifest['sources']['navigation_contract'] = entry(path)
    persist(BUNDLE, manifest)


def bundle():
    return load(BUNDLE)


def baseline_review(lock, prereg, row):
    return verify_slot(Path(lock['output_root']) / row['map_id'], row, prereg,
                       E.build_rollout_ctx(METHOD), MODE, METHOD, clean.HORIZON)


def verify_artifacts(attempt, prereg, row):
    replay = verify_slot(attempt, row, prereg, E.build_rollout_ctx(METHOD), MODE,
                         METHOD, clean.HORIZON)
    result = load(attempt / MODE / METHOD / 'result.json')
    if not math.isclose(replay['measured_J'], result['measured_joint_work_J'],
                        rel_tol=0, abs_tol=comparison()['offline_energy_abs_J']):
        raise ValueError('offline joules differ from recorded joules')
    return replay


def collect_review(out, lock, prereg, row, manifest):
    baseline = baseline_review(lock, prereg, row)
    replay = verify_artifacts(out, prereg, row)
    exact = {field: replay[field] == baseline[field]
             for field in manifest['comparison']['exact_fields']}
    return {
        'baseline': baseline,
        'replay': replay,
        'exact': exact,
        'delta_J': replay['measured_J'] - baseline['measured_J'],
        'delta_s': replay['t_s'] - baseline['t_s'],
        'exact_match': all(exact.values()),
    }


def available_attempt(root, digest, resume):
    attempts = sorted(root.glob('attempt-*'))
    if not resume:
        if attempts:
            raise FileExistsError('an attempt is already registered')
    elif not attempts:
        raise ValueError('there is no attempt to resume')
    for attempt in attempts:
        started = load(attempt / 'STARTED.json')
        if started['manifest_sha256'] != digest:
            raise ValueError('previous attempt used a different manifest')
        if (attempt / 'FINISHED.json').exists():
            raise FileExistsError('existing completed attempt; use audit')
        if (attempt / 'APP_READY.json').exists():
            raise ValueError('interruption after Isaac startup requires inspection')
    return root / f'attempt-{len(attempts)+1:03d}'


def worker(out, lock, prereg, row, models):
    if (out.parent != RUN or out.resolve() != out or
            os.environ.get('CUDA_VISIBLE_DEVICES') != lock['gpus'][row['level']]['physical_gpu_uuid'] or
            os.environ.get('UNITREE_MODEL_DIR') != lock['asset_root']):
        raise ValueError('invalid replay directory or resource binding')
    if load(out / 'STARTED.json')['manifest_sha256'] != sha(BUNDLE):
        raise ValueError('attempt manifest changed')
    bind_local_locomotion(NAV)

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device='cuda:0', multi_gpu=False,
                           kit_args=f'--portable-root {out}/kit').app

    def work():
        from isaaclab.sim import SimulationContext

        original = SimulationContext.step
        calls = 0

        def counted(sim, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls > round(clean.HORIZON * 200) + 2000:
                raise RuntimeError('one-slot replay step budget exhausted')
            result = original(sim, *args, **kwargs)
            if calls == 201:
                assigned = require_assigned_cuda(lock['gpus'][row['level']])
                persist(out / 'CUDA_READY.json', {'uuids': assigned})
            return result

        try:
            with (patch.object(simulation, 'METHODS', (METHOD,)),
                  patch.object(simulation, 'MODES', (MODE,)),
                  patch.object(SimulationContext, 'step', counted)):
                return simulation.simulate(row, out, {'binding': {'controller': lock['controller']}},
                                           prereg, models, 'cuda:0', clean.HORIZON)
        finally:
            persist(out / 'physics.json', {'explicit_calls': calls})

    return guarded_application(out, factory, work)


def coordinate(lock, prereg, row, manifest, resume):
    if RUN.resolve() != RUN or not RUN.is_relative_to(ROOT):
        raise ValueError('reproduction output must stay inside the project')
    RUN.mkdir(exist_ok=True)
    with (RUN / 'owner.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = available_attempt(RUN, sha(BUNDLE), resume)
        gpu = lock['gpus'][row['level']]
        proof = clean.gpu_ready(gpu)
        out.mkdir()
        persist(out / 'STARTED.json', {'manifest_sha256': sha(BUNDLE), 'gpu': proof,
                                       'tmux_pane': os.environ['TMUX_PANE']})
        env = clean.launch_environment(gpu)
        env.update(UNITREE_MODEL_DIR=lock['asset_root'], OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', OMNI_KIT_ACCEPT_EULA='YES')
        argv = [sys.executable, '-B', '-u', __file__, 'worker', '--attempt', str(out)]
        with (out / 'stdout.log').open('x') as log:
            result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(owner.fileno(),), check=False)
        persist(out / 'EXIT.json', {'exit_code': result.returncode})
        if result.returncode or not (out / 'FINISHED.json').is_file() or (out / 'ERROR.json').exists():
            raise RuntimeError(f'Isaac replay incomplete; see {out / "stdout.log"}')
        review = collect_review(out, lock, prereg, row, manifest)
        persist(out / 'REVIEW.json', review)
        print(f'Replay complete. Review: {out / "REVIEW.json"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('seal', 'check', 'run', 'resume', 'audit', 'worker'))
    parser.add_argument('--attempt', type=Path)
    args = parser.parse_args()
    clean.require_host()
    if args.command == 'seal':
        seal()
        return
    manifest = bundle()
    lock, prereg, row, models = context(manifest, nets=args.command in ('check', 'worker'))
    if args.command == 'check':
        review = baseline_review(lock, prereg, row)
        print({'CPU_model_roles': sorted(ROLES), 'methods': sorted(models), 'baseline': review})
    elif args.command in ('run', 'resume'):
        coordinate(lock, prereg, row, manifest, args.command == 'resume')
    else:
        attempt = args.attempt
        if attempt is None or attempt.resolve() != attempt or attempt.parent != RUN:
            parser.error('--attempt must name a reproduction attempt in the project')
        if args.command == 'worker':
            return worker(attempt, lock, prereg, row, models)
        if not (attempt / 'FINISHED.json').is_file():
            raise ValueError('cannot audit an incomplete attempt')
        print(collect_review(attempt, lock, prereg, row, manifest))


if __name__ == '__main__':
    sys.exit(main())
