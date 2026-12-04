"""Schedule the approved NAV-043 map pairs on separate L40s."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import run_nav043_tiger12_pair as base
from nav043_process_cleanup_v2 import stop_group
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import LEVELS, NAV, ROOT, load, sha
from prepare_nav043_tiger12_pair import check_hashes, pinned_json

SCHEDULE = NAV/'config/nav043_tiger12_pair90_l40_v2.json'
OUTPUT = base.OUTPUT


def context(*, networks=False):
    reg, maps, pilot, prereg, nets, count = base.context(load_networks=networks)
    schedule = pinned_json(SCHEDULE)
    if (schedule['status'] != 'APPROVED' or schedule['prior_approval_sha256'] != sha(base.APPROVAL)
            or schedule['gpu_seconds'] != reg['limits']['gpu_wall_s']
            or list(schedule['placement']) != list(LEVELS)
            or len({gpu['physical_gpu_uuid'] for gpu in schedule['placement'].values()}) != len(LEVELS)):
        raise ValueError('GPU schedule differs from the approved allocation')
    check_hashes({ROOT/name:digest for name,digest in schedule['sources'].items()})
    return reg, maps, pilot, prereg, nets, count, schedule


def require_assigned_cuda(gpu):
    devices = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True)
    own = set()
    for line in devices.splitlines():
        uuid, pid = line.split(', ')
        if pid == str(os.getpid()):
            own.add(uuid)
    if own != {gpu['physical_gpu_uuid']}:
        raise ValueError(f'Isaac CUDA process placement differs: {sorted(own)}')
    return sorted(own)


def child(level):
    reg, maps, pilot, prereg, nets, count, schedule = context(networks=True)
    gpu = schedule['placement'][level]
    out = OUTPUT/level
    started = load(out/'STARTED.json')
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != gpu['physical_gpu_uuid']
            or started['schedule_sha256'] != sha(SCHEDULE)
            or started['gpu']['uuid'] != gpu['physical_gpu_uuid']):
        raise ValueError('child GPU or authorization mismatch')
    persist(out/'ENTRY.json', {'pid':os.getpid(), 'argv':sys.argv,
        'cwd':str(Path.cwd()), 'python':sys.executable, 'tmux_pane':os.environ['TMUX_PANE'],
        'protected_hashes_checked':count, 'local_locomotion':bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device='cuda:0', multi_gpu=False,
                           kit_args=f'--portable-root {out}/kit').app

    def work():
        from isaaclab.sim import SimulationContext
        from nav043_tiger12_pair_simulation import simulate

        original = SimulationContext.step
        counter = {'calls':0, 'max':reg['limits']['per_application_physics_calls'],
                   'native_initialization_steps':'outside the explicit Python guard'}
        proved = False

        def counted(sim, *args, **kwargs):
            nonlocal proved
            if counter['calls'] >= counter['max']:
                raise ValueError('application physical step cap reached')
            counter['calls'] += 1
            result = original(sim, *args, **kwargs)
            if not proved and (out/base.METHODS[0]/'warmup.json').is_file():
                actual = require_assigned_cuda(gpu)
                persist(out/'CUDA_PHYSICS_READY.json', {
                    'pid':os.getpid(), 'assigned_cuda_uuids':actual,
                    'explicit_physics_calls':counter['calls'], 'level':level})
                proved = True
            return result

        SimulationContext.step = counted
        try:
            row = next(r for r in maps['maps'] if r['level'] == level)
            code = simulate(row, out, pilot, prereg, nets, 'cuda:0', base.METHODS)
            if not proved:
                actual = require_assigned_cuda(gpu)
                persist(out/'CUDA_PHYSICS_READY.json', {
                    'pid':os.getpid(), 'assigned_cuda_uuids':actual,
                    'explicit_physics_calls':counter['calls'], 'level':level})
            return code
        finally:
            SimulationContext.step = original
            persist(out/'physical_step_accounting.json', counter)

    return guarded_application(out, factory, work)


def coordinate(reg, maps, prereg, count, schedule):
    from audit_nav043_tiger12_pair import review_application, summarize

    placement = schedule['placement']
    preflight = {level:base.gpu_ready(gpu) for level,gpu in placement.items()}
    head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=normal',
                                      '--ignore-submodules=untracked'], cwd=ROOT, text=True)
    OUTPUT.mkdir(exist_ok=False)
    persist(OUTPUT/'OWNER.json', {'pid':os.getpid(), 'host':reg['host'], 'python':base.PYTHON,
        'at':datetime.now().astimezone().isoformat(), 'tmux_pane':os.environ['TMUX_PANE'],
        'schedule_sha256':sha(SCHEDULE), 'prior_approval_sha256':sha(base.APPROVAL),
        'protected_hashes_checked':count, 'git_head':head, 'git_status':dirty, 'gpu':preflight})
    running, used, pending_review = {}, {}, []
    started_levels = []
    opened = time.monotonic()

    def start(level):
        gpu = placement[level]
        ready = base.gpu_ready(gpu)
        out = OUTPUT/level
        out.mkdir()
        persist(out/'STARTED.json', {'gpu':ready, 'schedule_sha256':sha(SCHEDULE),
            'application_index':len(started_levels)+1, 'at':datetime.now().astimezone().isoformat(),
            'reserved_explicit_steps':reg['limits']['per_application_physics_calls']})
        argv = [base.PYTHON, '-B', '-u', str(Path(__file__).resolve()), '--child', level]
        env = base.launch_environment(gpu)
        env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                   UNITREE_MODEL_DIR=schedule['asset_root'])
        begin = time.monotonic()
        with (out/'stdout.log').open('x') as log:
            process = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            running[level] = (process, begin)
            started_levels.append(level)
        persist(out/'PROCESS.json', {'pid':process.pid, 'command':argv, 'cwd':str(ROOT),
            'CUDA_VISIBLE_DEVICES':env['CUDA_VISIBLE_DEVICES']})
        print('APPLICATION_STARTED', level, ready['index'], process.pid, flush=True)

    def close(level, cleanup=None):
        process, begin = running.pop(level)
        used[level] = time.monotonic()-begin
        out = OUTPUT/level
        persist(out/'EXIT.json', {'exit_code':process.returncode,
                                 'allocated_gpu_s':used[level], 'cleanup':cleanup})

    def ledger():
        return {'applications':len(started_levels), 'started_levels':started_levels,
                'allocated_gpu_s_by_level':used, 'allocated_gpu_s':sum(used.values()),
                'elapsed_wall_s':time.monotonic()-opened, 'NAV_043_pass':False, 'G5_pass':False}

    try:
        start(LEVELS[0])
        pending = list(LEVELS[1:])
        while running or pending:
            for level, (process, _) in list(running.items()):
                out = OUTPUT/level
                if (out/'ERROR.json').exists():
                    raise RuntimeError(f'Isaac application error: {level}')
                if process.poll() is None:
                    continue
                close(level)
                if (process.returncode or not (out/'FINISHED.json').is_file()
                        or not (out/'CUDA_PHYSICS_READY.json').is_file()):
                    raise RuntimeError(f'application or runtime proof incomplete: {level}')
                pending_review.append(level)

            if pending and (OUTPUT/LEVELS[0]/'CUDA_PHYSICS_READY.json').is_file():
                for level in pending:
                    start(level)
                pending.clear()

            now = time.monotonic()
            allocated = sum(used.values())+sum(now-begin for _,begin in running.values())
            # Reserve polling and process-group shutdown time across all three slots.
            if allocated >= schedule['gpu_seconds']-90:
                raise TimeoutError('aggregate GPU allocation reached its cleanup reserve')
            if running:
                time.sleep(1.)

        for level in pending_review:
            out = OUTPUT/level
            row = next(r for r in maps['maps'] if r['level'] == level)
            persist(out/'SAVED_REVIEW.json', review_application(out, row, prereg, reg))
            print('APPLICATION_REVIEWED', level, flush=True)
        persist(OUTPUT/'FINISHED.json', ledger())
    except BaseException as error:
        for level, (process, _) in list(running.items()):
            close(level, stop_group(process))
        persist(OUTPUT/'HELD.json', {**ledger(), 'error':repr(error)})
        raise
    finally:
        persist(OUTPUT/'REVIEW.json', summarize(OUTPUT, reg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true')
    group.add_argument('--child', choices=LEVELS)
    args = parser.parse_args()
    if args.child:
        return child(args.child)
    reg, maps, _, prereg, _, count, schedule = context(networks=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if args.check:
        print('SOURCE_CHECKED', count)
        for level, gpu in schedule['placement'].items():
            print('GPU_CHECKED', level, base.gpu_ready(gpu))
        return 0
    return coordinate(reg, maps, prereg, count, schedule)


if __name__ == '__main__':
    raise SystemExit(main())
