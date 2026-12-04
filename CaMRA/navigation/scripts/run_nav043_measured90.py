"""Run the authorized three-map measured-work pilot on tiger12."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import run_nav043_tiger12_pair as prior
from nav043_process_cleanup_v2 import stop_group
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav067_sources import LEVELS, NAV, ROOT, load, sha
from run_nav043_tiger12_pair_l40 import require_assigned_cuda

OUTPUT = prior.OUTPUT.with_name('nav043_tiger12_measured90_v1')
CONFIG = NAV/'config/nav043_tiger12_measured90_v1.json'
ENTRY = Path(__file__).resolve()


def context():
    config = load(CONFIG)
    for path, digest in config['sources'].items():
        if sha(ROOT/path) != digest:
            raise ValueError(f'frozen source changed: {path}')
    _, maps, pilot, prereg, nets, count = prior.context(load_networks=True)
    if (config['status'] != 'APPROVED' or config['root'] != str(OUTPUT)
            or tuple(config['gpus']) != LEVELS or config['max_calls_per_map'] != 20000
            or config['max_gpu_seconds'] != 10800):
        raise ValueError('measured pilot allocation mismatch')
    return config, maps, pilot, prereg, nets, count


def run_map(level, config, maps, pilot, prereg, net):
    out = OUTPUT/level
    gpu = config['gpus'][level]
    owner = load(OUTPUT/'OWNER.json')
    if (owner['registration_sha256'] != sha(CONFIG)
            or os.environ['CUDA_VISIBLE_DEVICES'] != gpu['physical_gpu_uuid']):
        raise ValueError('child registration or GPU mismatch')
    persist(out/'ENTRY.json', {'pid': os.getpid(), 'local_locomotion': bind_local_locomotion(NAV)})

    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device='cuda:0', multi_gpu=False,
                           kit_args=f'--portable-root {out}/kit').app

    def work():
        from isaaclab.sim import SimulationContext
        from nav043_measured_simulation import simulate

        original = SimulationContext.step
        calls = 0
        cuda_uuids = None

        def counted(sim, *args, **kwargs):
            nonlocal calls, cuda_uuids
            if calls >= config['max_calls_per_map']:
                raise RuntimeError('explicit physical step limit reached')
            calls += 1
            value = original(sim, *args, **kwargs)
            if calls == 201:
                cuda_uuids = require_assigned_cuda(gpu)
            return value

        SimulationContext.step = counted
        try:
            row = next(row for row in maps['maps'] if row['level'] == level)
            return simulate(row, out, pilot, prereg, net, 'cuda:0')
        finally:
            SimulationContext.step = original
            if cuda_uuids is None:
                cuda_uuids = require_assigned_cuda(gpu)
            persist(out/'physics.json', {'explicit_calls': calls, 'cuda_uuids': cuda_uuids})

    return guarded_application(out, factory, work)


def coordinate(config, count):
    gpus = config['gpus']
    probes = {level: prior.gpu_ready(gpu) for level, gpu in gpus.items()}
    OUTPUT.mkdir()
    persist(OUTPUT/'OWNER.json', {'pid': os.getpid(), 'tmux_pane': os.environ['TMUX_PANE'],
        'python': sys.executable, 'cwd': str(ROOT), 'command': sys.argv,
        'registration_sha256': sha(CONFIG), 'protected_hashes_checked': count,
        'gpu': probes, 'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                             cwd=ROOT, text=True).strip()})
    running = {}
    exits = {}

    def record_exit(level, cleanup=None):
        process, started = running.pop(level)
        exits[level] = {'exit_code': process.returncode, 'gpu_seconds': time.monotonic()-started,
                        'cleanup': cleanup}
        persist(OUTPUT/level/'EXIT.json', exits[level])

    try:
        for level, gpu in gpus.items():
            prior.gpu_ready(gpu)
            out = OUTPUT/level
            out.mkdir()
            env = prior.launch_environment(gpu)
            env.update(UNITREE_MODEL_DIR=config['asset_root'], OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', OMNI_KIT_ACCEPT_EULA='YES')
            argv = [sys.executable, '-B', '-u', str(ENTRY), '--level', level]
            started = time.monotonic()
            with (out/'stdout.log').open('x') as log:
                proc = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            running[level] = (proc, started)
            persist(out/'PROCESS.json', {'pid': proc.pid, 'argv': argv, 'gpu': probes[level]})
            print('STARTED', level, proc.pid, flush=True)

        while running:
            for level, (proc, _) in list(running.items()):
                out = OUTPUT/level
                if (out/'ERROR.json').exists():
                    raise RuntimeError(f'application error: {level}')
                if proc.poll() is not None:
                    record_exit(level)
                    if proc.returncode or not (out/'FINISHED.json').is_file() or not (out/'physics.json').is_file():
                        raise RuntimeError(f'application or evidence incomplete: {level}')
                    print('FINISHED', level, flush=True)
            allocated = sum(row['gpu_seconds'] for row in exits.values())
            allocated += sum(time.monotonic()-started for _, started in running.values())
            if allocated >= config['max_gpu_seconds'] - 90:
                raise TimeoutError('GPU allocation reached cleanup reserve')
            if running:
                time.sleep(2.)
        persist(OUTPUT/'FINISHED.json', {'exit': exits})
    except BaseException as error:
        for level, (proc, _) in list(running.items()):
            record_exit(level, stop_group(proc))
        persist(OUTPUT/'HELD.json', {'exit': exits, 'error': repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--level', choices=LEVELS)
    args = parser.parse_args()
    config, maps, pilot, prereg, nets, count = context()
    if args.level:
        return run_map(args.level, config, maps, pilot, prereg, nets['full'])
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if args.check:
        for gpu in config['gpus'].values():
            print('GPU', prior.gpu_ready(gpu), flush=True)
        print('PROTECTED_SOURCES', count, flush=True)
        return 0
    return coordinate(config, count)


if __name__ == '__main__':
    raise SystemExit(main())
