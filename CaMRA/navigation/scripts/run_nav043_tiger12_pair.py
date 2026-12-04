"""Run the approved tiger12 pair once in an exclusive output directory."""
import argparse
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from nav067_sources import NAV, ROOT, LEVELS, REGISTRATION, load, networks, sha, verify_prereg
from nav067_runtime import bind_local_locomotion, guarded_application, persist
from nav043_process_cleanup_v2 import stop_group
from prepare_nav043_tiger12_pair import PYTHON, check_hashes, pinned_json

PROPOSAL = NAV/'config/nav043_tiger12_pair90_proposal_v1.json'
APPROVAL = NAV/'config/nav043_tiger12_pair90_approval_v1.json'
OUTPUT = Path('/pub/data/caohy/work/camra_navigation/nav043_tiger12_pair90_v1')
OPENGL = '/pub/data/caohy/run/camra-tiger12-navigation/os-libraries/root/usr/lib/x86_64-linux-gnu'
METHODS = ('uncalibrated', 'full')


def approved():
    approval = load(APPROVAL)
    if approval['status'] != 'APPROVED' or approval['proposal_sha256'] != sha(PROPOSAL):
        raise ValueError('approval does not bind the exact proposal')
    if sha(APPROVAL) != APPROVAL.with_suffix('.json.sha256').read_text().strip():
        raise ValueError('approval identity mismatch')
    reg = load(PROPOSAL)
    report = ROOT/reg['map_manifest']['path']
    if (sha(report) != reg['map_manifest']['sha256']
            or sha(report) != approval['map_manifest_sha256']):
        raise ValueError('approved map manifest identity mismatch')
    return reg, load(report), approval


def context(*, load_networks=False):
    reg, maps, approval = approved()
    if (socket.getfqdn() != reg['host'] or not os.environ.get('TMUX_PANE')
            or sys.executable != PYTHON or str(OUTPUT) != reg['output_root']):
        raise ValueError('requires the registered host, tmux, interpreter and output root')
    check_hashes({ROOT/name: digest for name,digest in approval['execution_sources'].items()})
    isaac = importlib.util.find_spec('isaaclab')
    if (not isaac or isaac.origin != maps['isaaclab_origin']
            or sha(isaac.origin) != maps['isaaclab_sha256']
            or not Path(isaac.origin).resolve().is_relative_to(Path(reg['isaaclab_root']).resolve())):
        raise ValueError('installed Isaac Lab identity mismatch')
    if (maps['map_seed'] != reg['map_seed']
            or [row['level'] for row in maps['maps']] != list(LEVELS)
            or reg['method_order'] != list(METHODS)):
        raise ValueError('map or method order differs from the approved pair')
    plan = load(ROOT/'doc/plan/20261109_camra_navigation_implementation.json')
    states = {t['id']:t['status'] for t in plan['tasks']}
    ready = next(t['id'] for t in plan['tasks'] if not t['status']
                 and all(states[d] for d in t['depends_on']))
    if ready != 'NAV-043' or plan['document']['version'] != '1.5.1':
        raise ValueError('NAV-043 is not the current task')
    pair_path = NAV/'config/nav066_decision_prereg_v2.json'
    pair = pinned_json(pair_path)
    timeout = pinned_json(NAV/'config/nav043_timeout_extension_v1.json')
    pilot_path = Path(timeout['pilot_manifest'])
    protected = {NAV/k:v for k,v in pair['implementation_hashes'].items()}
    protected.update(pair['protected_hashes'])
    protected.update({c['checkpoint']:c['checkpoint_sha256'] for c in pair['six_candidates']})
    protected[pilot_path] = timeout['sealed_hashes'][str(pilot_path)]
    check_hashes(protected)
    pilot = load(pilot_path)
    prereg, train_pin = verify_prereg(REGISTRATION)
    if (sha(pair_path) != maps['pair_sha256'] or sha(pilot_path) != maps['pilot_sha256']
            or train_pin != maps['training_sha256']
            or pilot['candidates'] != pair['selected_candidates']
            or prereg['environment']['t_max_s'] != 45.
            or prereg['implementation_versions']['observation'] != 'obs-v7'
            or len(protected) != maps['verified_source_count']):
        raise ValueError('frozen pair or original pilot binding mismatch')
    nets = None
    if load_networks:
        nav = load(NAV/prereg['binding']['navigation_contract']['path'])
        nets = networks(pair, prereg, nav)
        if set(nets) != set(METHODS):
            raise ValueError('selected network pair mismatch')
    return reg, maps, pilot, prereg, nets, len(protected)


def gpu_ready(reg):
    gpu = str(reg['physical_gpu_index'])
    device = subprocess.check_output([
        'nvidia-smi', '-i', gpu, '--query-gpu=index,uuid,memory.used',
        '--format=csv,noheader,nounits'], text=True).strip().split(', ')
    apps = subprocess.check_output([
        'nvidia-smi', '-i', gpu, '--query-compute-apps=pid,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True).strip()
    if device[:2] != [gpu, reg['physical_gpu_uuid']]:
        raise ValueError(f'registered GPU identity mismatch: {device}')
    if apps or int(device[2]) > 100:
        raise ValueError(f'registered GPU {gpu} busy: {device[2]} MiB; compute processes: {apps}')
    return {'index':int(gpu), 'uuid':device[1], 'memory_used_MiB':int(device[2])}


def launch_environment(reg):
    return {**os.environ, 'CUDA_VISIBLE_DEVICES':reg['physical_gpu_uuid'],
            'OMP_NUM_THREADS':'1', 'LD_LIBRARY_PATH':OPENGL + (
                ':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')}


def child(level):
    reg, maps, manifest, prereg, nets, count = context(load_networks=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != reg['physical_gpu_uuid']:
        raise ValueError('child CUDA visibility differs from the approved GPU')
    out = OUTPUT/level
    if (load(out/'STARTED.json')['approval_sha256'] != sha(APPROVAL)
            or (out/'ENTRY.json').exists()):
        raise ValueError('invalid or consumed child slot')
    origin = bind_local_locomotion(NAV)
    persist(out/'ENTRY.json', {'at':datetime.now().astimezone().isoformat(),
        'pid':os.getpid(), 'python':sys.executable, 'argv':sys.argv, 'cwd':str(Path.cwd()),
        'tmux':os.environ['TMUX'], 'tmux_pane':os.environ.get('TMUX_PANE'),
        'local_locomotion':origin, 'protected_hashes_checked':count})
    def factory():
        from isaaclab.app import AppLauncher
        return AppLauncher(headless=True, device='cuda:0', multi_gpu=False).app
    def work():
        from isaaclab.sim import SimulationContext
        original = SimulationContext.step
        counter = {'calls':0, 'max':reg['limits']['per_application_physics_calls'],
            'native_initialization_steps':'not observable by the explicit Python step guard'}
        def counted(sim, *args, **kwargs):
            if counter['calls'] >= counter['max']:
                raise ValueError('application physical step cap reached')
            counter['calls'] += 1
            return original(sim, *args, **kwargs)
        SimulationContext.step = counted
        try:
            from nav043_tiger12_pair_simulation import simulate
            row = next(r for r in maps['maps'] if r['level'] == level)
            return simulate(row, out, manifest, prereg, nets, 'cuda:0', METHODS)
        finally:
            persist(out/'physical_step_accounting.json', counter)
            SimulationContext.step = original
    return guarded_application(out, factory, work)


def coordinate():
    reg, maps, _, prereg, _, count = context(load_networks=True)
    gpu = gpu_ready(reg)
    if OUTPUT.exists():
        raise ValueError('registered output root has already been used')
    git_head = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(['git','status','--porcelain=v1',
        '--untracked-files=normal','--ignore-submodules=untracked'], cwd=ROOT, text=True)
    OUTPUT.mkdir(exist_ok=False)
    persist(OUTPUT/'OWNER.json', {'at':datetime.now().astimezone().isoformat(),
        'pid':os.getpid(), 'host':socket.getfqdn(), 'python':sys.executable,
        'approval_sha256':sha(APPROVAL), 'protected_hashes_checked':count,
        'tmux':os.environ['TMUX'], 'tmux_pane':os.environ.get('TMUX_PANE'),
        'gpu':gpu, 'git_head':git_head, 'git_status':git_status})
    starts = 0
    before_all = time.monotonic()
    deadline = before_all + reg['limits']['gpu_wall_s'] - 20.
    env = launch_environment(reg)
    try:
        for level in LEVELS:
            if time.monotonic() >= deadline:
                raise TimeoutError('batch deadline reached before next application')
            gpu_ready(reg)
            out = OUTPUT/level
            out.mkdir(exist_ok=False)
            starts += 1
            persist(out/'STARTED.json', {'at':datetime.now().astimezone().isoformat(),
                'application_index':starts, 'approval_sha256':sha(APPROVAL),
                'max_physical_episodes':len(METHODS), 'max_initial_W_queries':5*len(METHODS),
                'reserved_explicit_steps':reg['limits']['per_application_physics_calls']})
            command = [PYTHON,'-u','-B',str(Path(__file__).resolve()),'--child',level]
            with (out/'stdout.log').open('x') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True, env=env)
                persist(out/'PROCESS.json', {'pid':process.pid, 'command':command,
                    'cwd':str(ROOT), 'CUDA_VISIBLE_DEVICES':env['CUDA_VISIBLE_DEVICES'], 'automatic_retry':False})
                cleanup = None
                while process.poll() is None:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0 or (out/'ERROR.json').exists():
                        cleanup = stop_group(process)
                        break
                    try:
                        process.wait(timeout=min(5., remaining))
                    except subprocess.TimeoutExpired:
                        pass
            elapsed = time.monotonic()-before_all
            persist(out/'EXIT.json', {'exit_code':process.returncode,
                'cumulative_gpu_wall_s':elapsed, 'cleanup':cleanup})
            if (process.returncode != 0 or cleanup is not None
                    or (out/'ERROR.json').exists() or not (out/'FINISHED.json').is_file()):
                raise ValueError('infrastructure/evidence failure: '+level)
            from audit_nav043_tiger12_pair import review_application
            row = next(row for row in maps['maps'] if row['level'] == level)
            persist(out/'SAVED_REVIEW.json', review_application(out, row, prereg, reg))
            print('PAIR90_APPLICATION_FINISHED', level, flush=True)
        persist(OUTPUT/'FINISHED.json', {'applications':starts,
            'gpu_wall_s':time.monotonic()-before_all,
            'requires_saved_evidence_review':True, 'NAV_043_pass':False, 'G5_pass':False})
        return 0
    except BaseException as error:
        persist(OUTPUT/'HELD.json', {'error':repr(error), 'applications':starts,
            'gpu_wall_s':time.monotonic()-before_all, 'automatic_retry':False,
            'NAV_043_pass':False, 'G5_pass':False})
        raise
    finally:
        from audit_nav043_tiger12_pair import summarize
        persist(OUTPUT/'REVIEW.json', summarize(OUTPUT, reg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--check-sources', action='store_true')
    parser.add_argument('--child', choices=LEVELS)
    args = parser.parse_args()
    if args.check or args.check_sources:
        reg, _, _, _, _, count = context(load_networks=True)
        if OUTPUT.exists():
            raise ValueError('attempt already exists')
        print('PAIR90_SOURCE_PREFLIGHT_PASS', count, flush=True)
        if args.check:
            print('PAIR90_PREFLIGHT_PASS', gpu_ready(reg), flush=True)
        return 0
    return child(args.child) if args.child else coordinate()


if __name__ == '__main__':
    raise SystemExit(main())
