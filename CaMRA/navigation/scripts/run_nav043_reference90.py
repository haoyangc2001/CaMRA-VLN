"""Execute the approved NAV-043 CPU reference routes on the 90-second candidate."""

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
from time import monotonic

from camra_calibration.nominal import wrap_angle
from camra_navigation.costs import DT_NAV_S, JCostModel
from camra_navigation.envs.horizon90 import NominalHorizon90
from camra_navigation.horizon import PROFILE
from camra_navigation.maps.generator import MapSpec
from camra_navigation.maps.geometry import SafetyGeometry, boundary_margin, nominal_margin
from camra_navigation.observation import COMMAND_MAX, Z_REF_J


NAV = Path(__file__).resolve().parents[1]
ROOT = NAV.parents[1]
OUTPUT = Path('/pub/data/caohy/work/camra_navigation/nav043_tiger12_reference90_v1')
PYTHON = '/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python'
LEVELS = ('L1_empty', 'L2_single_detour', 'L3_multi_path')
SPEEDS = (.30, .35, .40)
TURN_LIMIT_RAD_S = .33
POSITION_TOL_M = 1.e-8
HEADING_TOL_RAD = 1.e-8
MAX_STEPS = PROFILE.step_cap(DT_NAV_S)
MAX_WALL_S = 3600
INPUTS = {
    'config/navigation_horizon_v2.json':
        'c597d82b1888240159e1beb7831dd63416a9229ef35510e6e96c8f7806aacc5e',
    'config/nav043_tiger12_pair90_approval_v1.json':
        '04ef7560067a78665c94bbba41177acc18e3ff87ee42a87401488952517862a4',
    'config/training_loop_prereg_terminal_tail_v1.json':
        '6ba8f849d9487cbaf1141f60ff0228997a03bb9f0e681909741a8d187ca8feb4',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Source hash mismatch: {path}')
    return json.loads(path.read_bytes())


def write_new(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


@dataclass
class RouteCommands:
    targets: tuple[tuple[float, float], ...]
    speed_mps: float
    next_target: int = 0

    def action(self, pose):
        x, y, yaw = pose
        while self.next_target < len(self.targets):
            tx, ty = self.targets[self.next_target]
            dx, dy = tx - x, ty - y
            distance = math.hypot(dx, dy)
            if distance <= POSITION_TOL_M:
                self.next_target += 1
                continue
            error = wrap_angle(math.atan2(dy, dx) - yaw)
            if abs(error) > HEADING_TOL_RAD:
                yaw_rate = math.copysign(min(abs(error) / DT_NAV_S, TURN_LIMIT_RAD_S), error)
                return (0., 0., yaw_rate / COMMAND_MAX[2])
            speed = min(self.speed_mps, distance / DT_NAV_S)
            return (speed / COMMAND_MAX[0], 0., 0.)
        raise RuntimeError('Final waypoint reached without a goal event')


def run_case(spec, targets, speed, geom, cost, prereg, deadline):
    stagnation = prereg['stagnation']
    severity = prereg['safety_continuity']
    # The reference controller ignores the balance. This anchor keeps the
    # standard signed ledger active while collecting the actual reference cost.
    env = NominalHorizon90(
        spec, geom, cost, z0_J=Z_REF_J, r_goal_m=prereg['environment']['r_goal_m'],
        stagnation_window_s=stagnation['window_s'],
        stagnation_min_displacement_m=stagnation['min_displacement_m'],
        safety_severity_enabled=severity['enabled'],
        safety_severity_floor=severity['severity_floor'],
        safety_severity_ref_depth_m=severity['severity_ref_depth_m'],
    )
    program = RouteCommands(targets, speed)
    for _ in range(MAX_STEPS):
        if monotonic() >= deadline:
            raise TimeoutError('Approved wall-clock limit reached')
        result = env.step(program.action(env.pose))
        if result.done:
            break
    if not env.done:
        raise RuntimeError('Nominal environment failed to terminate at the time limit')

    trace = env.trace()
    result = trace['result']
    positions = [trace['initial_pose'][:2]]
    positions.extend(step['pose_after'][:2] for step in trace['steps'])
    obstacles = [obstacle.polygon() for obstacle in spec.obstacles()]
    wall_margin = min(boundary_margin(pos, spec.extent, geom) for pos in positions)
    obstacle_margin = min((nominal_margin(pos, obstacle, geom)
                           for pos in positions for obstacle in obstacles), default=None)
    sampled_margin = wall_margin if obstacle_margin is None else min(wall_margin, obstacle_margin)
    feasible = result['label'] == 'goal_reached' and result['safety_y'] == 0. and sampled_margin > 0.
    summary = {
        'level': spec.level, 'map_id': spec.map_id, 'speed_mps': speed,
        'label': result['label'], 'steps': result['n_steps'], 'elapsed_s': result['t_s'],
        'final_goal_distance_m': result['goal_distance_m'],
        'safety_y': result['safety_y'], 'danger_steps': result['danger_steps'],
        'min_sampled_wall_margin_m': wall_margin,
        'min_sampled_obstacle_margin_m': obstacle_margin,
        'min_sampled_inflated_margin_m': sampled_margin,
        'nominal_work_J': result['cost_nom_J'], 'margin_adjusted_work_J': result['cost_model_J'],
        'nominal_feasible': feasible, 'reference_candidate_J': result['cost_nom_J'] if feasible else None,
    }
    return {'targets': targets, 'speed_mps': speed, 'episode': trace}, summary


def main():
    if len(sys.argv) != 1 or socket.gethostname().split('.')[0] != 'tiger12' or not os.environ.get('TMUX'):
        raise ValueError('Run the approved batch on tiger12 in tmux without overrides')
    if sys.executable != PYTHON or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Use the registered interpreter with CPU-only visibility')

    profile, pair, prereg = [read_checked(NAV / name, sha) for name, sha in INPUTS.items()]
    PROFILE.require_binding(profile['time_binding'])
    maps_file = 'reports/nav043_tiger12_pair_cpu_preflight_v1.json'
    maps = read_checked(NAV / maps_file, pair['map_manifest_sha256'])['maps']
    if [row['level'] for row in maps] != list(LEVELS):
        raise ValueError('Map order or selection differs from the approved batch')

    sources = {str(NAV / name): sha for name, sha in INPUTS.items()}
    sources[str(NAV / maps_file)] = pair['map_manifest_sha256']
    for key in ('footprint', 'margins', 'geometry_contract', 'power_model',
                'calibration_nominal_source', 'calibration_geometry_source',
                'calibration_power_source'):
        binding = prereg['binding'][key]
        sources[str((NAV / binding['path']).resolve())] = binding['sha256']
    sources.update({str(ROOT / name): sha for name, sha in profile['source_hashes'].items()})
    for path, sha in sources.items():
        if digest(Path(path)) != sha:
            raise ValueError(f'Source hash mismatch: {path}')
    for path in (Path(__file__), NAV / 'src/camra_navigation/envs/horizon90.py',
                 NAV / 'src/camra_navigation/horizon.py', NAV / 'src/camra_navigation/maps/geometry.py',
                 NAV / 'src/camra_navigation/costs.py', NAV / 'src/camra_navigation/maps/generator.py'):
        sources[str(path.resolve())] = digest(path)

    def bound(key):
        return str(NAV / prereg['binding'][key]['path'])

    geom = SafetyGeometry.from_frozen(bound('footprint'), bound('margins'), bound('geometry_contract'))
    cost = JCostModel.from_frozen(bound('power_model'), bound('margins'), variant='full')
    cases = []
    for row in maps:
        spec = MapSpec.from_dict(row['spec'])
        if spec.geometry_hash() != row['geometry_hash'] or not row['admission']['admitted']:
            raise ValueError(f'Unregistered geometry: {spec.map_id}')
        polyline = row['admission']['route']['polyline']
        # Preserve the registered pose and exact goal instead of using snapped
        # grid endpoints as extra waypoints.
        targets = tuple(tuple(point) for point in polyline[1:-1]) + (spec.goal,)
        cases.extend((spec, targets, speed) for speed in SPEEDS)

    OUTPUT.mkdir()
    started = monotonic()
    owner = {
        'task': 'NAV-043', 'approval': '用户确认CPU三图三档试验',
        'started_at': datetime.now().astimezone().isoformat(),
        'host': socket.getfqdn(), 'tmux_pane': os.environ['TMUX_PANE'], 'pid': os.getpid(),
        'python': sys.executable, 'cwd': str(Path.cwd()), 'argv': sys.argv,
        'time_binding': profile['time_binding'], 'speeds_mps': SPEEDS,
        'turn_limit_rad_s': TURN_LIMIT_RAD_S, 'initial_diagnostic_balance_J': Z_REF_J,
        'limits': {'nominal_episodes': len(cases), 'steps_per_episode': MAX_STEPS,
                   'total_steps': len(cases) * MAX_STEPS, 'wall_s': MAX_WALL_S,
                   'physical_episodes': 0, 'gpu': 0, 'W_queries': 0, 'training_updates': 0,
                   'calibration_fits': 0},
        'source_hashes': sources,
    }
    write_new(OUTPUT / 'OWNER.json', owner)
    results = []
    try:
        for spec, targets, speed in cases:
            trace, summary = run_case(spec, targets, speed, geom, cost, prereg, started + MAX_WALL_S)
            name = f'{spec.level}-{round(speed * 100):02d}.json'
            path = OUTPUT / name
            write_new(path, trace)
            results.append({**summary, 'trace': name, 'sha256': digest(path)})
            print(spec.level, f'{speed:.2f}', summary['label'], summary['nominal_feasible'], flush=True)
        write_new(OUTPUT / 'REVIEW.json', {
            'schema': 'camra-nav043-reference90-review-v1', 'owner': owner,
            'slots': results, 'total_steps': sum(row['steps'] for row in results),
            'wall_s': monotonic() - started, 'scope': 'exposed integration pilot, nominal CPU only',
            'physical_validated': False, 'NAV_043_pass': False, 'G5_pass': False,
        })
    except Exception as error:
        write_new(OUTPUT / 'HELD.json', {'completed_slots': results, 'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
