"""Compute geometric NAV-044 references without policy calls or simulation."""

import argparse
import math
import os
from pathlib import Path
import socket
import sys

from nav067_sources import NAV, REGISTRATION, ROOT, load, sha, verify_prereg, write_new
from prepare_nav043_tiger12_pair import PYTHON

from camra_calibration.power import PowerModel
from camra_navigation.costs import DT_NAV_S
from camra_navigation.frames import wrap_angle
from camra_navigation.maps import generator, geometry


def reference_commands(points, start_yaw, speed_mps, turn_rate_rad_s):
    """Price full segments, with an in-place turn before each translation."""
    commands = []
    yaw = start_yaw
    for start, end in zip(points[:-1], points[1:], strict=True):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        heading = math.atan2(dy, dx)
        turn = wrap_angle(heading - yaw)
        turn_steps = math.ceil(abs(turn) / (turn_rate_rad_s * DT_NAV_S))
        if turn_steps:
            commands.extend([(0., 0., turn / (turn_steps * DT_NAV_S))] * turn_steps)
        forward_steps = math.ceil(length / (speed_mps * DT_NAV_S))
        commands.extend([(length / (forward_steps * DT_NAV_S), 0., 0.)] * forward_steps)
        yaw = heading
    return commands


def clean_reference(entry, design, geom, power, speed_mps, turn_rate_rad_s):
    spec = generator.build(entry['level'], entry['seed'], design)
    if spec.geometry_hash() != entry['geometry_hash'] or spec.map_id != entry['map_id']:
        raise ValueError(f'Frozen map identity differs: {entry["map_id"]}')
    inflated = [obstacle.polygon().inflate(geom.inflation_radius_m)
                for obstacle in spec.obstacles()]
    for route in generator.routes(spec, geom):
        points = route['polyline']
        if not route['feasible'] or any(geometry.boundary_margin(p, spec.extent, geom) <= 0
                                        for p in points):
            continue
        if any(geometry.segment_intersects_polygon(a, b, obstacle)
               for a, b in zip(points[:-1], points[1:], strict=True) for obstacle in inflated):
            continue
        commands = reference_commands(points, spec.start_yaw, speed_mps, turn_rate_rad_s)
        if not commands:
            raise ValueError(f'Empty reference command program: {spec.map_id}')
        command_points = [*commands, commands[-1]]
        in_domain, violations = power.in_domain(command_points)
        if not in_domain:
            raise ValueError(f'Reference exceeds the power model command domain: {violations}')
        ref_J = power.j_nom(command_points)
        if not math.isfinite(ref_J) or ref_J <= 0:
            raise ValueError(f'Invalid reference work: {spec.map_id}')
        return {**entry, 'polyline': points, 'route_m': route['length_m'],
                'commands_10hz': len(commands), 'reference_command_duration_s': len(commands) * DT_NAV_S,
                'reference_nominal_J': ref_J}
    raise ValueError(f'No reference route clears the frozen buffers: {spec.map_id}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if (socket.getfqdn() != 'tiger12.ios.ac.cn' or not os.environ.get('TMUX_PANE')
            or sys.executable != PYTHON or os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise ValueError('Use the registered tiger12 interpreter, tmux and CPU-only visibility')
    if args.report.exists():
        raise FileExistsError(args.report)
    prereg, training_sha = verify_prereg(REGISTRATION)
    paths = {key: (NAV / prereg['binding'][key]['path']).resolve() for key in
             ('map_design', 'split', 'power_model', 'footprint', 'margins', 'geometry_contract')}
    split = load(paths['split'])
    clean = split['splits']['final_clean']
    if (split['locks']['final_evaluated'] or clean['n_maps'] != 6 or len(clean['maps']) != 6):
        raise ValueError('Expected six registered clean instances with results sealed')
    profile_path = NAV / 'config/navigation_horizon_v2.json'
    deadline = load(profile_path)['deadline_design']
    prereg_design = {'progress_mps': deadline['assumed_actual_progress_mps'],
                     'allowance_s': deadline['assumed_start_turn_finish_allowance_s'],
                     'round_up_s': deadline['round_up_unit_s'],
                     'reference_command_speed_mps': .30, 'reference_turn_rate_rad_s': .33}
    geom = geometry.SafetyGeometry.from_frozen(
        str(paths['footprint']), str(paths['margins']), str(paths['geometry_contract']))
    design = generator.load_design(str(paths['map_design']))
    power = PowerModel.from_dict(load(paths['power_model']))
    rows = [clean_reference(entry, design, geom, power, prereg_design['reference_command_speed_mps'],
                            prereg_design['reference_turn_rate_rad_s']) for entry in clean['maps']]
    longest = max(rows, key=lambda row: row['route_m'])
    seconds = longest['route_m'] / prereg_design['progress_mps'] + prereg_design['allowance_s']
    round_up = prereg_design['round_up_s']
    horizon_s = math.ceil(seconds / round_up) * round_up
    if max(row['reference_command_duration_s'] for row in rows) > horizon_s:
        raise ValueError('Longest reference command program exceeds proposed evaluation horizon')
    source_paths = [*paths.values(), profile_path, Path(__file__).resolve()]
    write_new(args.report, {
        'schema': 'camra-nav044-clean-reference-preparation-v1',
        'status': 'REFERENCE_ONLY',
        'sources': {str(path.relative_to(ROOT)): sha(path) for path in source_paths},
        'training_registration_sha256': training_sha,
        'host': socket.getfqdn(), 'pane': os.environ['TMUX_PANE'], 'python': sys.executable,
        'design_assumptions': prereg_design,
        'longest_map': longest['map_id'], 'estimate_before_rounding_s': seconds,
        'proposed_execution_horizon_s': horizon_s, 'maps': rows,
        'physical_episodes': 0, 'nominal_rollouts': 0, 'actor_or_critic_queries': 0,
    })


if __name__ == '__main__':
    main()
