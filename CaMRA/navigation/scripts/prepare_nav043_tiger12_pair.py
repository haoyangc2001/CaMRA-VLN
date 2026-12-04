"""Prepare the NAV-043 map proposal and verify the frozen deployment pair on CPU."""

import argparse
from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import socket
import sys

from nav067_sources import E, LEVELS, NAV, REGISTRATION, load, networks, sha, verify_prereg, write_new
from build_split_manifest import layout_hash
from camra_calibration.power import PowerModel
from camra_navigation.budget.accounting import consistent_e_ref
from camra_navigation.maps import feasibility, generator
from camra_navigation.maps.scene_adapter import build_scene


SEED = 9343217
METHODS = ('full', 'uncalibrated')
PYTHON = '/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python'


def check_hashes(sources):
    for path, digest in sources.items():
        if sha(path) != digest:
            raise ValueError(f'frozen source mismatch: {path}')


def pinned_json(path):
    check_hashes({path: path.with_suffix('.json.sha256').read_text().strip()})
    return load(path)


def prepare_maps(pair, pilot):
    split = load(E.SPLIT)
    history = [row for group in split['splits'].values() for row in group['maps']]
    history.extend(pilot['maps'])
    old_seeds = {row['seed'] for row in history}
    if SEED in old_seeds or SEED in pair['map_seeds']:
        raise ValueError('proposed seed overlaps the registered history')
    old_geometry = {row['geometry_hash'] for row in history}
    old_layouts = {row['layout_hash'] for row in history if 'layout_hash' in row}
    old_layouts.update(layout_hash(generator.MapSpec.from_dict(row['spec'])) for row in pilot['maps'])
    ctx = E.build_rollout_ctx('full')
    power = PowerModel.from_dict(load(E.POWER))
    maps = []
    for level, offset, route_count in zip(LEVELS, (0., .6, -.55), (1, 2, 3), strict=True):
        spec = generator.build(level, SEED, ctx['design'])
        islands = tuple((x + offset, y, width, depth, yaw)
                        for x, y, width, depth, yaw in spec.islands)
        spec = replace(spec, islands=islands)
        geometry = spec.geometry_hash()
        layout = layout_hash(spec)
        if geometry in old_geometry or (islands and layout in old_layouts):
            raise ValueError(f'proposed geometry was already registered: {spec.map_id}')

        # Price the budget grid at the critic's frozen horizon.
        admission = feasibility.check_map(spec, ctx['geom'], power, resolution=.1, t_deadline_s=45.)
        routes = [row for row in generator.routes(spec, ctx['geom']) if row['feasible']]
        if not admission['admitted'] or len(routes) != route_count:
            raise ValueError(f'map admission failed: {spec.map_id}, {admission["reasons"]}, {len(routes)} routes')
        reference = admission['route']['predicted_energy_deadline_J']
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError(f'invalid budget reference: {spec.map_id}')
        maps.append({
            'level': level, 'spec': spec.to_dict(), 'geometry_hash': geometry,
            'layout_hash': layout, 'layout_seen': layout in old_layouts,
            'reference_horizon_s': 45., 'admission': admission, 'routes': routes,
            'scene': build_scene(spec, 0, 1).as_dict(), 'e_ref_nominal_J': reference,
            'e_ref_consistent_J': {m: consistent_e_ref(reference, m) for m in METHODS},
        })
    return maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if (socket.gethostname().split('.')[0] != 'tiger12' or not os.environ.get('TMUX')
            or sys.executable != PYTHON or os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise ValueError('requires tiger12, its registered Python, tmux and CPU-only visibility')

    pair_path = NAV / 'config/nav066_decision_prereg_v2.json'
    pair = pinned_json(pair_path)
    timeout = pinned_json(NAV / 'config/nav043_timeout_extension_v1.json')
    pilot_path = Path(timeout['pilot_manifest'])
    sources = {NAV / p: h for p, h in pair['implementation_hashes'].items()}
    sources.update({Path(p): h for p, h in pair['protected_hashes'].items()})
    sources.update({Path(c['checkpoint']): c['checkpoint_sha256'] for c in pair['six_candidates']})
    sources[pilot_path] = timeout['sealed_hashes'][str(pilot_path)]
    check_hashes(sources)
    pilot = load(pilot_path)
    prereg, training_pin = verify_prereg(REGISTRATION)
    if (pilot['candidates'] != pair['selected_candidates']
            or pilot['binding']['decision_prereg_sha256'] != sha(pair_path)
            or pilot['binding']['training_prereg_sha256'] != training_pin
            or prereg['environment']['t_max_s'] != 45.
            or prereg['implementation_versions']['observation'] != 'obs-v7'):
        raise ValueError('frozen pilot or model binding differs')
    nav = load(NAV / prereg['binding']['navigation_contract']['path'])
    loaded = networks(pair, prereg, nav)
    if set(loaded) != set(METHODS):
        raise ValueError('frozen model pair differs')
    isaac = importlib.util.find_spec('isaaclab')
    isaac_root = Path('/pub/data/caohy/IsaacLab').resolve()
    if not isaac or not isaac.origin or not Path(isaac.origin).resolve().is_relative_to(isaac_root):
        raise ValueError('Isaac Lab import path differs from the tiger12 runtime contract')

    maps = prepare_maps(pair, pilot)
    write_new(args.report, {
        'schema': 'camra-nav043-tiger12-pair-cpu-preflight-v1', 'status': 'PREPARED_ONLY',
        'host': socket.getfqdn(), 'tmux_pane': os.environ['TMUX_PANE'], 'python': sys.executable,
        'cwd': str(Path.cwd()), 'isaaclab_origin': isaac.origin, 'isaaclab_sha256': sha(isaac.origin),
        'verified_source_count': len(sources), 'pair_sha256': sha(pair_path),
        'pilot_sha256': sha(pilot_path), 'training_sha256': training_pin,
        'split_sha256': sha(E.SPLIT), 'script_sha256': sha(__file__),
        'verified_network_roles': ['policy', 'critic_cost', 'critic_reach'],
        'methods': list(METHODS), 'map_seed': SEED, 'maps': maps,
        'new_physical_episodes': 0, 'new_nominal_episodes': 0, 'new_W_queries': 0,
    })
    print(f'Checked {len(sources)} files, {len(loaded)} network bundles and {len(maps)} maps')


if __name__ == '__main__':
    main()
