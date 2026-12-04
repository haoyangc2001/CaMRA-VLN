"""Verify frozen NAV-044 inputs without running any final evaluation."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import socket
import sys

from nav067_sources import NAV, ROOT, REGISTRATION, load, networks, sha, verify_prereg, write_new
from prepare_nav043_tiger12_pair import PYTHON, check_hashes, pinned_json


PLAN = ROOT / 'doc/plan/20261109_camra_navigation_implementation.json'
CONFIG = NAV / 'config'
REPORTS = NAV / 'reports'


def verify_splits(split):
    owners = {}
    seed_owners = {}
    geometry = set()
    for name, group in split['splits'].items():
        if len(group['maps']) != group['n_maps']:
            raise ValueError(f'map count mismatch: {name}')
        for item in group['maps']:
            seed = item['seed']
            key = (item['level'], seed)
            if (key in owners or item['geometry_hash'] in geometry
                    or seed not in group['seeds'] or seed_owners.get(seed, name) != name):
                raise ValueError(f'mixed split metadata: {name} {key}')
            owners[key] = name
            seed_owners[seed] = name
            geometry.add(item['geometry_hash'])
    if len(owners) != split['exclusivity']['n_maps_declared'] or split['locks']['final_evaluated']:
        raise ValueError('split count or final data seal mismatch')
    return owners


def verify_measured(report, split_owners):
    config = CONFIG / 'nav043_tiger12_measured90_v1.json'
    check_hashes({config: report['registration_sha256'],
                  NAV / 'scripts/audit_nav043_measured90.py': report['audit_source_sha256']})
    registration = load(config)
    check_hashes({ROOT / path: digest for path, digest in registration['sources'].items()})
    root = Path(registration['root'])
    # The saved pilot audit predates the separate plan 1.5.2 disposition.
    if (str(root) != report['output_root']
            or report['G5_pass'] or not report['all_three_safe_within_budget']
            or len(report['slots']) != 3):
        raise ValueError('NAV-043 report does not bind the completed measured-work pilot')
    by_file = {}
    seen_final_maps = {f'{level}-s{seed}'.lower() for (level, seed), split in split_owners.items()
                       if split.startswith('final_')}
    for slot in report['slots']:
        if (slot['map_id'].lower() in seen_final_maps or slot['status'] != 'REVIEWED'
                or not slot['safe_success_90s'] or not 0 <= slot['measured_J'] <= slot['budget_J']):
            raise ValueError(f'pilot scope or outcome mismatch: {slot["map_id"]}')
        by_file.update({root / slot['level'] / 'full' / name: digest
                        for name, digest in slot['artifact_sha256'].items()})
    check_hashes(by_file)
    return len(by_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    if (socket.gethostname().split('.')[0] != 'tiger12' or not os.environ.get('TMUX_PANE')
            or sys.executable != PYTHON or os.environ.get('CUDA_VISIBLE_DEVICES') != ''):
        raise ValueError('requires tiger12, the registered Python, tmux and CPU-only visibility')

    plan = load(PLAN)
    states = {task['id']: task['status'] for task in plan['tasks']}
    ready = next(task['id'] for task in plan['tasks'] if not task['status']
                 and all(states[dep] for dep in task['depends_on']))
    if ready != 'NAV-044':
        raise ValueError(f'expected NAV-044, got {ready}')
    evidence = {
        'NAV-040': 'budget_selection_rule_check.json',
        'NAV-041': 'budget_selection.json',
        'NAV-042': 'nav042_report_amendment_nav067_v1.json',
        'NAV-043': 'nav043_tiger12_measured90_review_v1.json',
        'NAV-061': 'gate_G3_alignment_v2.json',
        'NAV-062': 'gate_feedback_v1_attempt4.json',
        'NAV-063': 'gate_feedback_v1_attempt4.json',
        'NAV-064': 'nav064_terminal_tail_acceptance_v1.json',
        'NAV-065': 'nav065_budget_decision_readiness_v2.json',
        'NAV-066': 'nav066_efficiency_limitation_acceptance_v1.json',
        'NAV-067': 'nav067_engineering_acceptance_v1.json',
    }
    records = {task: {'closed_in_plan': states[task], 'path': str((REPORTS / name).relative_to(ROOT)),
                      'sha256': sha(REPORTS / name)} for task, name in evidence.items()}
    if not all(record['closed_in_plan'] for record in records.values()):
        raise ValueError('an applicable upstream task remains open')

    decision_path = CONFIG / 'nav066_decision_prereg_v2.json'
    decision = pinned_json(decision_path)
    accepted = load(REPORTS / evidence['NAV-066'])
    if (accepted['model_scope'] != decision['selected_candidates']
            or accepted['disposition'] != 'ACCEPTED_WITH_LIMITATION'):
        raise ValueError('selected pair or limitation disposition mismatch')
    sealed = {NAV / path: digest for path, digest in decision['implementation_hashes'].items()}
    sealed.update(decision['protected_hashes'])
    sealed.update({row['checkpoint']: row['checkpoint_sha256'] for row in decision['six_candidates']})
    check_hashes(sealed)
    prereg, prereg_pin = verify_prereg(REGISTRATION)
    nav = load(NAV / prereg['binding']['navigation_contract']['path'])
    models = networks(decision, prereg, nav)
    if set(models) != {'full', 'uncalibrated'}:
        raise ValueError('unexpected frozen model pair')

    split_path = CONFIG / 'split_manifest_v1.json'
    split = load(split_path)
    owners = verify_splits(split)
    pilot_files = verify_measured(load(REPORTS / evidence['NAV-043']), owners)
    prereg_path = CONFIG / 'experiment_prereg_v1.json'
    comparison_path = CONFIG / 'budget_comparison_contract_v1.json'
    old_g4 = load(REPORTS / 'gate_G4.json')['verdict']
    write_new(args.report, {
        'schema': 'camra-nav044-g5-preflight-v1',
        'status': 'HELD_PROTOCOL_DECISION',
        'G5_passed': False,
        'formal_evaluation_released': False,
        'at': datetime.now().astimezone().isoformat(),
        'execution': {'host': socket.getfqdn(), 'tmux_pane': os.environ['TMUX_PANE'],
                      'python': sys.executable},
        'plan_version': plan['document']['version'],
        'upstream_evidence': records,
        'old_G4': old_g4,
        'NAV_065_readiness': load(REPORTS / evidence['NAV-065'])['status'],
        'NAV_066_research_disposition': accepted['disposition'],
        'NAV_066_scientific_verdict': accepted['scientific_verdict'],
        'NAV_067_engineering_verdict': load(REPORTS / evidence['NAV-067'])['status'],
        'protected_sources_checked': len(sealed),
        'decision_sha256': sha(decision_path),
        'training_registration_sha256': prereg_pin,
        'checkpoint_roles_verified_on_cpu': ['policy', 'critic_cost', 'critic_reach'],
        'models': {row['variant']: row['run_id'] for row in decision['selected_candidates']},
        'actor_horizon_s': prereg['environment']['t_max_s'],
        'pilot_artifact_hashes_checked': pilot_files,
        'manifest_map_count': len(owners),
        'manifest_map_counts_by_split': {name: group['n_maps'] for name, group in split['splits'].items()},
        'scope_of_split_check': 'registered task-instance metadata only; layouts may repeat',
        'source_pins': {str(path.relative_to(ROOT)): sha(path) for path in
                        (split_path, prereg_path, comparison_path, Path(__file__).resolve())},
        'registered_clean_quota': load(prereg_path)['evaluation']['final_clean'],
        'new_evaluation_episodes': 0,
        'new_budget_queries': 0,
        'remaining': ['formal execution horizon and online debit protocol',
                      'quota per comparison mode, including exact-only reuse',
                      'formal lock and guarded evaluation entry with resume verification'],
    })
    print(f'Checked {len(sealed)} protected files, {len(models)} model bundles, '
          f'{pilot_files} pilot files and {len(owners)} registered map identities.')


if __name__ == '__main__':
    main()
