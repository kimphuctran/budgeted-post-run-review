"""Frozen-model belief-grid refinement with independent paired replay.

All policy tables are saved before new assessment tapes are drawn. The 321-
point policy is a numerical reference, not an exact optimal-policy oracle.
The original chart banks, models and outcome-generation code are unchanged.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from rl import Config, fit_model, solve, load_model, choose_chart, query_advantage
from expanded_replay import draw_tape, replay_policy, factorized_model
from expanded_study import SCHEMAS, policy_fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/grid'
TASKS = [f'{s}_{j:03d}' for s in SCHEMAS for j in (0, 4)]
GRIDS = [41, 81, 161, 321]
MODES = ['none', 'selective']
SETTINGS = [{'name': 'nominal', 'environment': {}},
            {'name': 'persistence_0p5', 'environment': {'stay': .5}}]
CAMPAIGNS = 10000
TOLERANCE = 1e-12
PROBE_N = [2, 6, 12, 24]
PROBE_M = [0, 1, 4]
PROBE_BELIEFS = 201


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        stream.write(buffer.getvalue())
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def seed_for(tid, setting):
    key = f'QREI-grid-20261030:{tid}:{setting}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def specification():
    return {
        'study': 'Belief-grid refinement of frozen empirical outcome models',
        'tasks': TASKS,
        'grids': GRIDS,
        'reference_grid': 321,
        'policies': MODES,
        'settings': SETTINGS,
        'campaigns_per_task_setting': CAMPAIGNS,
        'default_config': dataclasses.asdict(Config()),
        'config_change': 'Only grid_size changes; all outcome kernels, costs, transitions and response parameters remain nominal and frozen.',
        'query_tie_tolerance': TOLERANCE,
        'seed_rule': 'First8SHA256bytes little endian of QREI-grid-20261030:{task}:{setting}',
        'model_freeze': 'All40model archives and80policy tables are written and hashed before any new assessment tape is drawn or assessment array loaded by this extension.',
        'bank_scope': 'Fixed original independent assessment banks; no new raw process paths, null calibration or human responses.',
        'common_random_numbers': 'All eight grid-policy combinations share each exogenous campaign tape; different task-setting cells use independent seeds.',
        'primary_contrasts': 'Grids41,81,161 minus321 for each of two modes and two environment laws;12aggregate contrasts with Bonferroni-adjusted normal MonteCarlo intervals.',
        'secondary_contrasts': 'Selective minus no-review at each grid and law; ordinary conditional MonteCarlo intervals, descriptive.',
        'aggregation': 'Equal weight on ten designed tasks. MCSE=sqrt(sum(task paired sample variances/campaigns))/10. No between-industrial-site inference.',
        'task_contrasts': 'All120task-grid-mode-law contrasts against321 retained with pointwise MonteCarlo intervals.',
        'common_state_probes': {
            'beliefs': f'{PROBE_BELIEFS}equally spaced points on[0,1]',
            'remaining_runs': PROBE_N,
            'remaining_tokens': PROBE_M,
            'chart_choice': 'Every previous chart and the no-previous-chart symbol; all combinations tested as deterministic numerical probes, not occupancy-weighted estimates.',
            'query_choice': 'Every eligible selected chart and every outcome bin0,...,5; m=1,4 only because m=0 structurally forbids review; previous chart is irrelevant after chart selection and is not duplicated.',
            'reference': 'Compare each grid with321 at identical beliefs and resource states; exact current-belief filtering, no trajectory-state substitution.'
        },
        'trajectory_disagreements': 'Compare same run index of paired campaign trajectories against321; includes accumulated effects of earlier divergent decisions, unlike common-state probes.',
        'numerical_reference': '321points is not claimed exact. Refinement assesses stability, not global optimality.',
        'timing': 'One observed solve duration per task-grid-mode; descriptive shared-runtime measurements, not a controlled hardware benchmark. Storage is exact array byte count.',
        'original81_verification': 'Recreate the original expanded-study four-policy fingerprint from the selection bank at81points and compare with its frozen stress registry. Compare retained original model arrays where available.'
    }


def prepare():
    protocol = ROOT / 'protocol_grid.json'
    spec = specification()
    if protocol.exists():
        previous = json.loads(protocol.read_text())
        if previous['specification'] != spec:
            raise RuntimeError('Refusing to change frozen grid-study design')
    else:
        write_json(protocol, {
            'created_utc': utc(),
            'specification': spec,
            'source_sha256': {name: sha(ROOT / 'code' / name) for name in
                              ['grid_study.py', 'rl.py', 'expanded_replay.py', 'expanded_kernel.cpp']}
        })
    return protocol


def plan_path(tid, grid):
    return OUT / 'models' / f'{tid}_g{grid}.npz'


def save_model(path, model, plans, config):
    payload = dict(model)
    payload['config_json'] = np.array(json.dumps(dataclasses.asdict(config), sort_keys=True))
    for mode, plan in plans.items():
        payload[mode + '_V'] = plan['V']
        payload[mode + '_Q'] = plan['Q']
    save_npz(path, **payload)


def freeze():
    target = OUT / 'frozen_registry.json'
    if target.exists():
        registry = json.loads(target.read_text())
        if registry['protocol_sha256'] != sha(ROOT / 'protocol_grid.json'):
            raise RuntimeError('Frozen grid registry has different protocol')
        for row in registry['models']:
            if sha(ROOT / row['path']) != row['sha256']:
                raise RuntimeError('Frozen grid policy archive changed')
        return registry
    original_registry = json.loads((ROOT / 'results/expanded/frozen_registry.json').read_text())
    original = {row['task_id']: row['policy_sha256'] for row in original_registry['rows']
                if row['group'] == 'stress'}
    models = []
    timings = []
    verification = []
    for tid in TASKS:
        bank = ROOT / 'data/banks' / f'{tid}.npz'
        metadata = json.loads(bank.with_suffix('.json').read_text())
        with np.load(bank, allow_pickle=False) as archive:
            selection = archive['select_T']
        for grid in GRIDS:
            config = dataclasses.replace(Config(), grid_size=grid)
            model = fit_model(selection, metadata, config)
            plans = {}
            for mode in MODES:
                start = time.perf_counter()
                plans[mode] = solve(model, config, mode)
                duration = time.perf_counter() - start
                timings.append({'task_id': tid, 'grid': grid, 'mode': mode,
                                'solve_seconds': duration,
                                'value_bytes': int(plans[mode]['V'].nbytes),
                                'action_value_bytes': int(plans[mode]['Q'].nbytes),
                                'plan_bytes': int(plans[mode]['V'].nbytes + plans[mode]['Q'].nbytes)})
            if grid == 81:
                factor = factorized_model(model)
                bundle = [('planning_no_review', model, plans['none'], 'none'),
                          ('selective_joint', model, plans['selective'], 'selective'),
                          ('periodic_joint', model, solve(model, config, 'periodic'), 'periodic'),
                          ('selective_factorized', factor, solve(factor, config, 'selective'), 'selective')]
                fingerprint = policy_fingerprint(bundle, config)
                if fingerprint != original[tid]:
                    raise RuntimeError('Rebuilt81point model does not match original frozen fingerprint')
                existing = ROOT / 'results/rl_primary/models' / f'{tid}.npz'
                retained_equal = None
                if existing.exists():
                    ref_model, ref_plans, _ = load_model(existing)
                    retained_equal = all(np.array_equal(model[k], ref_model[k])
                                         for k in ['O', 'K', 'cost', 'feasible'])
                    retained_equal = retained_equal and all(
                        np.array_equal(plans[m][key], ref_plans[m][key])
                        for m in MODES for key in ['V', 'Q'])
                    if not retained_equal:
                        raise RuntimeError('Retained original81point arrays differ')
                verification.append({'task_id': tid, 'expanded_fingerprint_match': True,
                                     'policy_sha256': fingerprint,
                                     'retained_original_array_match': retained_equal})
            path = plan_path(tid, grid)
            save_model(path, model, plans, config)
            models.append({'task_id': tid, 'grid': grid,
                           'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                           'bank_sha256': sha(bank),
                           'kernel_sha256': hashlib.sha256(model['O'].tobytes() + model['K'].tobytes() + model['cost'].tobytes()).hexdigest()})
        print(json.dumps({'phase': 'freeze', 'task': tid, 'grids': len(GRIDS)}), flush=True)
    pd.DataFrame(timings).to_csv(OUT / 'planning_resources.csv', index=False)
    registry = {'created_utc': utc(), 'protocol_sha256': sha(ROOT / 'protocol_grid.json'),
                'frozen_before_new_assessment_tapes': True,
                'models': models, 'original81_verification': verification,
                'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                            'numpy': np.__version__, 'timing_status': 'Descriptive, shared runtime; no controlled hardware comparison.'}}
    write_json(target, registry)
    return registry


def chart_probes(model, plan):
    C = len(model['feasible'])
    arrays = np.meshgrid(np.array(PROBE_N), np.array(PROBE_M), np.arange(C + 1),
                         np.linspace(0, 1, PROBE_BELIEFS), indexing='ij')
    n, m, previous, belief = [a.ravel() for a in arrays]
    choices = np.empty(len(n), np.int8)
    for stage in PROBE_N:
        mask = n == stage
        choices[mask] = choose_chart(model, plan, stage, m[mask], previous[mask], belief[mask])
    return choices


def query_probes(model, plan, config):
    eligible = np.flatnonzero(model['feasible'])
    arrays = np.meshgrid(np.array(PROBE_N), np.array([1, 4]), eligible,
                         np.arange(6), np.linspace(0, 1, PROBE_BELIEFS), indexing='ij')
    n, m, chart, outcome, belief = [a.ravel() for a in arrays]
    choices = np.empty(len(n), np.uint8)
    advantages = np.empty(len(n), np.float64)
    for stage in PROBE_N:
        mask = n == stage
        value = query_advantage(model, plan, config, stage, m[mask], chart[mask], outcome[mask], belief[mask])
        choices[mask] = value > TOLERANCE
        advantages[mask] = value
    return choices, advantages


def common_state_audit():
    rows = []
    for tid in TASKS:
        reference_model, reference_plans, reference_config = load_model(plan_path(tid, 321))
        reference_charts = {mode: chart_probes(reference_model, reference_plans[mode]) for mode in MODES}
        reference_query, reference_advantage = query_probes(reference_model, reference_plans['selective'], reference_config)
        payload = {'chart_321_none': reference_charts['none'],
                   'chart_321_selective': reference_charts['selective'],
                   'query_321_selective': reference_query}
        for grid in GRIDS:
            model, plans, config = load_model(plan_path(tid, grid))
            for mode in MODES:
                choices = chart_probes(model, plans[mode])
                disagreements = choices != reference_charts[mode]
                rows.append({'task_id': tid, 'grid': grid, 'mode': mode, 'decision': 'chart',
                             'probe_states': len(choices), 'disagreements': int(disagreements.sum()),
                             'disagreement_rate': float(disagreements.mean()),
                             'maximum_advantage_difference': None})
                payload[f'chart_{grid}_{mode}'] = choices
            choices, advantage = query_probes(model, plans['selective'], config)
            disagreements = choices != reference_query
            rows.append({'task_id': tid, 'grid': grid, 'mode': 'selective', 'decision': 'query',
                         'probe_states': len(choices), 'disagreements': int(disagreements.sum()),
                         'disagreement_rate': float(disagreements.mean()),
                         'maximum_advantage_difference': float(np.max(np.abs(advantage - reference_advantage)))})
            payload[f'query_{grid}_selective'] = choices
        save_npz(OUT / 'probes' / f'{tid}.npz', **payload)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'common_state_task.csv', index=False)
    summary = frame.groupby(['grid', 'mode', 'decision'], sort=False).agg(
        probe_states=('probe_states', 'sum'), disagreements=('disagreements', 'sum'),
        task_mean_disagreement_rate=('disagreement_rate', 'mean'),
        maximum_advantage_difference=('maximum_advantage_difference', 'max')).reset_index()
    summary['pooled_disagreement_rate'] = summary.disagreements / summary.probe_states
    summary.to_csv(OUT / 'common_state_summary.csv', index=False)


def evaluate():
    for tid in TASKS:
        bank = ROOT / 'data/banks' / f'{tid}.npz'
        metadata = json.loads(bank.with_suffix('.json').read_text())
        with np.load(bank, allow_pickle=False) as archive:
            assessment = archive['test_T']
        saved_models = {grid: load_model(plan_path(tid, grid)) for grid in GRIDS}
        tape_model, _, tape_config = saved_models[81]
        for setting in SETTINGS:
            path = OUT / 'campaigns' / f'{tid}_{setting["name"]}.npz'
            if path.exists():
                raise RuntimeError('Assessment exists: use --summarize instead of repeating execution')
            seed = seed_for(tid, setting['name'])
            tape = draw_tape(tape_model, tape_config, assessment, CAMPAIGNS, seed, setting['environment'])
            results = []
            labels = []
            for grid in GRIDS:
                model, plans, config = saved_models[grid]
                for mode in MODES:
                    result = replay_policy(model, plans[mode], config, assessment, tape, mode,
                                           query_tolerance=TOLERANCE, trace=True)
                    result['chart'] = result['trace']['chart']
                    result['query'] = result['trace']['query']
                    del result['trace']
                    results.append(result)
                    labels.append(f'{mode}_{grid}')
            payload = {key: np.stack([row[key] for row in results])
                       for key in ['cost', 'detection_cost', 'reviews', 'switches', 'chart', 'query']}
            for key in ['reviews', 'switches']:
                payload[key] = payload[key].astype(np.int8)
            payload.update(policy_names=np.array(labels), seed=np.array(seed, np.uint64),
                           task_id=np.array(tid), setting=np.array(setting['name']),
                           gamma=np.array(metadata['gamma']))
            save_npz(path, **payload)
            print(json.dumps({'phase': 'assessment', 'task': tid,
                              'setting': setting['name'], 'campaigns': CAMPAIGNS}), flush=True)


def summarize():
    means = []
    contrasts = []
    trajectories = []
    mode_pairs = []
    for tid in TASKS:
        metadata = json.loads((ROOT / 'data/banks' / f'{tid}.json').read_text())
        for setting in SETTINGS:
            with np.load(OUT / 'campaigns' / f'{tid}_{setting["name"]}.npz', allow_pickle=False) as archive:
                data = {key: archive[key] for key in ['cost', 'detection_cost', 'reviews', 'switches', 'chart', 'query']}
                labels = archive['policy_names'].tolist()
            for grid in GRIDS:
                for mode in MODES:
                    index = labels.index(f'{mode}_{grid}')
                    reference = labels.index(f'{mode}_321')
                    means.append({'task_id': tid, 'schema': metadata['schema'], 'gamma': metadata['gamma'],
                                  'setting': setting['name'], 'grid': grid, 'mode': mode,
                                  **{key: float(data[key][index].mean()) for key in ['cost', 'detection_cost', 'reviews', 'switches']}})
                    difference = data['cost'][index] - data['cost'][reference]
                    if grid != 321:
                        mc_se = float(difference.std(ddof=1) / np.sqrt(CAMPAIGNS))
                        contrasts.append({'task_id': tid, 'schema': metadata['schema'], 'gamma': metadata['gamma'],
                                          'setting': setting['name'], 'grid': grid, 'mode': mode,
                                          'estimate': float(difference.mean()), 'variance_of_mean': mc_se**2,
                                          'mc_se': mc_se, 'mc95_low': float(difference.mean() - norm.ppf(.975) * mc_se),
                                          'mc95_high': float(difference.mean() + norm.ppf(.975) * mc_se)})
                    for decision in ['chart', 'query']:
                        disagree = data[decision][index] != data[decision][reference]
                        trajectories.append({'task_id': tid, 'setting': setting['name'], 'grid': grid,
                                             'mode': mode, 'decision': decision,
                                             'run_disagreements': int(disagree.sum()), 'policy_runs': int(disagree.size),
                                             'run_disagreement_rate': float(disagree.mean()),
                                             'campaigns_with_disagreement': int(disagree.any(axis=1).sum()),
                                             'campaign_disagreement_rate': float(disagree.any(axis=1).mean())})
                difference = data['cost'][labels.index(f'selective_{grid}')] - data['cost'][labels.index(f'none_{grid}')]
                mode_pairs.append({'task_id': tid, 'setting': setting['name'], 'grid': grid,
                                   'estimate': float(difference.mean()),
                                   'variance_of_mean': float(difference.var(ddof=1) / CAMPAIGNS)})
    means_frame = pd.DataFrame(means)
    contrast_frame = pd.DataFrame(contrasts)
    trajectory_frame = pd.DataFrame(trajectories)
    means_frame.to_csv(OUT / 'task_means.csv', index=False)
    contrast_frame.to_csv(OUT / 'task_contrasts.csv', index=False)
    trajectory_frame.to_csv(OUT / 'trajectory_task.csv', index=False)
    pd.DataFrame(mode_pairs).to_csv(OUT / 'task_review_contrasts.csv', index=False)
    means_frame.groupby(['setting', 'grid', 'mode'], sort=False)[['cost', 'detection_cost', 'reviews', 'switches']].mean().reset_index().to_csv(OUT / 'summary.csv', index=False)
    aggregate = []
    for (setting, grid, mode), group in contrast_frame.groupby(['setting', 'grid', 'mode'], sort=False):
        estimate = float(group.estimate.mean())
        se = float(np.sqrt(group.variance_of_mean.sum()) / len(group))
        ordinary = norm.ppf(.975) * se
        family = norm.ppf(1 - .05 / (2 * 12)) * se
        aggregate.append({'setting': setting, 'grid': int(grid), 'mode': mode, 'estimate': estimate,
                          'mc_se': se, 'mc95_low': estimate - ordinary, 'mc95_high': estimate + ordinary,
                          'family95_low': estimate - family, 'family95_high': estimate + family,
                          'tasks': len(group), 'campaigns_per_task': CAMPAIGNS, 'family_size': 12,
                          'maximum_absolute_task_difference': float(group.estimate.abs().max())})
    pd.DataFrame(aggregate).to_csv(OUT / 'contrasts.csv', index=False)
    review_aggregate = []
    for (setting, grid), group in pd.DataFrame(mode_pairs).groupby(['setting', 'grid'], sort=False):
        estimate = float(group.estimate.mean())
        se = float(np.sqrt(group.variance_of_mean.sum()) / len(group))
        review_aggregate.append({'setting': setting, 'grid': int(grid), 'estimate': estimate,
                                 'mc_se': se, 'mc95_low': estimate - norm.ppf(.975)*se,
                                 'mc95_high': estimate + norm.ppf(.975)*se})
    pd.DataFrame(review_aggregate).to_csv(OUT / 'review_contrasts.csv', index=False)
    trajectory_frame.groupby(['setting', 'grid', 'mode', 'decision'], sort=False).agg(
        run_disagreements=('run_disagreements', 'sum'), policy_runs=('policy_runs', 'sum'),
        task_mean_run_disagreement_rate=('run_disagreement_rate', 'mean'),
        campaigns_with_disagreement=('campaigns_with_disagreement', 'sum'),
        task_mean_campaign_disagreement_rate=('campaign_disagreement_rate', 'mean')).reset_index().to_csv(OUT / 'trajectory_summary.csv', index=False)
    resources = pd.read_csv(OUT / 'planning_resources.csv')
    resources.groupby(['grid', 'mode'], sort=False).agg(
        mean_solve_seconds=('solve_seconds', 'mean'), minimum_solve_seconds=('solve_seconds', 'min'),
        maximum_solve_seconds=('solve_seconds', 'max'), mean_plan_bytes=('plan_bytes', 'mean'),
        maximum_plan_bytes=('plan_bytes', 'max')).reset_index().to_csv(OUT / 'resource_summary.csv', index=False)
    write_json(OUT / 'report.json', {
        'primary_contrasts': aggregate, 'secondary_review_contrasts': review_aggregate,
        'uncertainty': 'Conditional paired-campaign normal MonteCarlo intervals;12primary aggregate contrasts adjusted by Bonferroni. Task-specific and review-benefit contrasts are descriptive pointwise intervals.',
        'scope': 'Numerical stability on ten fixed tasks and two campaign laws, conditional on frozen empirical kernels and process banks.321points is a reference, not exact optimality.'
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    prepare()
    if not args.run:
        print(json.dumps({'protocol_sha256': sha(ROOT / 'protocol_grid.json')}))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    registry = freeze()
    common_state_audit()
    evaluate()
    summarize()
    write_json(OUT / 'manifest.json', {
        'completed_utc': utc(), 'elapsed_seconds': time.perf_counter() - started,
        'protocol_sha256': sha(ROOT / 'protocol_grid.json'),
        'frozen_registry_sha256': sha(OUT / 'frozen_registry.json'),
        'model_archives': len(registry['models']), 'policy_tables': len(TASKS) * len(GRIDS) * len(MODES),
        'task_law_cells': len(TASKS) * len(SETTINGS),
        'independent_campaign_tapes': len(TASKS) * len(SETTINGS) * CAMPAIGNS,
        'policy_campaigns': len(TASKS) * len(SETTINGS) * CAMPAIGNS * len(GRIDS) * len(MODES),
        'policy_run_evaluations': len(TASKS) * len(SETTINGS) * CAMPAIGNS * len(GRIDS) * len(MODES) * Config().horizon,
        'campaign_hashes': {str(p.relative_to(OUT)): sha(p) for p in sorted((OUT / 'campaigns').glob('*.npz'))},
        'probe_hashes': {str(p.relative_to(OUT)): sha(p) for p in sorted((OUT / 'probes').glob('*.npz'))},
        'sources_match_frozen_protocol': {name: sha(ROOT / 'code' / name) == digest for name, digest in
                                          json.loads((ROOT / 'protocol_grid.json').read_text())['source_sha256'].items()}
    })
    print(json.dumps({'status': 'complete', 'seconds': time.perf_counter() - started}), flush=True)


if __name__ == '__main__':
    main()
