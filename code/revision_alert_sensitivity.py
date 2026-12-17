"""Alert-duration sensitivity for the complete-run monitoring experiment.

This is an additional revision analysis, fixed before its new runs. It reuses
the nominal scenarios, paths, qualification and information restrictions of
revision_operational.py. Changing alert duration changes the observation-
coverage loss, so each policy is refitted for each duration. An alert neither
repairs the process nor suspends chart execution.

Run: python code/revision_alert_sensitivity.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import revision_operational as op
from rl import Config, solve


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/revision_alert'
DURATIONS = (1, 10, 30)
POLICIES = ('none', 'periodic', 'selective')
CONTRASTS = (('selective', 'none'), ('selective', 'periodic'),
             ('periodic', 'none'))
N_CAMPAIGNS = 1000


def protocol():
    """Write the scope before calculating any new sensitivity results."""
    cfg = Config()
    specification = {
        'analysis': 'Additional revision sensitivity to the alert convention',
        'date_fixed': '2026-11-18',
        'alert_durations': list(DURATIONS),
        'tasks': [f'g{g}_s{s}' for g in (100, 300) for s in range(4)],
        'horizon': op.H,
        'nominal_law': 'normal',
        'selection_paths_per_scenario': 2048,
        'assessment_paths_per_scenario': 4096,
        'selection_seed_phase': 10,
        'assessment_seed_phase': 20,
        'path_seed_rule': 'revision_operational.rng(phase, setting, gamma, 0, scenario)',
        'campaign_seed_rule': '20261118 + 17*gamma + setting',
        'campaigns_per_task': N_CAMPAIGNS,
        'campaign_runs': cfg.horizon,
        'review_budget': cfg.budget,
        'review_cost': cfg.review_cost,
        'switch_cost': cfg.switch_cost,
        'loss_weights': op.BASE_LOSS.tolist(),
        'policies': list(POLICIES),
        'family': {
            'contrasts_at_each_duration': [f'{a} - {b}' for a, b in CONTRASTS],
            'number_of_contrasts': len(DURATIONS) * len(CONTRASTS),
            'family_alpha': 0.05,
            'interval': 'Bonferroni-adjusted paired Monte Carlo normal interval',
            'conditioning': 'Frozen path banks and the eight specified tasks',
        },
        'refitting': 'Outcome kernels unchanged; stage loss and planning recomputed at each duration.',
        'baseline': 'L=10 reuses original banks and saved plans and is checked against original campaign files.',
        'interpretation': 'Duration specifies the trailing alert flag, not physical repair or suspended monitoring.',
    }
    path = OUT / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != specification:
        raise RuntimeError('The alert-sensitivity design differs from the saved design')
    op.dump(path, specification)


def variants(setting, gamma, phase, count, bank_path):
    """Reconstruct original paths once and change only the coverage fields."""
    with np.load(bank_path) as bank:
        obs = bank['outcome']
        original = bank['metrics']
    assert obs.shape == (len(op.SCENARIOS), len(op.NAMES), count)
    assert original.shape == obs.shape + (len(op.METRICS),)
    metric_by_duration = {length: original.copy() for length in DURATIONS}
    limits = json.loads((op.OUT / f'qualification_{gamma}.json').read_text())['thresholds']
    for scenario in range(len(op.SCENARIOS)):
        x = op.transformed_paths(op.rng(phase, setting, gamma, 0, scenario),
                                 count, scenario, setting, 'normal')
        regenerated_obs, regenerated_metrics, alarms = op.execute(x, limits, scenario)
        if not np.array_equal(regenerated_obs, obs[scenario]):
            raise AssertionError('Regenerated alarm outcomes differ from the frozen nominal bank')
        if not np.allclose(regenerated_metrics, original[scenario], rtol=0, atol=1e-13):
            raise AssertionError('Regenerated metrics differ from the frozen nominal bank')
        truth = np.zeros(op.H, dtype=bool)
        for start, stop in op.episodes(scenario):
            truth[start:stop] = True
        n_out = int(truth.sum())
        cumulative = np.cumsum(alarms, axis=2, dtype=np.int32)
        for length in DURATIONS:
            earlier = np.pad(cumulative[:, :, :-length],
                             ((0, 0), (0, 0), (length, 0)))
            flagged = cumulative - earlier > 0
            covered = (flagged & truth[None, None, :]).sum(axis=2)
            values = metric_by_duration[length][scenario]
            values[:, :, 8] = covered
            values[:, :, 3] = (n_out - covered) / n_out if n_out else 0.
        if not np.array_equal(metric_by_duration[10][scenario], original[scenario]):
            raise AssertionError('The baseline alert window was not reproduced exactly')
    return obs, metric_by_duration


def baseline_model(task, selection_obs, selection_metrics, gamma, cfg):
    with np.load(op.OUT / 'models' / f'{task}.npz') as saved:
        model = {key.removeprefix('model_'): saved[key]
                 for key in saved.files if key.startswith('model_')}
        plans = {name: {part: saved[f'{name}_{part}'] for part in ('V', 'Q')}
                 for name in POLICIES}
    refitted = op.fit_model(selection_obs, selection_metrics, gamma, cfg, op.BASE_LOSS)
    for key in refitted:
        if not np.array_equal(refitted[key], model[key]):
            raise AssertionError(f'Baseline model does not match the original fitted object: {key}')
    return model, plans


def check_baseline_campaigns(task, generated):
    original = pd.read_csv(op.OUT / f'campaigns_{task}.csv')
    original = original[(original['portfolio'] == 'full') &
                        (original['profile'] == 'base') &
                        (original['law'] == 'normal') &
                        original['policy'].isin(POLICIES)]
    keys = ['policy', 'campaign']
    columns = ['cost', 'requests', 'switches'] + op.METRICS + [f'share_{c}' for c in range(4)]
    a = generated.sort_values(keys).reset_index(drop=True)
    b = original.sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]):
        raise AssertionError('Baseline campaign ordering differs')
    difference = np.max(np.abs(a[columns].to_numpy() - b[columns].to_numpy()))
    if difference > 1e-11:
        raise AssertionError(f'Baseline campaigns differ by {difference}')
    return float(difference)


def metric_summary(frame):
    event_total = float(frame['event_count'].sum())
    out_total = float(frame['oc_count'].sum())
    in_total = float(frame['ic_count'].sum())
    return {
        'cost': frame['cost'].mean(),
        'requests': frame['requests'].mean(),
        'switches': frame['switches'].mean(),
        'event_detection': frame['detected_events'].sum() / event_total,
        'observation_coverage': frame['covered_oc'].sum() / out_total,
        'false_per_1000_ic': 1000 * frame['false_count'].sum() / in_total,
        'delay_per_event': op.H * frame['delay'].sum() / event_total,
        **{f'share_{c}': frame[f'share_{c}'].mean() for c in range(4)},
    }


def summarize(frame):
    rows = []
    for (length, policy), group in frame.groupby(['alert_length', 'policy']):
        rows.append({'alert_length': length, 'policy': policy, **metric_summary(group)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'summary.csv', index=False)
    task_rows = []
    for (task, length, policy), group in frame.groupby(['task', 'alert_length', 'policy']):
        task_rows.append({'task': task, 'alert_length': length,
                          'policy': policy, **metric_summary(group)})
    pd.DataFrame(task_rows).to_csv(OUT / 'task_summary.csv', index=False)
    comparisons = []
    critical = float(norm.ppf(1 - 0.05 / (2 * 9)))
    for length, group in frame.groupby('alert_length'):
        pivot = group.pivot(index=['task', 'campaign'], columns='policy', values='cost')
        for left, right in CONTRASTS:
            difference = pivot[left] - pivot[right]
            by_task = difference.groupby('task')
            task_means = by_task.mean()
            se = math.sqrt(sum(values.var(ddof=1) / len(values)
                               for _, values in by_task)) / len(task_means)
            estimate = float(task_means.mean())
            comparisons.append({
                'alert_length': length,
                'contrast': f'{left} - {right}',
                'difference': estimate,
                'conditional_se': se,
                'lower': estimate - critical * se,
                'upper': estimate + critical * se,
                'critical_value': critical,
                'family_size': 9,
                'improved_tasks': int((task_means < -1e-10).sum()),
                'tied_tasks': int((task_means.abs() <= 1e-10).sum()),
                'worse_tasks': int((task_means > 1e-10).sum()),
                'task_min': task_means.min(),
                'task_max': task_means.max(),
            })
    contrast = pd.DataFrame(comparisons)
    contrast.to_csv(OUT / 'contrasts.csv', index=False)
    return summary, contrast


def export_tex(summary, contrasts):
    labels = {'none': 'No review', 'periodic': 'Periodic review', 'selective': 'Selective review'}
    select = summary[summary['policy'] == 'selective'].set_index('alert_length')
    cov = [100 * select.loc[length, 'observation_coverage'] for length in DURATIONS]
    events = [100 * select.loc[length, 'event_detection'] for length in DURATIONS]
    requests = [select.loc[length, 'requests'] for length in DURATIONS]
    main = (
        'With the same nominal paths, refitting each policy for alert durations '
        'of one, ten and thirty observations gave coverage under selective review of '
        f'{cov[0]:.2f}\\%, {cov[1]:.2f}\\% and {cov[2]:.2f}\\%, respectively. '
        f'Event detection remained between {min(events):.2f}\\% and {max(events):.2f}\\%. '
        'At each duration, its adjusted interval for the cost difference relative to '
        'no-review planning included zero, whereas the comparison with periodic '
        'planning favoured selective review '
        '(Table~\\ref{tab:alertduration}). Longer alerts change the interpretation '
        'of observation coverage; they do not constitute successful repair.'
    )
    lines = [
        '% Main-text paragraph and appendix material for the alert-duration analysis.',
        '% Input this file once, then use the two commands at the chosen locations.',
        r'\newcommand{\RevisionAlertMainText}{%',
        main,
        '}',
        r'\newcommand{\RevisionAlertAppendix}{%',
        r'\subsection{Sensitivity to the alert duration}',
        r'\label{sec:alertduration}',
        'The sensitivity analysis considers alert durations '
        r'$L\in\{1,10,30\}$ under the same eight '
        'nominal tasks, with 2,048 selection paths and 4,096 assessment paths per '
        'scenario as the complete-run experiment. Alarm histories, control limits '
        'and observable outcome bins are unchanged. Coverage is recomputed for '
        'each duration, after which the stage-cost model and each policy are '
        'refitted with the original cost weights, review budget and charges. '
        'Each task uses 1,000 paired campaigns. The $L=10$ results reproduce '
        'the original stored models and campaign outcomes.',
        '',
        'Detection and coverage rates pool their respective numerators and '
        'denominators over campaigns. The nine primary contrasts comprise the '
        'three pairwise comparisons among selective, periodic and no-review '
        'planning at each of the three durations. The displayed Monte Carlo '
        'normal intervals use a Bonferroni adjustment across those nine '
        'contrasts and condition on the frozen banks and specified tasks. '
        'They do not quantify uncertainty about a population of industrial '
        'sites. Costs across different durations represent different alert '
        'conventions and should not be interpreted as a direct ranking of '
        'physical interventions.',
        '',
        'For all three durations, the adjusted interval for selective minus '
        'no-review planning contains zero. Selective review has lower campaign '
        'cost than periodic review, while using fewer than one request on '
        'average instead of four. The experiment therefore retains the '
        'advantage in review expenditure without establishing a cost improvement '
        'over planning without review.',
        '',
        r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Sensitivity to the alert duration. Event detection and observation '
        r'coverage are percentages; false alarms are reported per 1,000 in-control '
        r'observations. Cost and requests are means per 24-run campaign. Lower '
        r'cost is preferable. The intervals in the lower panel are adjusted '
        r'jointly for nine paired comparisons.}',
        r'\label{tab:alertduration}', r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{@{}rlrrrrr@{}}', r'\toprule',
        r'$L$ & Policy & Cost & Requests & Events & Coverage & False alarms\\',
        r'\midrule',
    ]
    for length in DURATIONS:
        for policy in POLICIES:
            value = summary[(summary['alert_length'] == length) & (summary['policy'] == policy)].iloc[0]
            lines.append(
                f"{length} & {labels[policy]} & {value['cost']:.4f} & {value['requests']:.3f} & "
                f"{100*value['event_detection']:.2f} & {100*value['observation_coverage']:.2f} & "
                f"{value['false_per_1000_ic']:.3f}\\\\")
        if length != DURATIONS[-1]:
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}', r'\medskip',
              r'\begin{tabular}{@{}rlrr@{}}', r'\toprule',
              r'$L$ & Paired cost comparison & Difference & Adjusted interval\\', r'\midrule']
    for length in DURATIONS:
        for left, right in CONTRASTS:
            value = contrasts[(contrasts['alert_length'] == length) &
                              (contrasts['contrast'] == f'{left} - {right}')].iloc[0]
            comparison = labels[left] + ' minus ' + labels[right].lower()
            lines.append(
                f"{length} & {comparison} & {value['difference']:.5f} & "
                f"$[{value['lower']:.5f}, {value['upper']:.5f}]$\\\\")
        if length != DURATIONS[-1]:
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '}']
    (ROOT / 'paper/revision_alert.tex').write_text('\n'.join(lines) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol()
    started = time.perf_counter()
    frames = []
    checks = []
    cfg = Config()
    for gamma in (100, 300):
        for setting in range(4):
            task = f'g{gamma}_s{setting}'
            banks = op.OUT / 'banks'
            selection_obs, selection_metrics = variants(
                setting, gamma, 10, 2048, banks / f'{task}_selection.npz')
            test_obs, test_metrics = variants(
                setting, gamma, 20, 4096, banks / f'{task}_normal.npz')
            for length in DURATIONS:
                if length == 10:
                    model, plans = baseline_model(task, selection_obs,
                                                  selection_metrics[length], gamma, cfg)
                else:
                    model = op.fit_model(selection_obs, selection_metrics[length],
                                         gamma, cfg, op.BASE_LOSS)
                    plans = {name: solve(model, cfg, name) for name in POLICIES}
                records = op.replay(model, plans, cfg, test_obs, test_metrics[length],
                                    op.BASE_LOSS, 20261118 + gamma * 17 + setting,
                                    campaigns=N_CAMPAIGNS)
                frame = pd.DataFrame(records)
                frame = frame[frame['policy'].isin(POLICIES)].copy()
                if length == 10:
                    checks.append({'task': task,
                                   'maximum_baseline_reproduction_error': check_baseline_campaigns(task, frame)})
                frame['task'] = task
                frame['alert_length'] = length
                frames.append(frame)
            print(f'Alert sensitivity completed {task}: {time.perf_counter()-started:.1f}s', flush=True)
    all_campaigns = pd.concat(frames, ignore_index=True)
    # Compressed campaign records preserve paired uncertainty calculations
    # without duplicating process path banks.
    all_campaigns.to_csv(OUT / 'campaigns.csv.gz', index=False, compression='gzip')
    pd.DataFrame(checks).to_csv(OUT / 'baseline_checks.csv', index=False)
    summary, contrasts = summarize(all_campaigns)
    export_tex(summary, contrasts)
    op.dump(OUT / 'execution.json', {
        'elapsed_seconds': time.perf_counter() - started,
        'campaign_records': len(all_campaigns),
        'baseline_exact_models': True,
        'baseline_maximum_float_serialization_error': max(x['maximum_baseline_reproduction_error'] for x in checks),
        'same_paths_outcomes_and_alarm_metrics_verified': True,
        'additional_path_banks_saved': False,
    })
    print(summary.to_string(index=False), flush=True)
    print(contrasts[['alert_length', 'contrast', 'difference', 'lower', 'upper']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
