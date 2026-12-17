"""Integer-count worked example, alarm-aligned diagnosis, and history replay.

MEWMA is selected here by design to inspect a monitoring component. It is not
claimed to have been chosen by the sequential policy in this particular case.
The classifier scores are not calibrated probabilities or physical causes.
"""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from charts import (task_from_id, parameters, make_model, generate_paths,
                    score_paths, run_lengths, rng_for)

ROOT = Path(__file__).resolve().parents[1]
CFG = {"task_id": "multinomial_multivariate_001", "chart": "MEWMA_0.20",
       "worked_scenario_index": 0, "window": 24, "train_per_scenario": 192,
       "test_per_scenario": 384, "train_seed_phase": 21, "test_seed_phase": 22,
       "random_forest_trees": 200, "random_forest_min_leaf": 4,
       "random_forest_max_depth": 8, "classifier_seed": 20261024,
       "logistic_C": 1., "repair_alpha_grid": [i/20 for i in range(1, 21)],
       "repair_primary_categories": [1], "repair_compensating_category": 0,
       "repair_fallback": "If no category-1 candidate passes, enumerate subsets of categories1,2,3 by cardinality; minimize transfer cost within the first successful cardinality",
       "coverage": "Classifiers are evaluated conditional on an alarm, and correct-label coverage is also reported over all changed paths",
       "interpretation": "Statistical pattern recognition and retrospective history editing; no physical-cause or operational intervention claim"}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))+'\n')


def features(x, t, par):
    t = int(t)
    w = min(CFG['window'], t)
    p = np.asarray(par['p0'])
    z = (x[t-w:t]-par['n']*p)/np.sqrt(par['n']*p*(1-p))
    u = np.arange(w, dtype=float); u -= u.mean()
    slope = (u[:, None]*z).sum(axis=0)/max(1., float(u@u))
    return np.r_[z.mean(axis=0), z.std(axis=0), slope, z[-1], t/300., w/24.]


def build_classifier_data(task, model, par, thresholds, c, phase, n):
    fs, labels, ts = [], [], []
    for scenario in range(4):
        x = generate_paths(task, n, 300, rng_for(task, phase, scenario), scenario)
        t = run_lengths(score_paths(task, model, x), thresholds)[c]
        for xx, tt in zip(x, t):
            fs.append(features(xx, min(int(tt), 300), par))
        labels.extend([scenario]*n); ts.extend(t.tolist())
    return np.asarray(fs), np.asarray(labels), np.asarray(ts)


def repair_candidate(x, par, group, alpha):
    """Round toward the baseline expectation and transfer integers to category0."""
    y = np.array(x, copy=True)
    start = max(0, len(x)-CFG['window'])
    transfers = np.zeros_like(y)
    for j in group:
        amount = np.rint(alpha*(y[start:, j]-par['n']*par['p0'][j])).astype(int)
        amount = np.maximum(-y[start:, 0], np.minimum(y[start:, j], amount))
        y[start:, j] -= amount
        y[start:, 0] += amount
        transfers[start:, j] = amount
    assert np.all(y >= 0) and np.all(y.sum(axis=1) == par['n'])
    cost = int(np.abs(transfers).sum())
    return y, cost


def explain(task, model, par, x, c, h):
    table, accepted = [], []
    tried = set()
    groups_by_stage = [[(1,)]] + [[g for g in itertools.combinations((1, 2, 3), k) if g != (1,)] for k in range(1, 4)]
    for stage, groups in enumerate(groups_by_stage):
        for group in groups:
            for alpha in CFG['repair_alpha_grid']:
                y, cost = repair_candidate(x, par, group, alpha)
                scores = score_paths(task, model, y[None])[c, 0]
                ok = bool(np.all(scores <= h))
                rec = {'stage': stage, 'categories': ','.join(map(str, group)), 'alpha': alpha,
                       'integer_transfer_cost': cost, 'rows_modified': int(np.any(x != y, axis=1).sum()),
                       'terminal_score': float(scores[-1]), 'maximum_prefix_score': float(scores.max()),
                       'maximum_prefix_index': int(scores.argmax()+1), 'terminal_only_pass': bool(scores[-1] <= h),
                       'all_prefix_pass': ok}
                table.append(rec)
                if ok: accepted.append((cost, len(group), alpha, group, y, scores, rec))
        if accepted: break
    if not accepted:
        return table, None
    return table, min(accepted, key=lambda a: (a[0], a[1], a[2], a[3]))


def main():
    started = time.time()
    out = ROOT/'results'/'attribute_case'; out.mkdir(parents=True, exist_ok=True)
    dump(out/'protocol.json', CFG)
    task = task_from_id(CFG['task_id']); par = parameters(task); model = make_model(task)
    bp = ROOT/'data'/'banks'/CFG['task_id']
    meta = json.loads(bp.with_suffix('.json').read_text())
    thresholds = np.asarray(meta['thresholds']); c = meta['chart_names'].index(CFG['chart'])
    with np.load(bp.with_suffix('.npz'), allow_pickle=False) as bank:
        raw = bank['worked_X'][CFG['worked_scenario_index']].copy()
        saved_score = bank['worked_scores'][CFG['worked_scenario_index'], c].copy()
    actual_score = score_paths(task, model, raw[None])[c, 0]
    assert np.allclose(saved_score, actual_score, rtol=0, atol=1e-12)
    idx = np.flatnonzero(actual_score > thresholds[c])
    if not len(idx): raise RuntimeError('The prespecified worked path has no observed alarm')
    alarm_t = int(idx[0]+1); x = raw[:alarm_t]
    train_f, train_y, train_t = build_classifier_data(task, model, par, thresholds, c, CFG['train_seed_phase'], CFG['train_per_scenario'])
    train_a = train_t <= 300
    rf = RandomForestClassifier(n_estimators=CFG['random_forest_trees'], max_depth=CFG['random_forest_max_depth'],
                                min_samples_leaf=CFG['random_forest_min_leaf'], class_weight='balanced',
                                random_state=CFG['classifier_seed'], n_jobs=1)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=CFG['logistic_C'], max_iter=2000, class_weight='balanced'))
    rf.fit(train_f[train_a], train_y[train_a]); logistic.fit(train_f[train_a], train_y[train_a])
    # Both fitted models are saved before opening independent assessment paths.
    joblib.dump({'rf': rf, 'logistic': logistic}, out/'frozen_recognizers.joblib', compress=3)
    test_f, test_y, test_t = build_classifier_data(task, model, par, thresholds, c, CFG['test_seed_phase'], CFG['test_per_scenario'])
    test_a = test_t <= 300
    pred_rf, pred_lr = rf.predict(test_f[test_a]), logistic.predict(test_f[test_a])
    classifier_results = []
    for name, pred in [('random_forest', pred_rf), ('logistic', pred_lr)]:
        classifier_results.append({'classifier': name, 'alarm_conditional_accuracy': float(accuracy_score(test_y[test_a], pred)),
                                   'alarm_conditional_balanced_accuracy': float(balanced_accuracy_score(test_y[test_a], pred)),
                                   'alarm_conditional_macro_f1': float(f1_score(test_y[test_a], pred, average='macro', labels=np.arange(4), zero_division=0)),
                                   'correct_label_fraction_of_all_changed_runs': float((pred == test_y[test_a]).sum()/len(test_y)),
                                   'confusion_matrix': confusion_matrix(test_y[test_a], pred, labels=np.arange(4)).tolist()})
    # Paired bootstrap conditional on the observed alarmed assessment collection.
    paired = (pred_rf == test_y[test_a]).astype(float)-(pred_lr == test_y[test_a]).astype(float)
    rng = np.random.default_rng(2026102417)
    boot = np.mean(paired[rng.integers(0, len(paired), size=(2000, len(paired)))], axis=1)
    delta = {'rf_minus_logistic_accuracy': float(paired.mean()), 'paired_alarm_bootstrap95': np.quantile(boot, [.025, .975]).tolist(),
             'scope': 'Conditional on the fitted models, this task, and alarmed changed-run sample; not a field-population interval'}
    case_f = features(x, alarm_t, par)[None]
    class_scores = dict(zip(meta['scenarios'], rf.predict_proba(case_f)[0].tolist()))
    candidates, selected = explain(task, model, par, x, c, thresholds[c])
    with (out/'repair_candidates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(candidates[0])); w.writeheader(); w.writerows(candidates)
    repair = {'accepted': selected is not None, 'candidate_count': len(candidates), 'window_start_one_based': max(1, alarm_t-CFG['window']+1),
              'window_end_one_based': alarm_t, 'threshold': float(thresholds[c]),
              'original_terminal': x[-1].tolist(), 'original_score': float(actual_score[alarm_t-1]),
              'operational_alarm_withdrawn': False, 'physical_cause_claim': False}
    if selected is not None:
        _, _, _, group, edited, edited_scores, rec = selected
        repair.update(rec)
        repair.update({'category_indices': list(group), 'edited_terminal': edited[-1].tolist(),
                       'original_maximum_prefix_score': float(actual_score[:alarm_t].max()),
                       'support_valid': bool(np.all(edited>=0) and np.all(edited.sum(axis=1)==par['n'])),
                       'raw_L1_change': int(np.abs(edited-x).sum())})
    else:
        edited, edited_scores = x.copy(), actual_score[:alarm_t].copy()
    with (out/'worked_history.csv').open('w', newline='') as f:
        cols = ['time']+[f'original_category{j}' for j in range(4)]+[f'edited_category{j}' for j in range(4)]+['original_mewma','edited_mewma','threshold']
        w = csv.writer(f); w.writerow(cols)
        for t in range(alarm_t): w.writerow([t+1]+x[t].tolist()+edited[t].tolist()+[actual_score[t],edited_scores[t],thresholds[c]])
    all_pred_rf = np.full(len(test_y), -1); all_pred_lr = all_pred_rf.copy()
    all_pred_rf[test_a] = pred_rf; all_pred_lr[test_a] = pred_lr
    np.savez_compressed(out/'recognition_arrays.npz', train_features=train_f, train_labels=train_y, train_T=train_t,
                        test_features=test_f, test_labels=test_y, test_T=test_t, rf_prediction=all_pred_rf, logistic_prediction=all_pred_lr)
    summary = {'config': CFG, 'parameters': par, 'gamma': task.gamma, 'threshold': float(thresholds[c]), 'certification_lower_bound': meta['lcb'][c],
               'first_alarm': alarm_t, 'scenario': meta['scenarios'][CFG['worked_scenario_index']], 'chart': CFG['chart'],
               'case_pattern_scores': class_scores, 'case_predicted_pattern': meta['scenarios'][int(rf.predict(case_f)[0])],
               'pattern_scores_calibrated': False, 'train_runs': len(train_y), 'train_alarm_count': int(train_a.sum()),
               'test_runs': len(test_y), 'test_alarm_count': int(test_a.sum()), 'test_alarm_fraction': float(test_a.mean()),
               'test_alarm_counts_per_scenario': [int(np.sum(test_a & (test_y == s))) for s in range(4)],
               'classifier_results': classifier_results, 'classifier_contrast': delta, 'repair': repair,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'bank_sha256': meta['npz_sha256'],
               'elapsed_seconds': time.time()-started}
    dump(out/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__': main()
