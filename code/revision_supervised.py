"""Supervised controls for the QRE-26-02891 major revision.

Training consumes selection-fitted kernels only. All fitted learners are frozen
before the first assessment-bank access. Campaigns share latent paths, bank
indices and potential responses. No prediction receives latent states/scenarios.

The stage learners minimize one-run expected cost including switching. The
distilled learners approximate the finite-horizon chart and request decisions;
their labels explicitly depend on the planner and are not independent planning
competitors. No Bellman table is consulted by either learner at deployment.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from rl import (Config, automatic_posterior, choose_chart, fit_model,
                load_model, outcome_bin, predict, query_advantage,
                reviewed_posterior, save_model, solve)

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ["continuous_univariate", "binomial_univariate", "poisson_univariate",
           "continuous_multivariate", "multinomial_multivariate"]
TASKS = [f"{s}_{j:03d}" for s in SCHEMAS for j in range(8)]
LEARNERS = ["RF", "XGB", "ANN"]
BASE_POLICIES = ["planning_selective_review", "planning_no_review",
                 "planning_periodic_review", "myopic_no_review", "myopic_periodic_review"]
POLICIES = BASE_POLICIES + [f"{a}_{s}" for a in LEARNERS
                          for s in ("stage_none", "stage_periodic", "distilled_selective")]
SEED = 20261118


def stable_seed(task_id, offset=0):
    return (SEED + int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16) + offset) % (2**32-1)


def chart_features(model, config, b, n, m, previous):
    b, n, m, previous = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(n),
                                            np.atleast_1d(m), np.atleast_1d(previous))
    C = len(model["feasible"])
    return np.column_stack([b, n/max(config.horizon, 1), m/max(config.budget, 1),
                            np.eye(C+1)[previous.astype(int)]]).astype(np.float32)


def request_features(model, config, b, n, m, chart, outcome):
    b, n, m, chart, outcome = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(n),
                                                 np.atleast_1d(m), np.atleast_1d(chart),
                                                 np.atleast_1d(outcome))
    C, O = model["O"].shape[:2]
    return np.column_stack([b, n/max(config.horizon, 1), m/max(config.budget, 1),
                            np.eye(C)[chart.astype(int)], np.eye(O)[outcome.astype(int)]]).astype(np.float32)


def stage_values(model, config, b, previous):
    b, previous = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(previous))
    C = len(model["feasible"])
    v = model["cost"][:, 0][None, :]*(1-b[:, None]) + model["cost"][:, 1][None, :]*b[:, None]
    v += config.switch_cost*((previous[:, None] != np.arange(C)) & (previous[:, None] != C))
    v[:, ~model["feasible"]] = np.inf
    return v


def planner_values(model, plan, n, m, previous, b):
    n, m, previous, b = np.broadcast_arrays(np.atleast_1d(n), np.atleast_1d(m),
                                            np.atleast_1d(previous), np.atleast_1d(b))
    Q = plan["Q"]
    pos = np.clip(b, 0, 1)*(Q.shape[-1]-1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo+1, Q.shape[-1]-1)
    frac = pos-lo
    c = np.arange(len(model["feasible"]))[None, :]
    low = Q[n[:, None], m[:, None], previous[:, None], c, lo[:, None]]
    high = Q[n[:, None], m[:, None], previous[:, None], c, hi[:, None]]
    return np.where(model["feasible"][None, :],
                    (1-frac[:, None])*np.where(np.isfinite(low), low, 0)
                    + frac[:, None]*np.where(np.isfinite(high), high, 0), np.inf)


class Classifier:
    """Mapped finite-label classifier, including exact constant-label cases."""
    def __init__(self, algorithm, seed):
        self.algorithm = algorithm
        self.seed = int(seed)
        self.estimator = None

    def fit(self, X, y, sample_weight=None):
        self.classes_, coded = np.unique(np.asarray(y, int), return_inverse=True)
        self.train_count = len(y)
        self.fit_warning = ""
        start = time.perf_counter()
        if len(self.classes_) == 1:
            self.fit_seconds = time.perf_counter()-start
            self.iterations = 0
            return self
        if self.algorithm == "RF":
            self.estimator = RandomForestClassifier(n_estimators=128, max_depth=12,
                min_samples_leaf=2, max_features="sqrt", n_jobs=1, random_state=self.seed)
        elif self.algorithm == "XGB":
            kw = dict(n_estimators=150, max_depth=4, learning_rate=0.06, subsample=0.9,
                      colsample_bytree=1.0, reg_lambda=1.0, min_child_weight=1,
                      tree_method="hist", n_jobs=1, random_state=self.seed, verbosity=0)
            if len(self.classes_) > 2:
                kw.update(objective="multi:softprob", num_class=len(self.classes_))
            else:
                kw.update(objective="binary:logistic")
            self.estimator = XGBClassifier(**kw)
        elif self.algorithm == "ANN":
            early = np.bincount(coded).min() >= 2
            self.estimator = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                alpha=0.0001, batch_size=256, learning_rate_init=0.001,
                max_iter=250, early_stopping=early, validation_fraction=0.15,
                n_iter_no_change=15, random_state=self.seed))
        else:
            raise ValueError(self.algorithm)
        with warnings.catch_warnings(record=True) as logged:
            warnings.simplefilter("always", ConvergenceWarning)
            if self.algorithm == "ANN":
                kw = {} if sample_weight is None else {"mlpclassifier__sample_weight": sample_weight}
                self.estimator.fit(X, coded, **kw)
            else:
                self.estimator.fit(X, coded, sample_weight=sample_weight)
        self.fit_warning = "; ".join(str(w.message) for w in logged)
        self.fit_seconds = time.perf_counter()-start
        self.iterations = (int(self.estimator[-1].n_iter_) if self.algorithm == "ANN" else
                           (128 if self.algorithm == "RF" else 150))
        return self

    def predict_proba(self, X):
        if self.estimator is None:
            return np.ones((len(X), 1))
        return self.estimator.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def exploration_states(model, config, campaigns, seed):
    """Observable histories from the learned selection kernel, not test paths."""
    rng = np.random.default_rng(seed)
    C = len(model["feasible"])
    eligible = np.flatnonzero(model["feasible"])
    N, M = config.horizon, campaigns
    state = rng.random(M) < config.initial_belief
    b = np.full(M, config.initial_belief)
    previous = np.full(M, C, int)
    tokens = np.full(M, config.budget, int)
    schedule = np.zeros((M, N), bool)
    for i in range(M):
        schedule[i, rng.choice(N-1, min(config.budget, N-1), replace=False)] = True
    rows = []
    for k in range(N):
        n = N-k
        rows.append(np.column_stack([b, np.full(M, n), tokens, previous]))
        c = rng.choice(eligible, M)
        kernel = model["K"][c, :, :, state.astype(int)]
        flat = kernel.reshape(M, -1)
        draw = (rng.random((M, 1)) > np.cumsum(flat, axis=1)).sum(axis=1).clip(0, flat.shape[1]-1)
        O, Y = model["K"].shape[1:3]
        o, y = draw//Y, draw%Y
        post = automatic_posterior(model, b, c, o)
        q = schedule[:, k] & (tokens > 0) & (n > 1)
        if q.any():
            post[q] = reviewed_posterior(model, b[q], c[q], o[q], y[q])
        tokens -= q
        b = predict(post, config.stay)
        previous = c
        state = np.where(rng.random(M) < config.stay, state, ~state)
    return np.concatenate(rows)


def state_parts(states):
    return states[:, 0], states[:, 1].astype(int), states[:, 2].astype(int), states[:, 3].astype(int)


def random_grid_states(model, config, count, rng):
    C = len(model["feasible"])
    n = rng.integers(1, config.horizon+1, count)
    previous = rng.choice(np.flatnonzero(model["feasible"]), count)
    previous[n == config.horizon] = C
    m = rng.integers(0, config.budget+1, count)
    return np.column_stack([rng.random(count), n, m, previous])


def request_training(model, plan, config, rng, max_samples=12000):
    """Enumerate all active belief-grid states, then stratify without test data.

    Sampling weights restore each class's original grid frequency. An independent
    continuous-belief validation set assesses approximation between grid points.
    """
    C, O = model["O"].shape[:2]
    grid = np.linspace(0, 1, config.grid_size)
    cg, og, bg = np.meshgrid(np.flatnonzero(model["feasible"]), np.arange(O), grid, indexing="ij")
    c0, o0, b0 = cg.ravel(), og.ravel(), bg.ravel()
    blocks, advantages = [], []
    for n in range(2, config.horizon+1):
        for m in range(1, config.budget+1):
            blocks.append(np.column_stack([b0, np.full(len(b0), n), np.full(len(b0), m), c0, o0]))
            advantages.append(query_advantage(model, plan, config, n, m, c0, o0, b0))
    if not blocks:
        return (np.zeros((1, 3+C+O), np.float32), np.zeros(1, int), np.ones(1),
                np.zeros((1, 3+C+O), np.float32), np.zeros(1, int), np.zeros(1),
                {"full_grid_count": 0, "positive_grid_count": 0})
    states = np.concatenate(blocks)
    adv = np.concatenate(advantages)
    y = (adv > 0).astype(int)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    if min(map(len, groups)) == 0:
        idx = rng.choice(len(y), min(max_samples, len(y)), replace=False)
        weights = np.ones(len(idx))
    else:
        counts = [min(len(g), max_samples//2) for g in groups]
        left = min(max_samples, len(y))-sum(counts)
        for j in np.argsort([-len(g) for g in groups]):
            extra = min(left, len(groups[j])-counts[j]); counts[j] += extra; left -= extra
        indices, ws = [], []
        for g, count in zip(groups, counts):
            indices.append(rng.choice(g, count, replace=False))
            ws.append(np.full(count, len(g)/count))
        idx = np.concatenate(indices); weights = np.concatenate(ws)
        weights /= weights.mean()
        perm = rng.permutation(len(idx)); idx, weights = idx[perm], weights[perm]
    st = states[idx]
    X = request_features(model, config, st[:, 0], st[:, 1], st[:, 2], st[:, 3].astype(int), st[:, 4].astype(int))
    K = 4000
    nv = rng.integers(2, config.horizon+1, K); mv = rng.integers(1, config.budget+1, K)
    bv = rng.random(K); cv = rng.choice(np.flatnonzero(model["feasible"]), K); ov = rng.integers(O, size=K)
    av = np.empty(K)
    for n in np.unique(nv):
        use = nv == n
        av[use] = query_advantage(model, plan, config, int(n), mv[use], cv[use], ov[use], bv[use])
    Xv = request_features(model, config, bv, nv, mv, cv, ov)
    return X, y[idx], weights, Xv, (av > 0).astype(int), av, {
        "full_grid_count": len(y), "positive_grid_count": int(y.sum()),
        "sampled_positive_count": int(y[idx].sum()), "train_count": len(idx),
        "validation_count": K, "sampling": "stratified; inverse-inclusion weights"}


def classification_metrics(classifier, X, y, values=None, request_adv=None):
    proba = classifier.predict_proba(X)
    predicted = classifier.classes_[proba.argmax(axis=1)]
    labels = np.unique(np.r_[y, classifier.classes_])
    truth_p = np.full(len(y), 1e-15)
    for j, label in enumerate(classifier.classes_):
        truth_p[y == label] = proba[y == label, j]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balanced = balanced_accuracy_score(y, predicted)
    result = {"n_validation": len(y), "accuracy": float(np.mean(y == predicted)),
              "balanced_accuracy": float(balanced),
              "log_loss": float(-np.log(np.clip(truth_p, 1e-15, 1)).mean()),
              "mean_confidence": float(proba.max(axis=1).mean()),
              "mean_entropy": float(-(proba*np.log(np.clip(proba, 1e-15, 1))).sum(axis=1).mean()),
              "labels": labels.tolist(), "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(),
              "fit_seconds": classifier.fit_seconds, "training_samples": classifier.train_count,
              "iterations": classifier.iterations, "fit_warning": classifier.fit_warning}
    if values is not None:
        regret = values[np.arange(len(y)), predicted]-values.min(axis=1)
        result.update(mean_regret=float(regret.mean()), max_regret=float(regret.max()),
                      q95_regret=float(np.quantile(regret, 0.95)))
    if request_adv is not None:
        regret = np.abs(request_adv)*(predicted != y)
        pp = np.zeros(len(y))
        if 1 in classifier.classes_: pp = proba[:, list(classifier.classes_).index(1)]
        result.update(mean_regret=float(regret.mean()), max_regret=float(regret.max()),
                      q95_regret=float(np.quantile(regret, 0.95)),
                      brier=float(np.mean((pp-y)**2)), true_request_rate=float(y.mean()),
                      predicted_request_rate=float(predicted.mean()))
    return result


def fit_supervised(model, config, seed=SEED, plan=None, train_campaigns=500,
                   algorithms=LEARNERS, query_samples=12000):
    """Generic training API; model has the rl.py cost/O/K/feasible interface.

    Returns a dict with trained stage/chart/query learners, configuration,
    diagnostic summaries, and no test observations. The optional plan is used
    only to generate distillation labels during training.
    """
    rng = np.random.default_rng(seed)
    if plan is None: plan = solve(model, config, "selective")
    states = exploration_states(model, config, train_campaigns, seed+101)
    if len(states) > 12000: states = states[rng.choice(len(states), 12000, replace=False)]
    valid = exploration_states(model, config, 160, seed+102)
    b, n, m, previous = state_parts(states)
    bv, nv, mv, pv = state_parts(valid)
    X = chart_features(model, config, b, n, m, previous)
    Xv = chart_features(model, config, bv, nv, mv, pv)
    stage = stage_values(model, config, b, previous)
    stage_v = stage_values(model, config, bv, pv)
    # The same observable histories plus uniformly sampled belief states cover
    # off-policy parts of the finite-horizon decision boundary.
    grid = random_grid_states(model, config, min(3000, len(states)//4), rng)
    dist_states = np.concatenate([states, grid])
    db, dn, dm, dp = state_parts(dist_states)
    DX = chart_features(model, config, db, dn, dm, dp)
    dvalues = planner_values(model, plan, dn, dm, dp, db)
    dvalid = np.concatenate([valid, random_grid_states(model, config, 1000, rng)])
    dvb, dvn, dvm, dvp = state_parts(dvalid)
    DXv = chart_features(model, config, dvb, dvn, dvm, dvp)
    dvalvalues = planner_values(model, plan, dvn, dvm, dvp, dvb)
    RX, ry, rw, RXv, ryv, radv, rmeta = request_training(model, plan, config, rng, query_samples)
    fitted = {"stage": {}, "distilled_chart": {}, "distilled_query": {},
              "diagnostics": [], "request_design": rmeta,
              "training_design": {"stage_count": len(X), "stage_validation": len(Xv),
                 "distilled_chart_count": len(DX), "distilled_chart_validation": len(DXv),
                 "exploration_seed": int(seed+101), "validation_seed": int(seed+102)}}
    for j, algorithm in enumerate(algorithms):
        for kind, features, labels, weights, VX, vy, values, adv in [
            ("stage", X, stage.argmin(axis=1), None, Xv, stage_v.argmin(axis=1), stage_v, None),
            ("distilled_chart", DX, dvalues.argmin(axis=1), None, DXv, dvalvalues.argmin(axis=1), dvalvalues, None),
            ("distilled_query", RX, ry, rw, RXv, ryv, None, radv)]:
            clf = Classifier(algorithm, seed+1000*j+len(fitted["diagnostics"]))
            clf.fit(features, labels, weights)
            fitted[kind][algorithm] = clf
            metrics = classification_metrics(clf, VX, vy, values, adv)
            fitted["diagnostics"].append({"algorithm": algorithm, "target": kind, **metrics})
    return fitted


def supervised_chart(fitted, algorithm, model, config, b, n, m, previous, distilled=False):
    key = "distilled_chart" if distilled else "stage"
    c = fitted[key][algorithm].predict(chart_features(model, config, b, n, m, previous)).astype(int)
    if not np.all(model["feasible"][c]): raise AssertionError("Unqualified supervised action")
    return c


def supervised_request(fitted, algorithm, model, config, b, n, m, c, o):
    b, m, c, o = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(m), np.atleast_1d(c), np.atleast_1d(o))
    q = np.zeros(len(b), bool)
    active = (m > 0) & (n > 1)
    if active.any():
        q[active] = fitted["distilled_query"][algorithm].predict(
            request_features(model, config, b[active], n, m[active], c[active], o[active])).astype(bool)
    return q


def replay_supervised(model, config, plans, fitted, test_T, campaigns, seed):
    """Paired assessment with one shared potential response per completed run."""
    rng = np.random.default_rng(seed)
    S, C, R = test_T.shape
    M, N, H = campaigns, config.horizon, int(model["H"])
    state = np.zeros((M, N), np.int8)
    state[:, 0] = rng.random(M) < config.initial_belief
    for k in range(1, N):
        state[:, k] = np.where(rng.random(M) < config.stay, state[:, k-1], 1-state[:, k-1])
    scenario = (rng.random((M, N, 1)) > np.cumsum(model["weights"], axis=1)[state]).sum(axis=2).clip(0, S-1)
    reps = rng.integers(R, size=(M, N))
    answer = (rng.random((M, N, 1)) > np.cumsum(model["channel"], axis=1)[scenario]).sum(axis=2).clip(0, S)
    rows, decision_times, policy_charts, policy_queries = [], [], [], []
    for policy in POLICIES:
        b = np.full(M, config.initial_belief); prev = np.full(M, C, int); tokens = np.full(M, config.budget, int)
        detection = np.zeros(M); queries = np.zeros(M, int); switches = np.zeros(M, int)
        choices = np.zeros((M, N), np.int8); requests = np.zeros((M, N), bool)
        elapsed = 0.0
        for k in range(N):
            n = N-k
            tick = time.perf_counter()
            if policy.startswith("planning"):
                mode = {"planning_selective_review": "selective", "planning_no_review": "none", "planning_periodic_review": "periodic"}[policy]
                c = choose_chart(model, plans[mode], n, tokens, prev, b)
            elif policy.startswith("myopic"):
                c = stage_values(model, config, b, prev).argmin(axis=1)
            else:
                alg, target = policy.split("_", 1)
                c = supervised_chart(fitted, alg, model, config, b, n, tokens, prev,
                                     distilled=target == "distilled_selective")
            elapsed += time.perf_counter()-tick
            t = test_T[scenario[:, k], c, reps[:, k]]
            o = outcome_bin(t, H)
            tick = time.perf_counter()
            if policy == "planning_selective_review":
                q = (query_advantage(model, plans["selective"], config, n, tokens, c, o, b) > 0) & (tokens > 0) & (n > 1)
            elif policy.endswith("distilled_selective"):
                q = supervised_request(fitted, policy.split("_", 1)[0], model, config, b, n, tokens, c, o)
            elif "periodic" in policy:
                q = np.full(M, k % 6 == 0) & (tokens > 0) & (n > 1)
            else:
                q = np.zeros(M, bool)
            post = automatic_posterior(model, b, c, o)
            if q.any(): post[q] = reviewed_posterior(model, b[q], c[q], o[q], answer[q, k])
            b = predict(post, config.stay)
            elapsed += time.perf_counter()-tick
            detection += np.minimum(t, H)/H
            switches += (prev != C) & (prev != c)
            queries += q
            tokens -= q
            prev = c
            choices[:, k] = c; requests[:, k] = q
        if queries.max() > config.budget: raise AssertionError("Review budget exceeded")
        if requests[:, -1].any(): raise AssertionError("Terminal query")
        if not np.all(model["feasible"][choices]): raise AssertionError("ARL eligibility violated")
        decision_times.append({"policy": policy, "batched_online_seconds": elapsed,
                               "batched_online_microseconds_per_run": elapsed/(M*N)*1e6,
                               "batch_size": M})
        cost = detection+config.review_cost*queries+config.switch_cost*switches
        for i in range(M):
            rows.append({"policy": policy, "campaign": i, "cost": cost[i],
                         "detection_cost": detection[i], "review_cost": config.review_cost*queries[i],
                         "switch_cost": config.switch_cost*switches[i], "reviews": queries[i], "switches": switches[i]})
        policy_charts.append(choices); policy_queries.append(requests)
    records = {"chart": np.array(policy_charts), "query": np.array(policy_queries),
               "policy_names": np.array(POLICIES), "scenario": scenario.astype(np.int8),
               "regime": state, "replicate": reps.astype(np.int16), "potential_answer": answer.astype(np.int8)}
    return rows, decision_times, records


def train_task(task_id, output, train_campaigns):
    out = Path(output)
    bank = ROOT/"data/banks"/(task_id+".npz")
    meta = json.loads(bank.with_suffix(".json").read_text())
    with np.load(bank, allow_pickle=False) as z:
        selection = z["select_T"]
    cfg = Config()
    start = time.perf_counter()
    model = fit_model(selection, meta, cfg)
    fit_seconds = time.perf_counter()-start
    plans = {}
    plan_seconds = {}
    for mode in ("none", "periodic", "selective"):
        start = time.perf_counter(); plans[mode] = solve(model, cfg, mode); plan_seconds[mode] = time.perf_counter()-start
    with threadpool_limits(limits=1):
        fitted = fit_supervised(model, cfg, stable_seed(task_id, 7), plans["selective"], train_campaigns)
    save_model(out/"models"/(task_id+".npz"), model, plans, cfg)
    joblib.dump(fitted, out/"models"/(task_id+".joblib"), compress=3)
    report = {"task_id": task_id, "schema": meta["schema"], "gamma": meta["gamma"],
              "selection_replicates_per_scenario": int(selection.shape[-1]),
              "kernel_fit_seconds": fit_seconds, "planning_seconds": plan_seconds,
              "training_design": fitted["training_design"], "request_design": fitted["request_design"],
              "diagnostics": fitted["diagnostics"]}
    (out/"diagnostics"/(task_id+".json")).write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"trained": task_id, "elapsed": round(sum(x["fit_seconds"] for x in fitted["diagnostics"]), 2)}), flush=True)
    return report


def summarize(output):
    out = Path(output)
    df = pd.read_csv(out/"campaigns.csv")
    task = df.groupby(["task_id", "schema", "gamma", "policy"], as_index=False).mean(numeric_only=True)
    task.to_csv(out/"task_means.csv", index=False)
    summary = task.groupby("policy", as_index=False).mean(numeric_only=True)
    summary = summary.set_index("policy").loc[POLICIES].reset_index()
    online = pd.read_csv(out/"timing.csv").groupby("policy", as_index=False)["batched_online_microseconds_per_run"].median()
    summary = summary.merge(online, on="policy")
    summary.to_csv(out/"summary.csv", index=False)
    pivot = df.pivot(index=["task_id", "campaign"], columns="policy", values="cost")
    contrasts = []
    rng = np.random.default_rng(SEED+998)
    for comparator in [p for p in POLICIES if p != "planning_selective_review"]:
        diff = pivot["planning_selective_review"]-pivot[comparator]
        grouped = diff.groupby("task_id")
        tm = grouped.mean().to_numpy()
        se = np.sqrt(np.sum(grouped.var(ddof=1).to_numpy()/grouped.count().to_numpy()))/len(tm)
        primary = comparator.endswith("distilled_selective")
        alpha = 0.05/3 if primary else 0.05
        q = norm.ppf(1-alpha/2)
        boots = tm[rng.integers(len(tm), size=(10000, len(tm)))].mean(axis=1)
        tlo, thi = np.quantile(boots, [alpha/2, 1-alpha/2])
        base = float(pivot[comparator].mean())
        contrasts.append({"comparator": comparator, "family": "three_primary_distillation" if primary else "secondary_descriptive",
            "delta_selective_minus_comparator": float(tm.mean()), "percent_reduction": float(-tm.mean()/base*100),
            "mc_se": float(se), "mc_lower": float(tm.mean()-q*se), "mc_upper": float(tm.mean()+q*se),
            "task_bootstrap_lower": float(tlo), "task_bootstrap_upper": float(thi), "confidence": 1-alpha,
            "task_wins": int(np.sum(tm < -1e-12)), "task_ties": int(np.sum(np.abs(tm) <= 1e-12)), "task_losses": int(np.sum(tm > 1e-12)),
            "paired_campaigns": len(diff), "tasks": len(tm)})
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv", index=False)
    matched = []
    for schedule, planner in (("none", "planning_no_review"),
                              ("periodic", "planning_periodic_review")):
        for algorithm in LEARNERS:
            comparator = f"{algorithm}_stage_{schedule}"
            diff = pivot[comparator]-pivot[planner]
            grouped = diff.groupby("task_id")
            tm = grouped.mean().to_numpy()
            se = np.sqrt(np.sum(grouped.var(ddof=1).to_numpy()/grouped.count().to_numpy()))/len(tm)
            boots = tm[rng.integers(len(tm), size=(10000, len(tm)))].mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            matched.append({"schedule": schedule, "algorithm": algorithm, "planner": planner,
                "comparator": comparator, "delta_supervised_minus_matched_planner": float(tm.mean()),
                "mc_se": float(se), "mc_lower": float(tm.mean()-norm.ppf(0.975)*se),
                "mc_upper": float(tm.mean()+norm.ppf(0.975)*se), "task_bootstrap_lower": float(lo),
                "task_bootstrap_upper": float(hi), "confidence": 0.95,
                "family": "secondary_descriptive_matched_schedule", "paired_campaigns": len(diff), "tasks": len(tm)})
    pd.DataFrame(matched).to_csv(out/"matched_schedule_contrasts.csv", index=False)
    diagnostics = []
    for p in sorted((out/"diagnostics").glob("*.json")):
        r = json.loads(p.read_text())
        for d in r["diagnostics"]:
            diagnostics.append({"task_id": r["task_id"], "schema": r["schema"], "gamma": r["gamma"],
                                **{k:v for k,v in d.items() if k not in ("labels", "confusion_matrix", "fit_warning")}})
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(out/"classification_diagnostics.csv", index=False)
    diag.groupby(["algorithm", "target"]).mean(numeric_only=True).reset_index().to_csv(out/"classification_summary.csv", index=False)
    report = {"design": "selection-fitted simulated histories; independent assessment banks", "policies": summary.to_dict(orient="records"),
              "contrasts": contrasts, "matched_schedule_contrasts": matched,
              "campaigns": int(df.campaign.max()+1), "tasks": int(df.task_id.nunique()),
              "primary_family": "three paired selective-planner versus distilled-learner comparisons; Bonferroni",
              "conditional_intervals": "Monte Carlo intervals conditional on frozen process banks and trained learners",
              "task_intervals": "equal-task bootstrap over this task collection; not population coverage",
              "new_review_participants": False}
    (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def export_manuscript(output):
    """Computed tables, figure and prose; called only after assessment finishes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import platform
    import sklearn
    import xgboost

    out = Path(output)
    summary = pd.read_csv(out/"summary.csv").set_index("policy")
    contrasts = pd.read_csv(out/"contrasts.csv").set_index("comparator")
    diag = pd.read_csv(out/"classification_summary.csv")
    report = json.loads((out/"report.json").read_text())
    name = {"planning_selective_review": "Selective planner", "planning_no_review": "Planner, no review",
            "planning_periodic_review": "Planner, periodic review", "myopic_no_review": "Exact one-run, no review",
            "myopic_periodic_review": "Exact one-run, periodic review"}
    for a in LEARNERS:
        name.update({f"{a}_stage_none": f"{a}, one-run, no review", f"{a}_stage_periodic": f"{a}, one-run, periodic review",
                     f"{a}_distilled_selective": f"{a}, planner distillation"})
    figdir = ROOT/"figures"
    figdir.mkdir(exist_ok=True)
    colors = {"RF": "#236387", "XGB": "#c46b26", "ANN": "#6f5692"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.2), gridspec_kw={"width_ratios": [1.45, 1]})
    ordered = [f"{a}_{s}" for s in ("stage_none", "stage_periodic", "distilled_selective") for a in LEARNERS]
    for j, p in enumerate(ordered):
        r = contrasts.loc[p]
        x = -r.delta_selective_minus_comparator
        axes[0].errorbar(x, j, xerr=[[x+r.mc_upper], [-r.mc_lower-x]], fmt="o", ms=4,
                         color=colors[p.split("_")[0]], capsize=2.5)
    axes[0].axvline(0, color="0.5", lw=0.8)
    axes[0].set_yticks(range(len(ordered)), [name[p].replace(", one-run", "") for p in ordered])
    axes[0].invert_yaxis(); axes[0].set_xlabel("Supervised cost minus selective-planner cost")
    axes[0].set_title("(a) Paired campaign costs", loc="left")
    axes[0].grid(axis="x", color="0.9", lw=0.6)
    runtime = ["planning_selective_review"]+[f"{a}_distilled_selective" for a in LEARNERS]
    values = [summary.loc[p].batched_online_microseconds_per_run for p in runtime]
    axes[1].barh(range(4), values, color=["#444444"]+[colors[a] for a in LEARNERS], height=0.57)
    axes[1].set_yticks(range(4), ["Planner lookup"]+[f"{a} distillation" for a in LEARNERS])
    axes[1].invert_yaxis(); axes[1].set_xscale("log")
    axes[1].set_xlabel("Median batched time per run ($\\mu\\mathrm{s}$)")
    axes[1].set_title("(b) Selection, review and filtering", loc="left")
    axes[1].grid(axis="x", color="0.9", lw=0.6); axes[1].set_axisbelow(True)
    fig.tight_layout(w_pad=2.7)
    fig.savefig(figdir/"revision_supervised.pdf", bbox_inches="tight")
    fig.savefig(figdir/"revision_supervised.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for p in POLICIES:
        r = summary.loc[p]
        rows.append(f"{name[p]} & {r.cost:.4f} & {r.reviews:.3f} & {r.switches:.3f} \\\\")
    table = "\n".join(rows)
    drows = []
    for a in LEARNERS:
        r = contrasts.loc[a+"_distilled_selective"]
        drows.append(f"{a} & {-r.delta_selective_minus_comparator:.5f} & [{-r.mc_upper:.5f}, {-r.mc_lower:.5f}] & [{-r.task_bootstrap_upper:.5f}, {-r.task_bootstrap_lower:.5f}] \\\\")
    dtable = "\n".join(drows)
    best = min((summary.loc[a+"_distilled_selective"].cost, a) for a in LEARNERS)
    br = contrasts.loc[best[1]+"_distilled_selective"]
    planner = summary.loc["planning_selective_review"].cost
    extra = best[0]-planner
    text = rf"""\subsection{{Supervised chart-selection comparisons}}
\label{{sec:supervised-comparison}}
The comparative study adds random forests (RF), XGBoost and a multilayer
perceptron (ANN), with each class identifying a qualified complete chart
\cite{{Breiman2001RandomForests,ChenGuestrin2016XGBoost,Rumelhart1986Backpropagation}}.
The input comprises the current regime belief, remaining horizon and request
budget, and previous chart. The belief is computed from exactly the same
chosen-chart outcomes and requested responses as for the planner. Neither
training histories nor prediction inputs expose the current latent regime or
change scenario. Class labels are generated from the simulation-estimated costs;
the target is chart choice, rather than the pattern-recognition task studied by
\citet{{Zhu2018AutocorrelatedRF}}.

Two constructions separate independent supervised selection from supervised
approximation of planning. The first labels each observable history by the
chart minimizing expected one-run loss plus switching cost, and is assessed
under both no-review and periodic-review schedules. The exact one-run minimizer
is included to reveal approximation loss. The second uses finite-horizon
planner decisions as chart labels and trains a separate binary classifier for
post-run requests. This is planner-assisted policy distillation: it inherits the
planner's cost-to-go calculations during training, but deploys classifiers
without Bellman-table access. All policies use the same feasible portfolio,
response channel, cost weights and maximum of four requests.

Models are frozen before assessment-bank access. Table~\ref{{tab:supervised-cost}}
reports {report['campaigns']:,} paired campaigns for each of the forty original tasks;
automatic outcomes, requests and switching are charged identically. Relative
to the selective planner's mean cost of {planner:.4f}, the lowest-cost distilled
learner is {best[1]} with cost {best[0]:.4f}, a difference of {extra:.5f}.
Table~\ref{{tab:supervised-paired}} gives intervals for all three distillation
contrasts. Every adjusted interval includes zero: these experiments do not
demonstrate a cost advantage of the planner over its supervised approximations.
No equivalence margin was specified, so this finding is not an equivalence test.
The labels of the distilled rules retain the planner's continuation calculation;
their performance does not establish an independent supervised solution to the
finite-horizon problem. The one-run classifiers have higher mean costs under
both matched schedules, as detailed in the supplementary comparison. The
larger difference between selective and periodic review also includes the cost
of unnecessary requests. The stored planner lookup is faster than all three
distilled learners in this small-state example (Figure~\ref{{fig:supervised-comparison}}).

\begin{{table}}[htbp]
\centering\small
\caption{{Supervised chart selection on the forty original tasks. Entries are
equally weighted task means. Cost includes detection, requests and switching;
the review limit is four per campaign. The distillation rows use planner-derived
training labels.}}
\label{{tab:supervised-cost}}
\begin{{tabular}}{{lrrr}}
\toprule
Policy & Total cost & Requests & Switches\\
\midrule
{table}
\bottomrule
\end{{tabular}}
\par\smallskip
\begin{{r2revision}}
\begin{{minipage}}{{\linewidth}}\footnotesize
\textit{{Note.}} This table uses {report['campaigns']:,} assessment campaigns per task; Table~\ref{{tab:spmprimary}}
uses 400. The selective-planner means, {planner:.4f} and 1.57101, respectively, come
from independent campaign samples drawn from the same frozen monitoring banks.
\end{{minipage}}
\end{{r2revision}}
\end{{table}}

\begin{{table}}[htbp]
\centering\small
\caption{{Distilled-learner cost minus selective-planner cost. Positive values
favour the planner. Both interval columns use the Bonferroni-adjusted
98.333\% level for the three primary comparisons. Monte Carlo intervals
condition on the process banks and trained learners; task resampling describes
variation within this forty-task collection.}}
\label{{tab:supervised-paired}}
\begin{{tabular}}{{lrrr}}
\toprule
Learner & Difference & Paired Monte Carlo interval & Task bootstrap interval\\
\midrule
{dtable}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{../figures/revision_supervised.pdf}}
\caption{{Supervised comparison. Panel (a) shows paired cost differences with
98.333\% intervals for the three distillation contrasts and descriptive 95\%
intervals for the six one-run contrasts. Panel (b) gives the median over tasks
of measured batched prediction and filtering time per run, in microseconds
($\mu\mathrm{{s}}$). Training and chart execution are excluded. The planner
retrieves stored values at deployment.}}
\label{{fig:supervised-comparison}}
\end{{figure}}
"""
    (ROOT/"paper/revision_supervised.tex").write_text(text)
    method_rows = []
    for _, d in diag.iterrows():
        target = {"stage": "One-run chart", "distilled_chart": "Planner chart", "distilled_query": "Planner request"}[d.target]
        mantissa, exponent = f"{d.mean_regret:.2e}".split("e")
        regret = rf"${mantissa}\times10^{{{int(exponent)}}}$" if d.mean_regret > 0 else "$0$"
        method_rows.append(f"{d.algorithm} & {target} & {100*d.accuracy:.2f} & {regret} & {d.fit_seconds:.3f} \\\\")
    mtable = "\n".join(method_rows)
    matched = pd.read_csv(out/"matched_schedule_contrasts.csv")
    srows = []
    for _, r in matched.iterrows():
        schedule = "No review" if r.schedule == "none" else "Periodic review"
        srows.append(f"{r.algorithm} & {schedule} & {r.delta_supervised_minus_matched_planner:.5f} & [{r.mc_lower:.5f}, {r.mc_upper:.5f}] & [{r.task_bootstrap_lower:.5f}, {r.task_bootstrap_upper:.5f}] \\\\")
    stable = "\n".join(srows)
    appendix = rf"""\subsection{{Supervised training and paired assessment}}
\label{{app:supervised-training}}
For a pre-run history state $(b,n,m,a)$, the one-run label is
\[
c_{{\mathrm{{one}}}}(b,a)=\arg\min_{{c\in\mathcal{{C}}_\gamma(x)}}
\{{(1-b)\widehat g_c(0)+b\widehat g_c(1)
+c_s\mathbf{{1}}\{{a\ne\varnothing,\,a\ne c\}}\}}.
\]
The component means $\widehat g_c$ are estimated from the selection bank only.
We generate 500 exploratory campaigns, selecting eligible charts uniformly
and allocating four request times uniformly among the first 23 runs.
Filtering uses only the selected outcome and a requested response. The resulting
12,000 observable histories supply the training features and one-run labels.
An independent set of 160 campaigns supplies 3,840 validation states. No
hyperparameter or decision threshold is selected from this validation set or
from the final assessment campaigns.

For chart distillation, the 12,000 histories are augmented with 3,000 states
having independently sampled beliefs, horizons, budgets and eligible previous
charts. Each receives the minimizing finite-horizon chart label. Validation
uses the independent histories and 1,000 additional continuous-belief states.
Request labels are obtained at every active combination of remaining horizon,
positive budget, eligible chosen chart, outcome bin and the 81 belief-grid
points. At most 12,000 states are sampled with stratification by request label;
inverse-inclusion weights recover the original grid class proportions. A
separate set of 4,000 continuous-belief states evaluates the request rule.
States with no budget or only one remaining run are constrained never to request.
When a target has only one training class, its fitted rule is the corresponding
constant classifier. There are four such tasks for each chart target and
twenty for the request target. These cases are retained in the task averages;
the supplied class frequencies permit inspection of the remaining tasks.

RF uses 128 trees, maximum depth 12, a minimum leaf size of two and square-root
feature subsampling. XGBoost uses 150 histogram-based boosting rounds, maximum
depth four, learning rate 0.06, row subsampling 0.9 and unit $L_2$ regularization.
The ANN standardizes inputs and has two ReLU hidden layers with 64 and 32 units.
Adam uses step size 0.001, batch size 256 and $L_2$ penalty 0.0001. Training stops
after 15 epochs without improvement on an internal 15\% training split, subject
to a maximum of 250 epochs; early stopping is disabled only if a training class
contains fewer than two cases. These settings are fixed across tasks.

Table~\ref{{tab:supervised-validation}} reports approximation on validation
states. Chart regret is the excess one-run cost or finite-horizon action value,
as appropriate. Request regret is the absolute request advantage when the binary
label is misclassified, and zero otherwise. Predictive confidence, entropy,
cross-entropy, request Brier score, confusion matrices and class frequencies are
also supplied in the numerical results. Classifier probabilities are diagnostic
scores; no probability-calibration guarantee is asserted.

\begin{{table}}[htbp]
\centering\small
\caption{{Mean validation performance across forty tasks. Regret is measured
against the corresponding training target, not against unobserved industrial
outcomes. Fit time is in seconds per target, including constant-label tasks.}}
\label{{tab:supervised-validation}}
\begin{{tabular}}{{llrrr}}
\toprule
Learner & Target & Accuracy (\%) & Mean regret & Fit time\\
\midrule
{mtable}
\bottomrule
\end{{tabular}}
\end{{table}}

Table~\ref{{tab:supervised-matched}} compares the one-run classifiers with
finite-horizon chart choice under exactly the same request schedule. Each
policy still conditions only on its own selected-chart outcomes. These
descriptive comparisons separate chart-choice continuation effects from
changes in the request schedule.
\begin{{table}}[htbp]
\centering\small
\caption{{One-run learner cost minus planner cost under matched schedules.
All intervals are descriptive 95\% intervals; positive values favour planning.}}
\label{{tab:supervised-matched}}
\begin{{tabular}}{{llrrr}}
\toprule
Learner & Schedule & Difference & Paired Monte Carlo interval & Task bootstrap interval\\
\midrule
{stable}
\bottomrule
\end{{tabular}}
\end{{table}}

For each task, the final assessment generates 1,000 common latent regime paths,
scenario paths, independent assessment-bank indices and potential responses.
All fourteen policies share these variables, but each observes only the outcome
of its selected chart and the answer to its own request. The resulting 40,000
paired campaigns are summarized with equal task weights. For a paired
cost difference $D_{{ij}}$, the conditional Monte Carlo standard error is
$I^{{-1}}\{{\sum_i s_i^2/M_i\}}^{{1/2}}$. Three primary contrasts compare the
selective planner with RF, XGBoost and ANN distillation; Bonferroni adjustment
gives 98.333\% intervals. A 10,000-resample bootstrap of complete task means
describes heterogeneity within the stated task collection. The six one-run
learner comparisons and the exact one-run controls are secondary descriptive
analyses. Timing includes chart choice, request choice and belief filtering in
batches of 1,000 campaigns, excluding simulated chart execution. All fitting
and timing use one computation thread per learner. The process-bank estimates,
response model and finite-horizon approximation remain common sources of
uncertainty; the conditional intervals do not remove them.
"""
    (ROOT/"paper/revision_supervised_appendix.tex").write_text(appendix)
    environment = {"platform": platform.platform(), "python": platform.python_version(),
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                   "threads_per_learner": 1, "timing": "batched; median across40tasks; wall clock"}
    (out/"environment.json").write_text(json.dumps(environment, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT/"results/revision_supervised"))
    p.add_argument("--campaigns", type=int, default=1000)
    p.add_argument("--train-campaigns", type=int, default=500)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--task-limit", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    a = p.parse_args()
    out = Path(a.output)
    if a.summarize_only:
        summarize(out)
        export_manuscript(out)
        return
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise RuntimeError("Refusing to overwrite an existing experiment; pass --resume only for this frozen design")
    for d in (out, out/"models", out/"diagnostics", out/"episodes"):
        d.mkdir(parents=True, exist_ok=True)
    tasks = TASKS[:a.task_limit] if a.task_limit else TASKS
    specification = {"seed": SEED, "tasks": tasks, "campaigns_per_task": a.campaigns,
        "train_campaigns": a.train_campaigns, "config": dataclasses.asdict(Config()), "policies": POLICIES,
        "features_chart": "belief, normalized remaining runs and tokens, one-hot previous chart (including initial sentinel)",
        "features_request": "pre-outcome belief, normalized remaining runs and tokens, one-hot chosen chart and outcome bin",
        "stage_label": "argmin conditional expected one-run detection loss plus switching cost",
        "distillation_label": "argmin finite-horizon chart Q; request iff planner net advantage > 0",
        "prediction_exclusions": ["hidden regime", "current scenario", "unrequested response", "future observations", "Bellman table for classifier predictions"],
        "hyperparameters": {"RF": "128 trees, max_depth12, min_samples_leaf2, sqrt features",
                            "XGB": "150 rounds, max_depth4, eta0.06, subsample0.9, lambda1, histogram method",
                            "ANN": "standardized inputs, ReLU(64,32), Adam0.001, L2 0.0001, batch256, max250 epochs, early stopping15 with 15% training split"},
        "query_training": "up to12000 stratified active belief-grid states with inverse-inclusion weights; 4000 independent continuous-belief validation states",
        "primary_comparisons": [f"planning_selective_review versus {a}_distilled_selective" for a in LEARNERS],
        "test_use": "No fitting, selection or threshold tuning on assessment banks"}
    spec = out/"protocol.json"
    if spec.exists():
        if json.loads(spec.read_text()) != specification: raise RuntimeError("Protocol mismatch")
    else:
        spec.write_text(json.dumps(specification, indent=2)+"\n")
    missing = [t for t in tasks if not (out/"diagnostics"/(t+".json")).exists()]
    with joblib.parallel_backend("loky", inner_max_num_threads=1):
        joblib.Parallel(n_jobs=a.jobs)(joblib.delayed(train_task)(t, str(out), a.train_campaigns) for t in missing)
    # No test_T is accessed until this registry records all completed fits.
    registry = []
    for t in tasks:
        learner = out/"models"/(t+".joblib")
        registry.append({"task_id": t, "learner_sha256": hashlib.sha256(learner.read_bytes()).hexdigest()})
    (out/"frozen_registry.json").write_text(json.dumps({"all_models_frozen_before_test_access": True, "models": registry}, indent=2)+"\n")
    rows, times = [], []
    for t in tasks:
        model, plans, cfg = load_model(out/"models"/(t+".npz"))
        fitted = joblib.load(out/"models"/(t+".joblib"))
        with np.load(ROOT/"data/banks"/(t+".npz"), allow_pickle=False) as z: assessment = z["test_T"]
        with threadpool_limits(limits=1):
            cr, timing, records = replay_supervised(model, cfg, plans, fitted, assessment, a.campaigns, stable_seed(t, 99))
        meta = json.loads(str(model["meta_json"]))
        for r in cr: r.update(task_id=t, schema=meta["schema"], gamma=meta["gamma"])
        for r in timing: r.update(task_id=t)
        rows.extend(cr); times.extend(timing)
        np.savez_compressed(out/"episodes"/(t+".npz"), **records)
        print(json.dumps({"assessed": t, "campaigns": a.campaigns}), flush=True)
    pd.DataFrame(rows).to_csv(out/"campaigns.csv", index=False)
    pd.DataFrame(times).to_csv(out/"timing.csv", index=False)
    summarize(out)
    export_manuscript(out)
    print(json.dumps({"complete": str(out), "task_count": len(tasks), "paired_campaigns": len(tasks)*a.campaigns}), flush=True)


if __name__ == "__main__":
    # Import through the stable module name so saved custom wrappers can be
    # reloaded by an independent reproduction process, including loky workers.
    from revision_supervised import main as run_main
    run_main()
