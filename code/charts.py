"""Frozen chart families and explicitly specified process generators.

All functions are pure given the task, frozen reference model, and RNG.
An observation array has shape (replicates, time, variables).  Scores have
shape (charts, replicates, time). An alarm occurs when score > threshold.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from scipy.special import xlogy
from scipy.stats import binom, poisson

BASE_SEED = 20261024
SCHEMAS = (
    "continuous_univariate", "binomial_univariate", "poisson_univariate",
    "continuous_multivariate", "multinomial_multivariate",
)


@dataclass(frozen=True)
class Task:
    task_id: str
    schema: str
    schema_index: int
    index: int
    setting: int
    gamma: int


def all_tasks() -> list[Task]:
    return [Task(f"{s}_{j:03d}", s, i, j, j % 4, 100 if j < 4 else 300)
            for i, s in enumerate(SCHEMAS) for j in range(8)]


def task_from_id(task_id: str) -> Task:
    return next(t for t in all_tasks() if t.task_id == task_id)


def rng_for(task: Task, phase: int, scenario: int = 0) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(
        [BASE_SEED, task.schema_index, task.index, phase, scenario]))


def chart_names(task: Task) -> list[str]:
    if task.schema == "continuous_univariate":
        return ["Shewhart_absZ", "EWMA_0.10", "CUSUM_0.50"]
    if task.schema in ("binomial_univariate", "poisson_univariate"):
        return ["ExactTail", "EWMA_0.10", "LR_CUSUM"]
    if task.schema == "continuous_multivariate":
        return ["Hotelling_T2", "MEWMA_0.20", "PCA_Q", "kNN_5"]
    return ["Multinomial_deviance", "MEWMA_0.20", "LR_CUSUM_category1"]


def scenario_names(task: Task) -> list[str]:
    if task.schema == "continuous_multivariate":
        return ["sparse_location", "dense_location", "scale", "relationship_break"]
    if task.schema == "multinomial_multivariate":
        return ["category1_shift", "category2_shift", "category1_drift", "overdispersion"]
    return ["small_location", "large_location", "linear_drift", "dispersion"]


def parameters(task: Task) -> dict[str, Any]:
    g = task.setting
    if task.schema == "continuous_univariate":
        return {"mean0": 0., "sd0": 1., "small_shift": .25+.10*g,
                "large_shift": 1.2+.1*g, "drift_per_observation": .01+.005*g,
                "sd_multiplier": 1.35+.1*g}
    if task.schema == "binomial_univariate":
        p0 = .04+.04*g
        return {"n": [30, 50, 80, 120][g], "p0": p0,
                "small_p": min(.9, p0*1.5), "large_p": min(.9, p0*2.2),
                "drift_per_observation": .0005+.00015*g,
                "beta_concentration": 20.+10*g,
                "cusum_p_up": min(.95, p0*1.8), "cusum_p_down": .5*p0}
    if task.schema == "poisson_univariate":
        mu = float([2, 4, 8, 12][g])
        return {"mu0": mu, "small_mu": mu+.35*np.sqrt(mu),
                "large_mu": mu+1.1*np.sqrt(mu),
                "drift_per_observation": .03*np.sqrt(mu),
                "nb_shape": float([2, 3, 4, 5][g]),
                "cusum_mu_up": mu+np.sqrt(mu),
                "cusum_mu_down": max(.05, mu-np.sqrt(mu))}
    if task.schema == "continuous_multivariate":
        return {"dimension": 4, "rho0": [.1, .3, .5, .7][g],
                "sd": [1., .8, 1.2, 1.5], "sparse_shift": .55+.1*g,
                "dense_shift": .35+.05*g, "scale_multiplier": 1.35+.05*g,
                "rho_changed": -.1, "reference_size": 256,
                "pca_retained": 2, "knn_k": 5}
    return {"n": [30, 50, 80, 120][g],
            "p0": [.55-.03*g, .20+.01*g, .15+.01*g, .10+.01*g],
            "category1_shift": .025+.005*g, "category2_shift": .08+.01*g,
            "drift_per_observation": .001+.0002*g,
            "dirichlet_concentration": 80., "cusum_shift": .06}


def make_model(task: Task) -> dict[str, np.ndarray]:
    """Create the reference fit independently of every calibration/test path."""
    par = parameters(task)
    if task.schema == "continuous_multivariate":
        sd = np.asarray(par["sd"])
        corr = (1-par["rho0"])*np.eye(4)+par["rho0"]*np.ones((4, 4))
        cov = sd[:, None]*corr*sd[None, :]
        chol = np.linalg.cholesky(cov)
        whitener = np.linalg.inv(chol).T
        ref = rng_for(task, 1).standard_normal((par["reference_size"], 4))@chol.T
        # PCA is fitted to its independent reference sample. Centering is frozen.
        center = ref.mean(axis=0)
        _, vectors = np.linalg.eigh(np.cov(ref, rowvar=False))
        basis = vectors[:, -par["pca_retained"]:]
        return {"cov": cov, "chol": chol, "whitener": whitener,
                "reference": ref, "reference_white": ref@whitener,
                "pca_center": center, "pca_basis": basis}
    if task.schema == "multinomial_multivariate":
        p = np.asarray(par["p0"])
        cov = par["n"]*(np.diag(p)-np.outer(p, p))
        whitener = np.linalg.inv(np.linalg.cholesky(cov[:3, :3])).T
        up, down = p.copy(), p.copy()
        up[1] += par["cusum_shift"]; up[0] -= par["cusum_shift"]
        down[1] -= par["cusum_shift"]; down[0] += par["cusum_shift"]
        return {"p0": p, "whitener": whitener,
                "lr_up": np.log(up/p), "lr_down": np.log(down/p)}
    return {}


def generate_paths(task: Task, nrep: int, horizon: int,
                   rng: np.random.Generator, scenario: int | None = None) -> np.ndarray:
    par = parameters(task)
    g = task.setting
    shape = (nrep, horizon)
    tt = np.arange(1, horizon+1, dtype=float)
    if task.schema == "continuous_univariate":
        x = rng.standard_normal(shape)
        if scenario == 0: x += par["small_shift"]
        elif scenario == 1: x += par["large_shift"]
        elif scenario == 2: x += par["drift_per_observation"]*tt
        elif scenario == 3: x *= par["sd_multiplier"]
        return x[:, :, None]
    if task.schema == "binomial_univariate":
        p = par["p0"]
        if scenario == 0: p = par["small_p"]
        elif scenario == 1: p = par["large_p"]
        elif scenario == 2: p = np.minimum(.95, p+par["drift_per_observation"]*tt)
        elif scenario == 3:
            kap = par["beta_concentration"]
            p = rng.beta(kap*p, kap*(1-p), size=shape)
        return rng.binomial(par["n"], p, size=shape)[:, :, None]
    if task.schema == "poisson_univariate":
        mu = par["mu0"]
        if scenario == 0: mu = par["small_mu"]
        elif scenario == 1: mu = par["large_mu"]
        elif scenario == 2: mu = mu+par["drift_per_observation"]*tt
        elif scenario == 3:
            r = par["nb_shape"]
            return rng.negative_binomial(r, r/(r+mu), size=shape)[:, :, None]
        return rng.poisson(mu, size=shape)[:, :, None]
    if task.schema == "continuous_multivariate":
        rho = par["rho_changed"] if scenario == 3 else par["rho0"]
        sd = np.asarray(par["sd"])
        corr = (1-rho)*np.eye(4)+rho*np.ones((4, 4))
        cov = sd[:, None]*corr*sd[None, :]
        x = rng.standard_normal((nrep, horizon, 4))@np.linalg.cholesky(cov).T
        if scenario == 0: x[:, :, 0] += par["sparse_shift"]*sd[0]
        elif scenario == 1: x += par["dense_shift"]*sd
        elif scenario == 2: x *= par["scale_multiplier"]
        return x
    p = np.asarray(par["p0"])
    if scenario == 0:
        p = p.copy(); p[1] += par["category1_shift"]; p[0] -= par["category1_shift"]
    elif scenario == 1:
        p = p.copy(); p[2] += par["category2_shift"]; p[0] -= par["category2_shift"]
    if scenario in (None, 0, 1):
        return rng.multinomial(par["n"], p, size=shape)
    if scenario == 2:
        d = np.minimum(p[0]-.05, par["drift_per_observation"]*tt)
        probs = np.broadcast_to(p, (horizon, 4)).copy()
        probs[:, 1] += d; probs[:, 0] -= d
        # Sequential binomial construction supports time-varying probabilities.
        rem = np.full(shape, par["n"], dtype=np.int64)
        out = np.zeros((nrep, horizon, 4), dtype=np.int64)
        total = np.ones(horizon)
        for j in range(3):
            out[:, :, j] = rng.binomial(rem, probs[:, j]/total)
            rem -= out[:, :, j]; total -= probs[:, j]
        out[:, :, 3] = rem
        return out
    probs = rng.dirichlet(par["dirichlet_concentration"]*p, size=shape)
    rem = np.full(shape, par["n"], dtype=np.int64)
    out = np.zeros((nrep, horizon, 4), dtype=np.int64)
    total = np.ones(shape)
    for j in range(3):
        out[:, :, j] = rng.binomial(rem, np.clip(probs[:, :, j]/total, 0, 1))
        rem -= out[:, :, j]; total -= probs[:, :, j]
    out[:, :, 3] = rem
    return out


def _cusum(increments: np.ndarray) -> np.ndarray:
    cs = np.cumsum(increments, axis=1)
    running_min = np.minimum.accumulate(cs, axis=1)
    return cs-np.minimum(0., running_min)


def _ewma(z: np.ndarray, lam: float) -> np.ndarray:
    # scipy's lfilter starts from the all-zero state by default.
    return lfilter([lam], [1., -(1-lam)], z, axis=1)


def score_paths(task: Task, model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    par = parameters(task)
    if task.schema == "continuous_univariate":
        y = np.asarray(x[:, :, 0], dtype=float)
        ew = _ewma(y, .1)/np.sqrt(.1/1.9)
        cu = np.maximum(_cusum(y-.5), _cusum(-y-.5))
        return np.stack([np.abs(y), np.abs(ew), cu])
    if task.schema == "binomial_univariate":
        y = np.asarray(x[:, :, 0], dtype=np.int64)
        kk = np.arange(par["n"]+1)
        lut = -np.minimum(binom.logcdf(kk, par["n"], par["p0"]),
                          binom.logsf(kk-1, par["n"], par["p0"]))
        z = (y-par["n"]*par["p0"])/np.sqrt(par["n"]*par["p0"]*(1-par["p0"]))
        lr = []
        for q in (par["cusum_p_up"], par["cusum_p_down"]):
            inc = y*np.log(q/par["p0"])+(par["n"]-y)*np.log((1-q)/(1-par["p0"]))
            lr.append(_cusum(inc))
        return np.stack([lut[y], np.abs(_ewma(z, .1))/np.sqrt(.1/1.9), np.maximum(*lr)])
    if task.schema == "poisson_univariate":
        y = np.asarray(x[:, :, 0], dtype=np.int64)
        kk = np.arange(int(y.max())+1)
        lut = -np.minimum(poisson.logcdf(kk, par["mu0"]), poisson.logsf(kk-1, par["mu0"]))
        z = (y-par["mu0"])/np.sqrt(par["mu0"])
        lr = []
        for q in (par["cusum_mu_up"], par["cusum_mu_down"]):
            lr.append(_cusum(y*np.log(q/par["mu0"])-(q-par["mu0"])))
        return np.stack([lut[y], np.abs(_ewma(z, .1))/np.sqrt(.1/1.9), np.maximum(*lr)])
    if task.schema == "continuous_multivariate":
        y = np.asarray(x, dtype=float)
        z = y@model["whitener"]
        t2 = np.sum(z*z, axis=2)
        ew = _ewma(z, .2)
        mewma = np.sum(ew*ew, axis=2)/(.2/1.8)
        centered = y-model["pca_center"]
        projection = centered@model["pca_basis"]
        residual = centered-projection@model["pca_basis"].T
        q = np.sum(residual*residual, axis=2)
        tree = cKDTree(model["reference_white"])
        dist, _ = tree.query(z.reshape(-1, 4), k=5, workers=1)
        knn = dist.mean(axis=1).reshape(y.shape[:2])
        return np.stack([t2, mewma, q, knn])
    y = np.asarray(x, dtype=float)
    expected = par["n"]*model["p0"]
    dev = 2*np.sum(xlogy(y, y/expected), axis=2)
    z = (y[:, :, :3]-expected[:3])@model["whitener"]
    ew = _ewma(z, .2)
    mewma = np.sum(ew*ew, axis=2)/(.2/1.8)
    lr = np.maximum(_cusum(y@model["lr_up"]), _cusum(y@model["lr_down"]))
    return np.stack([dev, mewma, lr])


def run_lengths(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    mask = scores > np.asarray(thresholds)[:, None, None]
    return np.where(mask.any(axis=2), mask.argmax(axis=2)+1, scores.shape[2]+1).astype(np.int16)


def fit_threshold(scores: np.ndarray, horizon: int, target_mean: float) -> float:
    """Use calibration scores only; account for discrete score distributions."""
    low, high = 0., float(np.max(scores))+1.
    for _ in range(42):
        mid = (low+high)/2
        mask = scores > mid
        t = np.where(mask.any(axis=1), mask.argmax(axis=1)+1, horizon)
        if t.mean() < target_mean: low = mid
        else: high = mid
    return high


def model_fingerprint(model: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(model):
        value = np.ascontiguousarray(model[key])
        digest.update(key.encode()); digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()
