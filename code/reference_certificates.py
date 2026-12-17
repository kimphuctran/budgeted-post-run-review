"""Reference-sample uncertainty certificates for explicitly specified null families.

These functions do not infer a valid process family from data.  They implement
the finite-cover lower bound and elementary exact-family envelope examples in
the manuscript. Original chart/policy code is not changed.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom, chi2, norm, poisson, t


def cover_lower_bounds(means, replications, horizon, delta_mc, epsilon):
    """Simultaneous RMST lower bounds; rows=anchors, columns=frozen charts."""
    a = np.asarray(means, dtype=float)
    ns = np.broadcast_to(np.asarray(replications, dtype=float), (a.shape[0],))
    if a.ndim != 2 or not np.all(np.isfinite(a)) or np.any(ns < 1):
        raise ValueError("Finite anchor-by-chart means and positive sample sizes required")
    if horizon < 2 or not 0 < delta_mc < 1 or not 0 <= epsilon <= 1:
        raise ValueError("Invalid certificate parameters")
    penalty = (horizon - 1) * np.sqrt(np.log(a.size / delta_mc) / (2 * ns))
    entries = a - penalty[:, None]
    uniform = np.maximum(1., entries.min(axis=0) - (horizon - 1) * epsilon)
    return entries, uniform


def gaussian_mean_cover_radius(half_width, anchors, horizon):
    """Exact TV covering radius for an equispaced normal-mean interval, sigma=1."""
    if half_width < 0 or anchors < 2 or horizon < 1:
        raise ValueError("Invalid Gaussian cover")
    nearest_mean_distance = half_width / (anchors - 1)
    return float(2 * norm.cdf(np.sqrt(horizon) * nearest_mean_distance / 2) - 1)


def binomial_upper(successes, trials, delta):
    s = np.asarray(successes)
    if np.any(s < 0) or np.any(s > trials) or not 0 < delta < 1:
        raise ValueError("Invalid binomial confidence inputs")
    out = beta.ppf(1 - delta, s + 1, trials - s)
    return np.where(s == trials, 1., out)


def poisson_upper(total_count, reference_size, delta):
    return chi2.isf(delta, 2 * (np.asarray(total_count) + 1)) / (2 * reference_size)


def upper_count_limit(kind, parameter, alarm_probability, subgroup=None):
    """Alarm at count >= k. k exceeds support if no positive-size alarm is valid."""
    if kind == "binomial":
        return (binom.isf(alarm_probability, subgroup, parameter) + 1).astype(int)
    if kind == "poisson":
        return (poisson.isf(alarm_probability, parameter) + 1).astype(int)
    raise ValueError(kind)


def gaussian_uv_envelope(reference_size, gamma, delta_ref=.05):
    """Unknown mean AND variance, simultaneous t / upper-sigma confidence region."""
    df = reference_size - 1
    a = t.isf(delta_ref / 4, df) / np.sqrt(reference_size)
    b = np.sqrt(df / chi2.ppf(delta_ref / 2, df))
    f = lambda h: norm.sf((h - a) / b) + norm.sf((h + a) / b) - 1 / gamma
    h = brentq(f, a, a + 20 * b, xtol=1e-13)
    return float(h), float(a), float(b)
