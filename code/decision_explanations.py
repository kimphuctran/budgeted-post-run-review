"""Faithful cost explanations and exact stored-table belief regions.

No policy fitting or policy mutation occurs here.  Exact regions use Fraction
arithmetic on the supplied binary64 constants, with interpolation interpreted
in real arithmetic.  Floating-point replay is audited separately.  In
particular, a region is not a guarantee against model or data-law error.
"""
from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
import json

import numpy as np


def _interp_rows(rows, beliefs):
    """The runtime's uniform-grid interpolation, independently restated."""
    rows = np.asarray(rows)
    beliefs = np.asarray(beliefs)
    pos = np.clip(beliefs, 0., 1.) * (rows.shape[-1] - 1)
    low = np.floor(pos).astype(int)
    high = np.minimum(low + 1, rows.shape[-1] - 1)
    weight = pos - low
    return ((1. - weight) * np.take_along_axis(rows, low[..., None], -1)[..., 0]
            + weight * np.take_along_axis(rows, high[..., None], -1)[..., 0])


def chart_certificate(model, plan, config, n, m, previous, belief):
    """Vectorized exact additive explanation of the *stored Q* comparison.

    Returns selected-minus-competitor comparisons with the sign convention
    alternative cost minus selected cost (positive favors the selected chart).
    The continuation is a stored nodal residual, not a new off-grid Bellman
    solve.  No clipping of negative or tied component margins is performed.
    """
    m, previous, belief = np.broadcast_arrays(np.atleast_1d(m),
                                             np.atleast_1d(previous),
                                             np.atleast_1d(belief))
    m, previous = m.astype(int), previous.astype(int)
    C = len(model['feasible'])
    G = plan['Q'].shape[-1]
    grid = np.linspace(0., 1., G)
    qnodes = plan['Q'][n, m, previous]
    eligible = np.asarray(model['feasible'], bool)
    safeq = np.where(eligible[None, :, None], qnodes, 0.)
    dnodes = (model['cost'][:, 0, None] * (1. - grid)
              + model['cost'][:, 1, None] * grid)
    switch = config.switch_cost * ((previous[:, None] != np.arange(C))
                                  & (previous[:, None] != C))
    fnodes = safeq - dnodes[None, :, :] - switch[:, :, None]
    beliefs = np.broadcast_to(belief[:, None], safeq.shape[:-1])
    q = _interp_rows(safeq, beliefs)
    detection = _interp_rows(np.broadcast_to(dnodes, safeq.shape), beliefs)
    future = _interp_rows(fnodes, beliefs)
    q = np.where(eligible[None, :], q, np.inf)
    selected = q.argmin(axis=1)
    index = np.arange(len(selected))
    q0 = q[index, selected][:, None]
    margin = q - q0
    detection_margin = detection - detection[index, selected][:, None]
    switch_margin = switch - switch[index, selected][:, None]
    future_margin = future - future[index, selected][:, None]
    reconstructed = detection_margin + switch_margin + future_margin
    residual = np.where(eligible[None, :], margin - reconstructed, 0.)
    alternatives = eligible[None, :] & (np.arange(C)[None, :] != selected[:, None])
    masked_margin = np.where(alternatives, margin, np.inf)
    runner_up = masked_margin.argmin(axis=1)
    min_margin = masked_margin[index, runner_up]
    return dict(selected=selected, q=q, detection=detection, switch=switch,
                future=future, margin=margin, detection_margin=detection_margin,
                switch_margin=switch_margin, future_margin=future_margin,
                residual=residual, alternatives=alternatives,
                runner_up=runner_up, min_margin=min_margin)


def query_certificate(model, plan, config, n, m, chart, outcome, belief,
                      normalizer='outcome', tolerance=1e-12):
    """Decompose the actual successor-value comparison into G - Omega - cq.

    normalizer='outcome' matches expanded_kernel.cpp.  'joint' matches
    rl.query_advantage. Their stored denominators can differ by roundoff.
    The weights and raw G/Omega are retained, including tiny sign violations.
    Structural no-review states are tagged, not given fictitious finite value.
    """
    if normalizer not in ('outcome', 'joint'):
        raise ValueError(normalizer)
    m, chart, outcome, belief = np.broadcast_arrays(np.atleast_1d(m),
        np.atleast_1d(chart), np.atleast_1d(outcome), np.atleast_1d(belief))
    m, chart, outcome = m.astype(int), chart.astype(int), outcome.astype(int)
    active = (m > 0) & (n > 1)
    out = {key: np.full(belief.shape, np.nan) for key in
           ['information_gain', 'token_opportunity', 'charge', 'advantage',
            'reconstructed', 'residual', 'no_review', 'review_value',
            'weight_sum', 'normalizer_defect', 'automatic_next_belief']}
    out['active'] = active
    out['request'] = np.zeros(belief.shape, bool)
    if not active.any():
        return out
    b, c, o, mb = belief[active], chart[active], outcome[active], m[active]
    marginal = model['O'][c, o]
    po = marginal[:, 0] * (1. - b) + marginal[:, 1] * b
    auto = marginal[:, 1] * b / po
    k = model['K'][c, o]
    joint = k[:, :, 0] * (1. - b[:, None]) + k[:, :, 1] * b[:, None]
    joint_sum = joint.sum(axis=1)
    denominator = po if normalizer == 'outcome' else joint_sum
    weights = joint / denominator[:, None]
    post = np.divide(k[:, :, 1] * b[:, None], joint,
                     out=np.broadcast_to(auto[:, None], joint.shape).copy(), where=joint > 0.)
    predict = lambda p: (1. - config.stay) + (2. * config.stay - 1.) * p
    bo, by = predict(auto), predict(post)
    no = _interp_rows(plan['V'][n - 1, mb, c], bo)
    same = _interp_rows(plan['V'][n - 1, mb[:, None], c[:, None]], by)
    spent = _interp_rows(plan['V'][n - 1, mb[:, None] - 1, c[:, None]], by)
    information = no - (weights * same).sum(axis=1)
    opportunity = (weights * (spent - same)).sum(axis=1)
    if normalizer == 'outcome':
        # Preserve the C++ sequential accumulation order for the direct value.
        yes = np.full(len(b), config.review_cost)
        for y in range(weights.shape[1]):
            yes += weights[:, y] * spent[:, y]
        advantage = no - yes
    else:
        yes = config.review_cost + (weights * spent).sum(axis=1)
        advantage = no - config.review_cost - (weights * spent).sum(axis=1)
    reconstructed = information - opportunity - config.review_cost
    for key, value in [('information_gain', information),
                       ('token_opportunity', opportunity),
                       ('charge', np.full(len(b), config.review_cost)),
                       ('advantage', advantage), ('reconstructed', reconstructed),
                       ('residual', advantage - reconstructed), ('no_review', no),
                       ('review_value', yes), ('weight_sum', weights.sum(axis=1)),
                       ('normalizer_defect', joint_sum - po),
                       ('automatic_next_belief', bo)]:
        out[key][active] = value
    out['request'][active] = advantage > tolerance
    return out


def _F(value):
    return value if isinstance(value, Fraction) else Fraction(float(value))


def _interp_exact(nodes, b):
    G = len(nodes)
    if b <= 0:
        return nodes[0]
    if b >= 1:
        return nodes[-1]
    pos = b * (G - 1)
    low = pos.numerator // pos.denominator
    weight = pos - low
    return (1 - weight) * nodes[low] + weight * nodes[low + 1]


def _merge_atoms(breakpoints, label_at):
    """Label every point and open interval, then merge connected same labels."""
    atoms = []
    for i, left in enumerate(breakpoints):
        atoms.append(dict(left=left, right=left, left_closed=True,
                          right_closed=True, decision=int(label_at(left))))
        if i + 1 < len(breakpoints):
            right = breakpoints[i + 1]
            atoms.append(dict(left=left, right=right, left_closed=False,
                              right_closed=False,
                              decision=int(label_at((left + right) / 2))))
    merged = []
    for atom in atoms:
        if (merged and merged[-1]['decision'] == atom['decision']
                and merged[-1]['right'] == atom['left']
                and (merged[-1]['right_closed'] or atom['left_closed'])):
            merged[-1]['right'] = atom['right']
            merged[-1]['right_closed'] = atom['right_closed']
        else:
            merged.append(dict(atom))
    return merged


def chart_regions(model, plan, n, m, previous):
    """All exact regions for smallest-index argmin of stored interpolated Q."""
    eligible = [int(c) for c in np.flatnonzero(model['feasible'])]
    G = plan['Q'].shape[-1]
    nodes = {c: [_F(x) for x in plan['Q'][n, m, previous, c]] for c in eligible}
    knots = [Fraction(g, G - 1) for g in range(G)]
    points = set(knots)
    for g in range(G - 1):
        for ci, c in enumerate(eligible):
            for j in eligible[ci + 1:]:
                d0, d1 = nodes[c][g] - nodes[j][g], nodes[c][g + 1] - nodes[j][g + 1]
                if d0 != d1:
                    f = -d0 / (d1 - d0)
                    if 0 < f < 1:
                        points.add((g + f) / (G - 1))
    def label(b):
        return min(eligible, key=lambda c: (_interp_exact(nodes[c], b), c))
    return _merge_atoms(sorted(points), label)


def _posterior_preimages(k0, k1, a, v, G):
    points = []
    for g in range(G):
        h = Fraction(g, G - 1) - a
        den = v * k1 - h * (k1 - k0)
        if den:
            b = h * k0 / den
            if 0 < b < 1:
                points.append(b)
    return points


def _weighted_affine(nodes, k0, k1, a, v, midpoint):
    """Coefficients of d(b) V(a + v b k1/d(b)) on one region."""
    den = k0 + midpoint * (k1 - k0)
    if den == 0:
        return Fraction(0), Fraction(0)
    r = a + v * midpoint * k1 / den
    G = len(nodes)
    g = min(max((r * (G - 1)).numerator // (r * (G - 1)).denominator, 0), G - 2)
    slope = (nodes[g + 1] - nodes[g]) * (G - 1)
    base = nodes[g] + slope * (a - Fraction(g, G - 1))
    return base * k0, base * (k1 - k0) + slope * v * k1


def query_regions(model, plan, config, n, m, chart, outcome, tolerance=1e-12):
    """Exact regions of the C++ outcome-normalized query comparison.

    Stored constants are treated as exact rationals.  This certifies the
    corresponding real-arithmetic function, not every floating operation.
    Multiplication by the positive outcome probability yields a piecewise
    affine function, even when stored K and O have a small consistency defect.
    """
    if n <= 1 or m <= 0:
        return [dict(left=Fraction(0), right=Fraction(1), left_closed=True,
                     right_closed=True, decision=0)]
    G = plan['V'].shape[-1]
    same = [_F(x) for x in plan['V'][n - 1, m, chart]]
    spent = [_F(x) for x in plan['V'][n - 1, m - 1, chart]]
    stay = _F(config.stay)
    a, v = 1 - stay, 2 * stay - 1
    ko = tuple(_F(x) for x in model['O'][chart, outcome])
    ky = [tuple(_F(x) for x in pair) for pair in model['K'][chart, outcome]]
    if min(ko) <= 0:
        raise ValueError('Strictly positive outcome likelihood required for this certificate')
    points = {Fraction(0), Fraction(1)}
    for pair in [ko] + ky:
        points.update(_posterior_preimages(*pair, a, v, G))
    knots = sorted(points)
    pieces = []
    charge = _F(config.review_cost) + _F(tolerance)
    for left, right in zip(knots[:-1], knots[1:]):
        mid = (left + right) / 2
        intercept, slope = _weighted_affine(same, *ko, a, v, mid)
        for pair in ky:
            ui, us = _weighted_affine(spent, *pair, a, v, mid)
            intercept -= ui
            slope -= us
        intercept -= charge * ko[0]
        slope -= charge * (ko[1] - ko[0])
        pieces.append((intercept, slope))
        if slope:
            root = -intercept / slope
            if left < root < right:
                points.add(root)
    def label(b):
        i = min(max(bisect_right(knots, b) - 1, 0), len(pieces) - 1)
        u, s = pieces[i]
        return int(u + s * b > 0)
    return _merge_atoms(sorted(points), label)


def containing_region(regions, belief):
    b = _F(belief)
    for region in regions:
        left, right = region['left'], region['right']
        if ((b > left or (b == left and region['left_closed']))
                and (b < right or (b == right and region['right_closed']))):
            distances = []
            if left > 0 or not region['left_closed']:
                distances.append(b - left)
            if right < 1 or not region['right_closed']:
                distances.append(right - b)
            radius = min(distances) if distances else Fraction(1)
            return dict(region, radius=radius, prior=b,
                        entire_domain=(left == 0 and right == 1
                                       and region['left_closed'] and region['right_closed']))
    raise AssertionError('Exact region partition does not contain supplied belief')


def region_label(regions, belief):
    return containing_region(regions, belief)['decision']


def serialize_regions(regions):
    def encode(value):
        if isinstance(value, Fraction):
            return {'value': float(value), 'numerator': str(value.numerator),
                    'denominator': str(value.denominator)}
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        return value
    return encode(regions)
