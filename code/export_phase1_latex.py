#!/usr/bin/env python3
"""Rebuild Phase I graphics from retained results and export native LaTeX.

This module performs no simulation, calibration, bootstrap or Phase I model
selection. ACF/PACF plotting statistics use the original deterministic formulae.
The two piston ACF envelopes are retained from the original computed vector
figure in figures/latex/revision_phase1_piston_plotbands.json. All other plotted
values are loaded from saved arrays/tables or evaluated from the recorded
observations by the original plotting formulae.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import norm

import revision_phase1 as phase

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
TARGETS = [
    "revision_phase1_piston", "revision_phase1_chronology",
    "revision_phase1_raw_fit_acf", "revision_phase1_raw_validation_acf",
    "revision_phase1_residual_fit_acf", "revision_phase1_residual_validation_acf",
    "phase1_uncertainty", "phase1_cover",
]


def revision_panels():
    data = pd.read_csv(ROOT / "data/metropt_10min.csv", parse_dates=["timestamp"]).set_index("timestamp")
    train = data.loc[(data.index >= "2020-02-01") & (data.index < "2020-02-15")]
    validation = data.loc[(data.index >= "2020-02-15") & (data.index < "2020-03-01")]
    acf = json.loads((ROOT / "results/revision_phase1/acf_pacf.json").read_text())
    for channel in acf:
        acf[channel] = {key: np.asarray(values) for key, values in acf[channel].items()}
    phase.plots(train, validation, acf, FIGURES)


def piston_panel():
    saved = ROOT / "results/revision_phase1"
    summary = json.loads((saved / "piston_summary.json").read_text())
    series = pd.read_csv(saved / "piston_monitoring.csv")
    bands = json.loads((FIGURES / "latex/revision_phase1_piston_plotbands.json").read_text())
    frame = pd.read_csv(ROOT / "data/revision_pistonrings.csv")
    observations = np.asarray(frame.groupby("sample", sort=True).diameter.apply(list).to_list())
    reference = observations[:25]
    means = reference.mean(1)
    residuals = reference - means[:, None]
    mean = summary["mean"]
    sd = summary["pooled_within_sd"]
    lags = np.arange(1, 6)
    _, mean_acf = phase.q_rows(means[None])
    _, variance_acf = phase.q_rows(np.log(reference.var(1, ddof=1))[None])
    pacf = []
    for order in lags:
        windows = np.lib.stride_tricks.sliding_window_view(means, order + 1)
        coefficients = np.linalg.lstsq(np.c_[np.ones(len(windows)), windows[:, -2::-1]],
                                      windows[:, -1], rcond=None)[0]
        pacf.append(coefficients[-1])
    allmeans = series.subgroup_mean.to_numpy()
    allsd = series.subgroup_sd.to_numpy()
    signals = series.signal.to_numpy(dtype=bool)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 9})
    fig = plt.figure(figsize=(9, 8), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1])
    ax = fig.add_subplot(grid[0, :])
    ax.plot(np.arange(1, 26), allmeans[:25], "o-", color="#245c83", ms=3, label="Phase I")
    ax.plot(np.arange(26, 41), allmeans[25:], "o-", color="#b66a2a", ms=3, label="Phase II")
    ax.scatter(np.arange(1, 41)[signals], allmeans[signals], marker="x", s=45,
               color="#a1212b", label="Signal")
    for value in [summary["frozen_LCL"], summary["frozen_UCL"]]:
        ax.axhline(value, color="#a1212b", ls="--", lw=1)
    ax.axhline(mean, color="black", lw=.7)
    ax.axvline(25.5, color="black", ls=":", lw=.8)
    ax.set_ylabel("Mean diameter")
    ax.set_xlabel("Subgroup")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.set_title("(a) Frozen subgroup-mean chart with finite-reference uncertainty", loc="left")
    ax = fig.add_subplot(grid[1, 0])
    ax.fill_between(lags, bands["mean"]["lower"], bands["mean"]["upper"], color="#245c83", alpha=.15)
    ax.bar(lags - .12, mean_acf[0], width=.24, color="#245c83", label="ACF")
    ax.plot(lags + .12, pacf, "o", color="#b66a2a", ms=4, label="Partial ACF")
    ax.axhline(0, color="black", lw=.7)
    ax.set_ylim(-.6, .6)
    ax.set_xticks(lags)
    ax.set_title("(b) Phase I subgroup means", loc="left")
    ax.set_xlabel("Lag in subgroups")
    ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, 1])
    theory = norm.ppf((np.arange(1, 126) - .5) / 125)
    ordered = np.sort((residuals / (sd * np.sqrt(1 - 1 / 5))).ravel())
    ax.scatter(theory, ordered, s=8, color="#245c83")
    ax.plot([-3, 3], [-3, 3], color="black", lw=.8)
    ax.set_xlabel("Normal quantile")
    ax.set_ylabel("Standardized within-group residual")
    ax.set_title("(c) Phase I residual normality", loc="left")
    ax = fig.add_subplot(grid[2, 0])
    ax.fill_between(lags, bands["logvariance"]["lower"], bands["logvariance"]["upper"],
                    color="#245c83", alpha=.15)
    ax.bar(lags, variance_acf[0], width=.45, color="#245c83")
    ax.axhline(0, color="black", lw=.7)
    ax.set_ylim(-.6, .6)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag in subgroups")
    ax.set_title("(d) Phase I log subgroup variances", loc="left")
    ax = fig.add_subplot(grid[2, 1])
    ax.plot(np.arange(1, 41), allsd, "o-", color="#245c83", ms=3)
    ax.axvline(25.5, color="black", ls=":", lw=.8)
    ax.axhline(sd, color="black", lw=.7)
    ax.set_xlabel("Subgroup")
    ax.set_ylabel("Within-subgroup standard deviation")
    ax.set_title("(e) Recorded dispersion", loc="left")
    fig.savefig(FIGURES / "revision_phase1_piston.pdf", bbox_inches="tight")
    plt.close(fig)


def earlier_phase1_panels():
    directory = ROOT / "results/phase1"
    source = pd.read_csv(directory / "summary.csv")
    schemas = ["continuous_univariate", "binomial_univariate", "poisson_univariate",
               "continuous_multivariate", "multinomial_multivariate"]
    labels = ["Continuous, univariate", "Binomial counts", "Poisson counts",
              "Continuous, 4 variables", "Multinomial counts"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "axes.labelsize": 10, "axes.titlesize": 12, "legend.fontsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.6), constrained_layout=True)
    for ax, method, title in zip(axes, ["plugin", "confidence_envelope"],
                                ["(a) Point-estimate limit", "(b) Confidence-envelope limit"]):
        values = np.array([
            [100 * source[(source.schema == schema) & (source.gamma == gamma) &
                          (source.reference_size == size) & (source.method == method)].iloc[0].violation_rate
             for gamma in [100, 300] for size in [50, 200, 1000]]
            for schema in schemas])
        # Explicit vector cells replace the original imshow raster without
        # changing the half-cell coordinates, values, colour scale or labels.
        mesh = ax.pcolormesh(np.arange(7) - .5, np.arange(6) - .5, values,
                             cmap="YlOrBr", vmin=0, vmax=100, shading="flat", rasterized=False,
                             edgecolors="face", linewidth=.1, antialiased=False)
        ax.set_xlim(-.5, 5.5)
        ax.set_ylim(4.5, -.5)
        ax.set_yticks(range(5), labels)
        ax.set_xticks(range(6), ["100 / 50", "100 / 200", "100 / 1000",
                               "300 / 50", "300 / 200", "300 / 1000"], fontsize=9)
        ax.set_xlabel(r"ARL requirement $\gamma$ / Phase-I size $n_0$")
        ax.set_title(title, loc="left", fontsize=11)
        ax.axvline(2.5, color="white", lw=2)
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if value > 60 else "#192c3d")
    colorbar = fig.colorbar(mesh, ax=axes, shrink=.8, pad=.025)
    colorbar.set_label("Reference samples with conditional ARL below requirement (%)")
    if colorbar.solids is not None:
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
        colorbar.solids.set_linewidth(.8)
    fig.savefig(FIGURES / "phase1_uncertainty.pdf", bbox_inches="tight")
    plt.close(fig)

    summary = json.loads((directory / "cover_summary.json").read_text())
    with np.load(directory / "gaussian_cover.npz") as saved:
        x = saved["anchor_offsets"]
        means = saved["rmst"]
        lower = saved["anchor_lcb"] - summary["rmst_transport_penalty"]
    fig, ax = plt.subplots(figsize=(7.4, 4.1), constrained_layout=True)
    ax.axvspan(x.min(), x.max(), color="#dae4ea", alpha=.35, zorder=0)
    for col, (name, color) in enumerate(zip(["Shewhart", "EWMA", "CUSUM"],
                                           ["#17687b", "#cf6a32", "#7564a3"])):
        ax.plot(x, means[:, col], color=color, lw=1.8, label=name + " anchor RMST")
        ax.plot(x, lower[:, col], color=color, lw=1., ls="--")
    ax.axhline(100, color="#222222", ls=":", lw=1.3, label=r"Requirement $\gamma=100$")
    ax.axvline(-summary["reference_mean"], color="#8b293b", lw=1.2, ls="-.",
               label="Realized true mean (outside region)")
    ax.set_xlabel("Null mean relative to the fitted reference mean")
    ax.set_ylabel("Restricted mean / corrected lower bound")
    ax.set_xlim(-.22, .175)
    ax.set_ylim(45, 180)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2, frameon=False, fontsize=9)
    fig.savefig(FIGURES / "phase1_cover.pdf", bbox_inches="tight")
    plt.close(fig)


def build_figures() -> dict[str, Figure]:
    """Capture plot objects, without overwriting any PDF before LaTeX export."""
    figures = {}
    original = Figure.savefig

    def capture(figure, path, *args, **kwargs):
        name = Path(path).stem
        if name not in TARGETS:
            raise ValueError(f"Unexpected export target: {name}")
        if name in figures:
            raise ValueError(f"Duplicate plot target: {name}")
        figures[name] = figure

    Figure.savefig = capture
    try:
        with plt.rc_context({"axes.spines.top": True, "axes.spines.right": True}):
            revision_panels()
            piston_panel()
            earlier_phase1_panels()
    finally:
        Figure.savefig = original
    if set(figures) != set(TARGETS):
        raise ValueError("Incomplete Phase I figure collection")
    return figures


def main():
    from export_statistical_latex import configure_latex, export_figure
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="*", choices=TARGETS, default=TARGETS)
    args = parser.parse_args()
    inputs = ["data/metropt_10min.csv", "data/revision_pistonrings.csv",
              "results/revision_phase1/acf_pacf.json", "results/revision_phase1/piston_summary.json",
              "results/revision_phase1/piston_monitoring.csv", "results/phase1/summary.csv",
              "results/phase1/cover_summary.json", "results/phase1/gaussian_cover.npz",
              "figures/latex/revision_phase1_piston_plotbands.json"]
    before = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    configure_latex()
    figures = build_figures()
    reports = [export_figure(figures[name], name) for name in args.names]
    after = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs}
    assert before == after, "A saved numerical input was modified"
    # The distributed package does not need the session's revision_work tree.
    # Keep the reusable provenance record with the other retained audits.
    manifest_path = ROOT / "audit/phase1_latex_export.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if len(args.names) != len(TARGETS) and manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        merged = {entry["name"]: entry for entry in old["figures"]}
        merged.update({entry["name"]: entry for entry in reports})
        reports = [merged[name] for name in TARGETS if name in merged]
    report = {"figures": reports, "input_sha256": before,
              "simulations_or_bootstraps_rerun": False,
              "piston_band_source": "retained original computed vector-polygon ordinates"}
    manifest_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
