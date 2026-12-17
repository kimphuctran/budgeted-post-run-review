"""Prespecified finite-sample null-certificate stress study.

This study uses geometric stopping times with exactly known in-control means.
It tests certificate validity and retention, not changed-process detection or a
claim that geometric charts represent all conventional SPC charts. A separate
two-rule Bernoulli counterexample tests the limit of within-run switching.
Only numpy/scipy and the Python standard library are needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "certificate_study"


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cp_interval(events, trials, alpha=0.05):
    """Exact two-sided Clopper-Pearson interval for independent replicates."""
    lo = 0.0 if events == 0 else float(beta.ppf(alpha / 2, events, trials - events + 1))
    hi = 1.0 if events == trials else float(beta.ppf(1 - alpha / 2, events + 1, trials - events))
    return [lo, hi]


def truncated_geometric_mean(arl, horizon):
    """Sum_{t=1}^H Pr(T>=t) for T~Geom(1/arl), supported on 1,2,... ."""
    arl = np.asarray(arl, dtype=float)
    return arl * (-np.expm1(horizon * np.log1p(-1.0 / arl)))


def protocol(repeats):
    return {
        "study": "exact_null_certificate_stress_v1",
        "frozen_before_simulation": True,
        "seed_entropy": [20261030, 913],
        "repetitions_per_cell": repeats,
        "family_delta": 0.05,
        "geometric_support": "positive integers starting at 1",
        "primary": {
            "gamma": [100, 300, 1000],
            "portfolio_sizes": [8, 32, 128],
            "certification_sizes": [512, 2048, 8192],
            "arl_ratio_cycle": [0.8, 1.0, 1.2, 1.5, 2.0],
        },
        "edge_portfolios": {
            "gamma": [100],
            "portfolio_sizes": [32],
            "certification_sizes": [512, 2048, 8192],
            "modes": {"boundary_only": [1.0], "unsafe_only": [0.8]},
        },
        "horizon": "H0=4*gamma",
        "certificate": "max(1, mean(min(T,H0))-(H0-1)*sqrt(log(J/delta)/(2*M)))",
        "eligible": "lower_certificate >= gamma",
        "unsafe": "exact, untruncated ARL < gamma",
        "coverage": ["all lower certificates <= exact ARLs", "all lower certificates <= exact truncated means"],
        "dependence": "Candidates independent; replications independent within each cell. Portfolio and sample-size prefixes share random draws across cells with the same gamma/mode. No pooled binomial interval treats cells as independent.",
        "frozen_rules": "Geometric alarm probabilities are fixed analytically before certification. There is no data-dependent calibration or threshold retuning.",
        "adaptive_selection": {
            "runs_per_certification_replicate": 24,
            "selection": "survivors[(floor(previous_T/max(1,gamma//4))+3*k) modulo number_of_survivors], previous_T initially 0",
            "fresh_null": "Each selected chart receives a fresh independent geometric stopping time with its exact ARL.",
            "empty_set": "No monitoring run is launched; results are missing, not assigned an ARL of zero.",
        },
        "counterexample": {
            "independent_campaigns": 100000,
            "runs_per_campaign": 24,
            "B": "independent Bernoulli(1/2) at each new run",
            "A": "2 if B=0, otherwise 198",
            "B_rule": "198 if B=0, otherwise 2",
            "within_run": "Observe B at time 1; select the rule that stops at time 2.",
            "between_run": "First rule A; subsequently select rule B if the previous run's B=1, else A. Hold the selection fixed during the current run.",
            "scope": "Abstract stopping rules, not a claim about switching geometric or conventional control charts.",
        },
        "intervals": "Clopper-Pearson two-sided 95% intervals for per-cell binary failure/empty-set events across independent repetitions; mean retention uses replication-level mean and MC standard error.",
    }


def adaptive_replay(eligible, true_arl, gamma, rng, horizon=24):
    if not len(eligible):
        return None
    previous = 0
    exact_means = []
    observed = []
    unsafe = False
    for k in range(horizon):
        pos = ((previous // max(1, gamma // 4)) + 3 * k) % len(eligible)
        c = int(eligible[pos])
        mu = float(true_arl[c])
        t = int(rng.geometric(1.0 / mu))
        exact_means.append(mu)
        observed.append(t)
        unsafe |= mu < gamma
        previous = t
    return {
        "exact_selected_mean_arl": float(np.mean(exact_means)),
        "observed_run_length_mean": float(np.mean(observed)),
        "minimum_selected_arl": float(np.min(exact_means)),
        "selected_unsafe": int(unsafe),
    }


def run_grid(spec, output):
    repetitions = spec["repetitions_per_cell"]
    delta = spec["family_delta"]
    ns = spec["primary"]["certification_sizes"]
    records = []
    retention_records = []
    mode_specs = [("mixed", spec["primary"]["arl_ratio_cycle"], spec["primary"]["gamma"], spec["primary"]["portfolio_sizes"])]
    mode_specs += [(mode, ratios, [100], [32]) for mode, ratios in spec["edge_portfolios"]["modes"].items()]
    t0 = time.time()
    random_variates = 0
    for mode_index, (mode, cycle, gammas, js) in enumerate(mode_specs):
        for gamma in gammas:
            rng = np.random.default_rng(np.random.SeedSequence(spec["seed_entropy"] + [mode_index, gamma, 0]))
            replay_rngs = {(j, n): np.random.default_rng(np.random.SeedSequence(spec["seed_entropy"] + [mode_index, gamma, j, n, 1])) for j in js for n in ns}
            jmax = max(js)
            nmax = max(ns)
            horizon = 4 * gamma
            ratios = np.resize(np.asarray(cycle, dtype=float), jmax)
            true_arl = gamma * ratios
            exact_trunc = truncated_geometric_mean(true_arl, horizon)
            for first in range(0, repetitions, 4):
                batch = min(4, repetitions - first)
                samples = rng.geometric(1.0 / true_arl[None, :, None], size=(batch, jmax, nmax))
                random_variates += samples.size
                np.minimum(samples, horizon, out=samples)
                for n in ns:
                    means = samples[:, :, :n].mean(axis=2)
                    for j in js:
                        penalty = (horizon - 1) * math.sqrt(math.log(j / delta) / (2 * n))
                        lowers = np.maximum(1.0, means[:, :j] - penalty)
                        for b in range(batch):
                            lower = lowers[b]
                            retained = lower >= gamma
                            eligible = np.flatnonzero(retained)
                            unsafe_retained = retained & (true_arl[:j] < gamma)
                            replay = adaptive_replay(eligible, true_arl, gamma, replay_rngs[(j, n)], spec["adaptive_selection"]["runs_per_certification_replicate"])
                            rec = {
                                "mode": mode, "gamma": gamma, "portfolio_size": j, "certification_size": n,
                                "replicate": first + b, "horizon": horizon,
                                "penalty": penalty, "arl_family_coverage": int(np.all(lower <= true_arl[:j])),
                                "truncated_mean_family_coverage": int(np.all(lower <= exact_trunc[:j])),
                                "unsafe_eligible_family": int(np.any(unsafe_retained)),
                                "unsafe_eligible_count": int(np.sum(unsafe_retained)),
                                "retained_count": int(np.sum(retained)), "empty_set": int(not np.any(retained)),
                                "minimum_retained_arl": float(np.min(true_arl[:j][retained])) if len(eligible) else None,
                                "exact_selected_mean_arl": replay["exact_selected_mean_arl"] if replay else None,
                                "observed_run_length_mean": replay["observed_run_length_mean"] if replay else None,
                                "minimum_selected_arl": replay["minimum_selected_arl"] if replay else None,
                                "selected_unsafe": replay["selected_unsafe"] if replay else None,
                            }
                            records.append(rec)
                            for ratio in np.unique(ratios[:j]):
                                mask = ratios[:j] == ratio
                                retention_records.append({
                                    "mode": mode, "gamma": gamma, "portfolio_size": j, "certification_size": n,
                                    "replicate": first + b, "arl_ratio": float(ratio),
                                    "candidates_per_replicate": int(mask.sum()),
                                    "retained_count": int(np.sum(retained & mask)),
                                    "retention_fraction": float(np.mean(retained[mask])),
                                    "exact_truncated_mean_ratio": float(exact_trunc[np.flatnonzero(mask)[0]] / gamma),
                                })
                del samples
            print(f"certificate block complete: mode={mode}, gamma={gamma}, elapsed={time.time()-t0:.1f}s", flush=True)
    write_csv(output / "replicate_results.csv", records)
    write_csv(output / "retention_replicates.csv", retention_records)
    cells = []
    for mode, _, gammas, js in mode_specs:
        for gamma in gammas:
            for j in js:
                for n in ns:
                    subset = [r for r in records if (r["mode"], r["gamma"], r["portfolio_size"], r["certification_size"]) == (mode, gamma, j, n)]
                    result = {"mode": mode, "gamma": gamma, "portfolio_size": j, "certification_size": n, "repetitions": repetitions}
                    event_defs = {
                        "arl_family_failure": [1-r["arl_family_coverage"] for r in subset],
                        "truncated_mean_family_failure": [1-r["truncated_mean_family_coverage"] for r in subset],
                        "unsafe_eligible_family": [r["unsafe_eligible_family"] for r in subset],
                        "empty_set": [r["empty_set"] for r in subset],
                    }
                    for name, values in event_defs.items():
                        events = int(sum(values))
                        lo, hi = cp_interval(events, repetitions)
                        result[name + "_count"] = events
                        result[name + "_rate"] = events / repetitions
                        result[name + "_cp95_low"] = lo
                        result[name + "_cp95_high"] = hi
                    counts = np.asarray([r["retained_count"] for r in subset], dtype=float)
                    result["mean_retained_count"] = float(counts.mean())
                    result["retained_count_mcse"] = float(counts.std(ddof=1)/math.sqrt(repetitions))
                    deployed = [r for r in subset if r["exact_selected_mean_arl"] is not None]
                    result["deployed_repetitions"] = len(deployed)
                    result["adaptive_runs"] = len(deployed) * spec["adaptive_selection"]["runs_per_certification_replicate"]
                    result["adaptive_unsafe_campaigns"] = sum(r["selected_unsafe"] for r in deployed)
                    for field in ("exact_selected_mean_arl", "observed_run_length_mean", "minimum_retained_arl", "minimum_selected_arl"):
                        vals = np.asarray([r[field] for r in deployed], dtype=float)
                        result[field] = float(vals.mean()) if len(vals) else None
                    observed = np.asarray([r["observed_run_length_mean"] for r in deployed], dtype=float)
                    result["observed_run_length_mcse"] = float(observed.std(ddof=1)/math.sqrt(len(observed))) if len(observed)>1 else None
                    cells.append(result)
    write_csv(output / "cell_summary.csv", cells)
    retention = []
    for cell in cells:
        key = tuple(cell[x] for x in ("mode", "gamma", "portfolio_size", "certification_size"))
        subset = [r for r in retention_records if tuple(r[x] for x in ("mode", "gamma", "portfolio_size", "certification_size")) == key]
        for ratio in sorted(set(r["arl_ratio"] for r in subset)):
            group = [r for r in subset if r["arl_ratio"] == ratio]
            values = np.asarray([r["retention_fraction"] for r in group])
            retention.append({
                "mode": key[0], "gamma": key[1], "portfolio_size": key[2], "certification_size": key[3],
                "arl_ratio": ratio, "candidates_per_replicate": group[0]["candidates_per_replicate"],
                "exact_truncated_mean_ratio": group[0]["exact_truncated_mean_ratio"],
                "mean_retention_fraction": float(values.mean()),
                "retention_fraction_mcse": float(values.std(ddof=1)/math.sqrt(repetitions)),
            })
    write_csv(output / "retention_summary.csv", retention)
    return cells, retention, random_variates


def counterexample(spec, output):
    conf = spec["counterexample"]
    campaigns = conf["independent_campaigns"]
    runs = conf["runs_per_campaign"]
    rng = np.random.default_rng(np.random.SeedSequence(spec["seed_entropy"] + [999]))
    b = rng.integers(0, 2, size=(campaigns, runs), dtype=np.int8)
    choose_b = np.zeros_like(b)
    choose_b[:, 1:] = b[:, :-1]
    long_a = b
    long_b = 1 - b
    long_adaptive = np.where(choose_b, long_b, long_a)
    rows = []
    for name, indicator, exact in (("fixed_A", long_a, 100.0), ("fixed_B", long_b, 100.0), ("between_run_adaptive", long_adaptive, 100.0)):
        # Across time the adaptive long-event indicators share B variables.
        # Use per-time independent campaigns for CP intervals, and campaign
        # means for the overall standard error; never assume all runs IID.
        lengths = 2 + 196 * indicator.astype(np.int16)
        campaign_means = lengths.mean(axis=1)
        row = {
            "policy": name, "exact_arl": exact, "empirical_mean": float(campaign_means.mean()),
            "campaign_mean_mcse": float(campaign_means.std(ddof=1)/math.sqrt(campaigns)),
            "independent_campaigns": campaigns, "runs_per_campaign": runs,
            "minimum_time_specific_mean": float(lengths.mean(axis=0).min()),
            "maximum_time_specific_mean": float(lengths.mean(axis=0).max()),
        }
        rows.append(row)
    # Evaluate the current-B-dependent selector on the same simulated paths.
    # The exact theorem predicts 2, but the reported simulated value below is
    # calculated from the two realised rule outcomes rather than inserted.
    within_lengths = np.where(b == 0, 2 + 196 * long_a.astype(np.int16), 2 + 196 * long_b.astype(np.int16))
    within_means = within_lengths.mean(axis=1)
    assert np.all(within_lengths == 2)
    rows.append({"policy": "within_run_switch", "exact_arl": 2.0, "empirical_mean": float(within_means.mean()), "campaign_mean_mcse": float(within_means.std(ddof=1)/math.sqrt(campaigns)), "independent_campaigns": campaigns, "runs_per_campaign": runs, "minimum_time_specific_mean": float(within_lengths.mean(axis=0).min()), "maximum_time_specific_mean": float(within_lengths.mean(axis=0).max())})
    time_rows = []
    for k in range(runs):
        count = int(long_adaptive[:, k].sum())
        lo, hi = cp_interval(count, campaigns)
        time_rows.append({"run": k + 1, "long_events": count, "campaigns": campaigns, "mean": 2 + 196*count/campaigns, "pointwise_cp95_arl_low": 2 + 196*lo, "pointwise_cp95_arl_high": 2 + 196*hi, "exact_conditional_arl": 100.0})
    write_csv(output / "switching_counterexample.csv", rows)
    write_csv(output / "switching_counterexample_by_run.csv", time_rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repetitions", type=int, default=500)
    args = parser.parse_args()
    if args.repetitions < 2:
        raise ValueError("At least two independent repetitions are required")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = protocol(args.repetitions)
    protocol_hash = canonical_hash(spec)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        if canonical_hash(existing) != protocol_hash:
            raise RuntimeError("Refusing to change a frozen protocol in place; use a separate output directory")
    else:
        # This write occurs before any simulation RNG is instantiated.
        with protocol_path.open("x") as stream:
            json.dump(spec, stream, indent=2, sort_keys=True)
            stream.write("\n")
    dump_json(out / "protocol_frozen.json", {"protocol_sha256": protocol_hash, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "stage": "protocol saved before any simulation draw"})
    print("frozen protocol sha256=" + protocol_hash, flush=True)
    start = time.time()
    cells, retention, draws = run_grid(spec, out)
    switches = counterexample(spec, out)
    primary = [r for r in cells if r["mode"] == "mixed"]
    summary = {
        "protocol_sha256": protocol_hash,
        "primary_cells": len(primary), "edge_cells": len(cells)-len(primary),
        "repetitions_per_cell": args.repetitions,
        "total_cell_replicates": len(cells)*args.repetitions,
        "number_of_generated_certification_geometric_variates": draws,
        "elapsed_seconds": time.time()-start,
        "max_cell_arl_family_failure_rate": max(r["arl_family_failure_rate"] for r in cells),
        "max_cell_truncated_mean_family_failure_rate": max(r["truncated_mean_family_failure_rate"] for r in cells),
        "max_cell_unsafe_eligible_family_rate": max(r["unsafe_eligible_family_rate"] for r in cells),
        "zero_event_cp95_upper_per_cell": cp_interval(0,args.repetitions)[1],
        "primary_mean_retained_count_range": [min(r["mean_retained_count"] for r in primary),max(r["mean_retained_count"] for r in primary)],
        "primary_empty_set_count": sum(r["empty_set_count"] for r in primary),
        "edge_empty_set_counts": {mode: sum(r["empty_set_count"] for r in cells if r["mode"] == mode) for mode in ("boundary_only", "unsafe_only")},
        "adaptive_unsafe_campaigns": sum(r["adaptive_unsafe_campaigns"] for r in cells),
        "adaptive_runs": sum(r["adaptive_runs"] for r in cells),
        "switching_counterexample": switches,
        "scope": "Known null-law certificate validation. Family rates are descriptive per cell with independent replicate intervals; no pooled binomial inference across nested cells. Fresh-run adaptive simulations support, but do not prove, the analytic conditional theorem. No robustness to an unknown industrial null or OOC detection superiority is established.",
    }
    dump_json(out / "summary.json", summary)
    methods = (
        "Exact-null certification study\n\n"
        f"Protocol SHA256: {protocol_hash}\n"
        f"Primary design: 27 cells; gamma in 100, 300, 1000; J in 8, 32, 128; M in 512, 2048, 8192; {args.repetitions} independent repetitions per cell.\n"
        "Each candidate is a geometric stopping rule with known mean from a repeating 0.8, 1.0, 1.2, 1.5, 2.0 times gamma cycle. Rules are fixed before certification. The truncation horizon is 4*gamma, and the exact truncated expectation is mu*[1-(1-1/mu)^H].\n"
        "The lower certificate is exactly the manuscript's Hoeffding certificate with delta/J allocation and family delta 0.05. A candidate at exactly gamma is valid but will typically be rejected because finite-sample uncertainty and truncation require slack.\n"
        "Six prespecified edge cells use boundary-only and unsafe-only portfolios at gamma=100, J=32, each with all three sample sizes. These explicitly test an empty admissible set.\n"
        "Portfolio/sample prefixes are nested to reduce computation; gamma/mode blocks use separate random streams. Replicates within each cell are independent, but cells need not be. Binary-event intervals are exact pointwise 95% Clopper-Pearson intervals over replicates within a cell. Retention MCSEs use replication-level retention fractions.\n"
        "Each nonempty certification result is followed by 24 fresh independent null runs. A history-dependent policy chooses a survivor from a deterministic index of the prior alarm time and run index. We report both sampled run lengths and their exactly known selected conditional means. Empty-set outcomes launch no run.\n"
        "The switching counterexample separately simulates the abstract two-rule Bernoulli construction in the manuscript. Each fixed rule has mean 100; using a fresh independent run and a previous-run-based selection retains conditional mean 100. Selecting after observing the current run's first Bernoulli value gives stopping time 2 exactly. It is not an example involving geometric charts.\n"
        "The code performs no null fitting, threshold search, or alternative-distribution comparison, and does not establish industrial model validity.\n"
    )
    (out / "METHODS.txt").write_text(methods)
    files = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size_bytes": p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    dump_json(out / "manifest.json", {"protocol_sha256": protocol_hash, "files": files})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
