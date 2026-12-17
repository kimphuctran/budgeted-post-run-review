"""Phase I model checks for the unchanged MetroPT-3 calendar split.

The diagnostics do not assert that unlabelled observations are fault free.
Gaussian AR model checks use simulation with refitting. Trend and stability
checks use fixed-length moving blocks wholly contained in observed segments.
All p-values use (1 + exceedances)/(B + 1); no test p-value is rounded to zero.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
            "Oil_temperature", "Motor_current"]
DISPLAY = ["TP2", "TP3", "H1", "DV pressure", "Reservoirs",
           "Oil temperature", "Motor current"]
SEED = 202611180291
MAX_AR = 12
MAX_LAG = 24
BLOCKS = [6, 24, 72]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
        default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def segments(frame):
    times = frame.index
    starts = np.r_[0, np.flatnonzero(np.diff(times.values).astype("timedelta64[s]").astype(int) != 600) + 1]
    ends = np.r_[starts[1:], len(frame)]
    return [np.arange(a, b) for a, b in zip(starts, ends)]


def design(values, groups, order, warm=MAX_AR):
    xs, ys = [], []
    for ids in groups:
        v = values[ids]
        if len(v) <= warm:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(v, warm + 1)
        ys.append(windows[:, -1])
        xs.append(np.column_stack([np.ones(len(windows)), windows[:, -2::-1][:, :order]]))
    return np.concatenate(xs), np.concatenate(ys)


def fit_order(values, groups, order):
    x, y = design(values, groups, order, warm=max(MAX_AR, order))
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    r = y - x @ coef
    sigma = np.sqrt(np.mean(r ** 2))
    bic = len(y) * np.log(np.mean(r ** 2)) + (order + 1) * np.log(len(y))
    radius = max(np.abs(np.roots(np.r_[1., -coef[1:]]))) if order else 0.
    return {"order": order, "coefficients": coef, "sigma": sigma,
            "bic": bic, "root_radius": radius, "n_fit": len(y)}


def select_ar(values, groups):
    candidates = [fit_order(values, groups, p) for p in range(MAX_AR + 1)]
    admissible = [c for c in candidates if c["root_radius"] < 1.]
    return min(admissible, key=lambda c: (c["bic"], c["order"])), candidates


def residuals(values, groups, model):
    p = model["order"]
    result, target_groups = [], []
    offset = 0
    for ids in groups:
        v = values[ids]
        if len(v) <= p:
            continue
        w = np.lib.stride_tricks.sliding_window_view(v, p + 1)
        x = np.column_stack([np.ones(len(w)), w[:, -2::-1]]) if p else np.ones((len(v), 1))
        r = w[:, -1] - x @ model["coefficients"]
        result.append(r)
        target_groups.append(np.arange(offset, offset + len(r)))
        offset += len(r)
    return np.concatenate(result), target_groups


def acf_segments(values, groups, max_lag=MAX_LAG):
    centered = values - values.mean()
    ss = np.dot(centered, centered)
    acf, pairs = [], []
    for lag in range(1, max_lag + 1):
        num = sum(np.dot(centered[g[lag:]], centered[g[:-lag]]) for g in groups if len(g) > lag)
        count = sum(max(0, len(g) - lag) for g in groups)
        acf.append(num / ss)
        pairs.append(count)
    return np.asarray(acf), np.asarray(pairs)


def pacf_segments(values, groups, max_lag=MAX_LAG):
    # Each coefficient is an OLS partial autocorrelation based only on complete
    # lag vectors within an uninterrupted ten-minute segment.
    return np.asarray([fit_order(values, groups, p)["coefficients"][-1]
                       for p in range(1, max_lag + 1)])


def portmanteau(values, groups, max_lag=MAX_LAG):
    acf, pairs = acf_segments(values, groups, max_lag)
    n = len(values)
    q = n * (n + 2) * np.sum(acf ** 2 / pairs)
    return float(q), acf


def normal_ks(values, mean=None, sd=None):
    if mean is None:
        mean = values.mean()
    if sd is None:
        sd = values.std(ddof=1)
    return float(stats.kstest((values - mean) / sd, "norm").statistic)


def ar_generator(model):
    p = model["order"]
    phi = model["coefficients"][1:]
    mu = model["coefficients"][0] / (1 - phi.sum())
    if not p:
        return mu, None
    companion = np.zeros((p, p))
    companion[0] = phi
    if p > 1:
        companion[1:, :-1] = np.eye(p - 1)
    noise = np.zeros((p, p)); noise[0, 0] = model["sigma"] ** 2
    covariance = linalg.solve_discrete_lyapunov(companion, noise)
    covariance = (covariance + covariance.T) / 2
    return mu, np.linalg.cholesky(covariance + np.eye(p) * 1e-12 * model["sigma"] ** 2)


def simulate_ar(model, groups, rng, generator):
    mu, chol = generator
    result = np.empty(sum(len(g) for g in groups))
    p = model["order"]
    denominator = np.r_[1., -model["coefficients"][1:]]
    for g in groups:
        innovations = rng.normal(0, model["sigma"], len(g))
        if p:
            previous = chol @ rng.standard_normal(p)
            zi = signal.lfiltic([1.], denominator, previous)
            result[g] = mu + signal.lfilter([1.], denominator, innovations, zi=zi)[0]
        else:
            result[g] = mu + innovations
    return result


def p_mc(simulated, observed):
    return float((1 + np.sum(np.asarray(simulated) >= observed)) / (len(simulated) + 1))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty(len(p)); result[order] = adjusted
    return result


def mann_kendall(values):
    n = len(values)
    pairs = n * (n - 1) / 2
    counts = np.unique(values, return_counts=True)[1]
    tied = np.sum(counts * (counts - 1) / 2)
    tau = stats.kendalltau(np.arange(n), values).statistic
    s = int(round(tau * np.sqrt(pairs * (pairs - tied))))
    return s, float(tau)


def block_starts(groups, length):
    return np.concatenate([g[:len(g) - length + 1] for g in groups if len(g) >= length])


def block_indices(groups, total, length, replications, rng):
    starts = block_starts(groups, length)
    chosen = rng.choice(starts, (replications, (total + length - 1) // length))
    return (chosen[:, :, None] + np.arange(length)).reshape(replications, -1)[:, :total]


def bootstrap_diagnostics(train, validation, train_groups, validation_groups, B, out, calendar_positions):
    rows, model_rows, acf_data = [], [], {}
    models = []
    for j, name in enumerate(FEATURES):
        start = time.time()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, j]))
        x, y = train[:, j], validation[:, j]
        model, candidates = select_ar(x, train_groups)
        models.append(model)
        r, rg = residuals(x, train_groups, model)
        v, vg = residuals(y, validation_groups, model)
        obs = {"raw_fit_ks": normal_ks(x), "raw_validation_ks": normal_ks(y, x.mean(), x.std(ddof=1)),
               "residual_fit_ks": normal_ks(r), "residual_validation_ks": normal_ks(v, r.mean(), r.std(ddof=1)),
               "residual_fit_Q24": portmanteau(r, rg)[0], "residual_validation_Q24": portmanteau(v, vg)[0]}
        boot = {k: np.empty(B) for k in obs}
        boot_acf_fit = np.empty((B, MAX_LAG))
        boot_acf_validation = np.empty((B, MAX_LAG))
        generator = ar_generator(model)
        for b in range(B):
            # Simulate the full ten-minute calendar before imposing the fixed
            # observed-missingness mask. This preserves latent dependence
            # across gaps and across the training/validation boundary.
            full = simulate_ar(model, [np.arange(int(calendar_positions[-1])+1)], rng, generator)
            retained = full[calendar_positions]
            xb, yb = retained[:len(x)], retained[len(x):]
            fitted, _ = select_ar(xb, train_groups)
            rb, rbg = residuals(xb, train_groups, fitted)
            vb, vbg = residuals(yb, validation_groups, fitted)
            boot["raw_fit_ks"][b] = normal_ks(xb)
            boot["raw_validation_ks"][b] = normal_ks(yb, xb.mean(), xb.std(ddof=1))
            boot["residual_fit_ks"][b] = normal_ks(rb)
            boot["residual_validation_ks"][b] = normal_ks(vb, rb.mean(), rb.std(ddof=1))
            q, af = portmanteau(rb, rbg)
            boot["residual_fit_Q24"][b] = q; boot_acf_fit[b] = af
            q, av = portmanteau(vb, vbg)
            boot["residual_validation_Q24"][b] = q; boot_acf_validation[b] = av
        row = {"variable": name, "AR_order": model["order"], "n_fit_residuals": len(r),
               "n_validation_residuals": len(v), **obs}
        row.update({k + "_p_boot": p_mc(boot[k], value) for k, value in obs.items()})
        row["residual_fit_Q24_df_reference"] = MAX_LAG - model["order"]
        row["residual_fit_Q24_p_chi_reference"] = float(stats.chi2.sf(obs["residual_fit_Q24"], MAX_LAG-model["order"]))
        row["residual_validation_Q24_df_reference"] = MAX_LAG
        row["residual_validation_Q24_p_chi_reference"] = float(stats.chi2.sf(obs["residual_validation_Q24"], MAX_LAG))
        rows.append(row)
        model_rows.append({"variable": name, "order": model["order"], "intercept": float(model["coefficients"][0]),
                           "innovation_sd": float(model["sigma"]), "bic": float(model["bic"]),
                           "root_radius": float(model["root_radius"]), "n_estimation": model["n_fit"],
                           **{f"phi{k+1}": float(z) for k, z in enumerate(model["coefficients"][1:])}})
        af, _ = acf_segments(x, train_groups)
        av, _ = acf_segments(y, validation_groups)
        acf_data[name] = {"raw_fit_acf": af, "raw_validation_acf": av,
                          "raw_fit_pacf": pacf_segments(x, train_groups),
                          "raw_validation_pacf": pacf_segments(y, validation_groups),
                          "residual_fit_acf": acf_segments(r, rg)[0],
                          "residual_validation_acf": acf_segments(v, vg)[0],
                          "residual_fit_pacf": pacf_segments(r, rg),
                          "residual_validation_pacf": pacf_segments(v, vg),
                          "residual_fit_acf_bands": np.quantile(boot_acf_fit, [.025,.975], axis=0),
                          "residual_validation_acf_bands": np.quantile(boot_acf_validation, [.025,.975], axis=0)}
        np.savez_compressed(out/f"bootstrap_{name}.npz", **boot,
                            residual_fit_acf=boot_acf_fit, residual_validation_acf=boot_acf_validation)
        print(name, "AR", model["order"], "fit KS p", row["raw_fit_ks_p_boot"],
              "validation residual Q p", row["residual_validation_Q24_p_boot"],
              "seconds", round(time.time()-start, 2), flush=True)
    table = pd.DataFrame(rows)
    for k in [c for c in table.columns if c.endswith("_p_boot")]:
        table[k + "_holm7"] = holm(table[k])
    table.to_csv(out/"model_diagnostics.csv", index=False)
    pd.DataFrame(model_rows).to_csv(out/"AR_parameters.csv", index=False)
    dump(out/"acf_pacf.json", acf_data)
    dump(out/"models.json", [{"variable": name, **m} for name, m in zip(FEATURES, models)])
    return table, acf_data, models


def trends_and_stability(train_frame, validation_frame, train_groups, validation_groups, B, out):
    rows = []
    for k, (period, frame, groups) in enumerate([
            ("fit", train_frame, train_groups), ("validation", validation_frame, validation_groups)]):
        time_days = (frame.index-frame.index[0]).total_seconds().to_numpy() / 86400
        values = frame[FEATURES].to_numpy()
        slopes = np.asarray([stats.theilslopes(values[:, j], time_days).slope for j in range(7)])
        detrended = values - time_days[:, None] * slopes
        observed = [mann_kendall(values[:, j]) for j in range(7)]
        for length in BLOCKS:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, k, length]))
            idx = block_indices(groups, len(values), length, B, rng)
            for j, name in enumerate(FEATURES):
                null = np.array([abs(mann_kendall(detrended[row, j])[0]) for row in idx])
                s, tau = observed[j]
                rows.append({"period":period,"variable":name,"n":len(values),"block_length":length,
                             "MK_S":s,"Kendall_tau":tau,"Sen_slope_per_day":float(slopes[j]),
                             "p_block":p_mc(null,abs(s))})
    trend = pd.DataFrame(rows)
    trend["p_holm7"] = trend.groupby(["period","block_length"])["p_block"].transform(lambda x:holm(x))
    trend.to_csv(out/"trend_tests.csv",index=False)

    x, y = train_frame[FEATURES].to_numpy(), validation_frame[FEATURES].to_numpy()
    pooled = np.concatenate([x,y])
    groups = train_groups + [g+len(x) for g in validation_groups]
    mean_delta = y.mean(0)-x.mean(0)
    log_variance = np.log(y.var(0,ddof=1)/x.var(0,ddof=1))
    rows=[]
    for length in BLOCKS:
        rng = np.random.default_rng(np.random.SeedSequence([SEED,3,length]))
        ix=block_indices(groups,len(x),length,B,rng)
        iy=block_indices(groups,len(y),length,B,rng)
        bx,by=pooled[ix],pooled[iy]
        dm=by.mean(1)-bx.mean(1)
        dv=np.log(by.var(1,ddof=1)/bx.var(1,ddof=1))
        for j,name in enumerate(FEATURES):
            rows.append({"variable":name,"block_length":length,"fit_mean":x[:,j].mean(),
                         "validation_mean":y[:,j].mean(),"fit_sd":x[:,j].std(ddof=1),
                         "validation_sd":y[:,j].std(ddof=1),"mean_difference":mean_delta[j],
                         "standardized_mean_difference":mean_delta[j]/x[:,j].std(ddof=1),
                         "variance_ratio":np.exp(log_variance[j]),
                         "p_mean_block":p_mc(np.abs(dm[:,j]),abs(mean_delta[j])),
                         "p_variance_block":p_mc(np.abs(dv[:,j]),abs(log_variance[j]))})
    stability=pd.DataFrame(rows)
    for key in ["p_mean_block","p_variance_block"]:
        stability[key+"_holm7"]=stability.groupby("block_length")[key].transform(lambda x:holm(x))
    stability.to_csv(out/"stability_tests.csv",index=False)
    return trend,stability


def fixed_limit_resampling(fit, ref, ref_groups, out, M=4096):
    # Use the original, frozen thresholds and model. This assesses the stated
    # empirical bootstrap laws; it is not an estimate of physical-process ARL.
    import joblib
    from metropt_case import Detectors, NAMES
    state = joblib.load(ROOT/"results/metropt/frozen_detectors.joblib")
    model = Detectors.from_state(state)
    old = pd.read_csv(ROOT/"results/metropt/certification.csv")
    thresholds = old.threshold.to_numpy()
    instant = model.instant(ref)
    whitened = ((ref-model.mean)/model.sd)@model.W
    H=400; gamma=100; delta=.01
    rows=[]
    for length in BLOCKS:
        rng=np.random.default_rng(np.random.SeedSequence([SEED,4,length]))
        indices=block_indices(ref_groups,H,length,M,rng)
        I=instant[indices]
        Z=signal.lfilter([.2],[1,-.8],whitened[indices],axis=1)
        ewma=(Z*Z).sum(2)/(.2/1.8)
        scores=np.stack([I[:,:,0],ewma,I[:,:,1],I[:,:,2]],axis=-1)
        hit=scores>thresholds
        T=np.where(hit.any(1),hit.argmax(1)+1,H+1)
        restricted=np.minimum(T,H)
        # Simultaneous across all 12 chart/law comparisons in this sensitivity.
        radius=(H-1)*np.sqrt(np.log(len(BLOCKS)*len(NAMES)/delta)/(2*M))
        for j,name in enumerate(NAMES):
            mean=restricted[:,j].mean()
            rows.append({"chart":name,"block_length":length,"threshold":thresholds[j],
                         "M":M,"H":H,"target":gamma,"restricted_mean":mean,
                         "restricted_mean_se":restricted[:,j].std(ddof=1)/np.sqrt(M),
                         "ARL_lower_bound_family99":mean-radius,
                         "eligible_under_this_empirical_law":bool(mean-radius>=gamma),
                         "censored_fraction":np.mean(T[:,j]>H)})
        np.savez_compressed(out/f"fixed_limits_block{length}.npz",first_times=T,thresholds=thresholds)
    table=pd.DataFrame(rows)
    table.to_csv(out/"fixed_limit_sensitivity.csv",index=False)
    return table


def plots(train_frame,validation_frame,acf_data,out_dir):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,
                         "axes.labelsize":9,"legend.fontsize":8,"pdf.fonttype":42})
    lags=np.arange(1,MAX_LAG+1)
    for period in ["fit","validation"]:
        fig,axes=plt.subplots(4,2,figsize=(9,10),layout="constrained",sharex=True,sharey=True)
        for j,ax in enumerate(axes.flat):
            if j==7:
                ax.axis("off")
                ax.text(.04,.8,"ACF and OLS partial ACF\nwithin uninterrupted 10-minute segments.\nNo interpolation across gaps.\nLags 1–24 represent 10 minutes–4 hours.\n\nFitting: 1–14 February 2020\nValidation: 15–29 February 2020",
                        transform=ax.transAxes,va="top",linespacing=1.5)
                continue
            v=acf_data[FEATURES[j]]
            ax.bar(lags-.16,v[f"raw_{period}_acf"],width=.32,label="ACF",color="#245c83")
            ax.plot(lags+.16,v[f"raw_{period}_pacf"],"o",ms=3,label="Partial ACF",color="#b66a2a")
            ax.axhline(0,color="black",lw=.6)
            ax.set_title(DISPLAY[j],loc="left")
            ax.set_ylim(-.65,1.02);ax.set_xticks([1,6,12,18,24]);ax.grid(axis="y",alpha=.15)
            if j<2:ax.legend(frameon=False,loc="upper right")
            if j>=5:
                ax.set_xlabel("Lag in 10-minute intervals")
                ax.tick_params(axis="x", labelbottom=True)
        fig.savefig(out_dir/f"revision_phase1_raw_{period}_acf.pdf",bbox_inches="tight")
        plt.close(fig)
    for period in ["fit","validation"]:
        fig,axes=plt.subplots(4,2,figsize=(9,10),layout="constrained",sharex=True,sharey=True)
        for j,ax in enumerate(axes.flat):
            if j==7:
                ax.axis("off")
                ax.text(.04,.8,"AR order chosen by fitting-period BIC.\nParameters remain frozen in validation.\nShading: pointwise 95% ACF bands\nunder Gaussian AR simulation with refitting.\n\nThe joint lag test is reported separately.\nPointwise bands do not provide\nsimultaneous coverage over all lags.",transform=ax.transAxes,va="top",linespacing=1.5)
                continue
            v=acf_data[FEATURES[j]];band=v[f"residual_{period}_acf_bands"]
            ax.fill_between(lags,band[0],band[1],color="#245c83",alpha=.15)
            ax.bar(lags-.16,v[f"residual_{period}_acf"],width=.32,label="ACF",color="#245c83")
            ax.plot(lags+.16,v[f"residual_{period}_pacf"],"o",ms=3,label="Partial ACF",color="#b66a2a")
            ax.axhline(0,color="black",lw=.6);ax.set_title(DISPLAY[j],loc="left")
            ax.set_ylim(-.35,.55);ax.set_xticks([1,6,12,18,24]);ax.grid(axis="y",alpha=.15)
            if j<2:ax.legend(frameon=False,loc="upper right")
            if j>=5:
                ax.set_xlabel("Lag in 10-minute intervals")
                ax.tick_params(axis="x", labelbottom=True)
        fig.savefig(out_dir/f"revision_phase1_residual_{period}_acf.pdf",bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(9,8),layout="constrained",sharex=True)
    for j,feature in enumerate(["TP3","DV_pressure","Oil_temperature","Motor_current"]):
        for frame,color,label in [(train_frame,"#245c83","Fitting period"),(validation_frame,"#b66a2a","Validation period")]:
            for n,g in enumerate(segments(frame)):
                axes[j].plot(frame.index[g],frame[feature].iloc[g],color=color,lw=.6,label=label if n==0 else None)
        axes[j].axvline(pd.Timestamp("2020-02-15"),ls="--",color="black",lw=.8)
        axes[j].set_ylabel(feature.replace("_"," "));axes[j].grid(alpha=.15)
    axes[0].legend(ncol=2,frameon=False)
    axes[-1].set_xticks(pd.to_datetime(["2020-02-01","2020-02-08","2020-02-15","2020-02-22","2020-02-29"]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].set_xlabel("Calendar date in February 2020")
    fig.savefig(out_dir/"revision_phase1_chronology.pdf",bbox_inches="tight")
    plt.close(fig)


def ks_normal_rows(z):
    z=np.sort(z,axis=1)
    n=z.shape[1]; f=stats.norm.cdf(z)
    return np.maximum(np.max(np.arange(1,n+1)/n-f,axis=1),
                      np.max(f-np.arange(n)/n,axis=1))


def q_rows(x,lags=5):
    n=x.shape[1];z=x-x.mean(1)[:,None];den=(z*z).sum(1)
    acf=np.column_stack([(z[:,k:]*z[:,:-k]).sum(1)/den for k in range(1,lags+1)])
    return n*(n+2)*(acf*acf/np.arange(n-1,n-lags-1,-1)).sum(1),acf


def piston_case(out,figdir,B=9999):
    dump(out/"piston_protocol.json",{"seed":SEED,"bootstrap_replications":B,
         "data_split":"first25published trial subgroups PhaseI; remaining15PhaseII; no trimming or relabelling",
         "Gaussian_bootstrap":"regenerate25x5 observations and refit grandmean and pooled within-group scale",
         "dependence_test":"Ljung-Box Q5 on subgroup means and log subgroup variances",
         "trend_test":"Mann-Kendall with Sen-detrended moving-block bootstrap, lengths1,3,5",
         "stability_split":"PhaseI subgroups1-12 versus13-25, specified independently of outcomes",
         "limit_design":"targetARL100 and reference confidence95%; simultaneous mean and upper-scale bounds",
         "monitoring_rule":"one subgroupmean at each step; fixed thresholds, automatic reset after every signal; no process repair imputed"})
    source=ROOT/"data/revision_pistonrings.csv"
    frame=pd.read_csv(source)
    groups=frame.groupby("sample",sort=True)
    assert len(frame)==200 and groups.size().eq(5).all()
    observed=groups.diameter.apply(list).to_list()
    x=np.asarray(observed,dtype=float)
    assert x.shape==(40,5)
    train=x[:25];future=x[25:];m,n=train.shape;nu=m*(n-1)
    grand=train.mean();means=train.mean(1)
    centered=train-means[:,None]
    sp=np.sqrt(np.sum(centered**2)/nu)
    within=train.var(1,ddof=1)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,5]))
    boot=grand+sp*rng.standard_normal((B,m,n))
    bm=boot.mean(2);bgrand=boot.mean((1,2))
    br=boot-bm[:,:,None]
    bsp=np.sqrt((br*br).sum((1,2))/nu)
    raw_D=ks_normal_rows(((train-grand)/sp).reshape(1,-1))[0]
    res_D=ks_normal_rows((centered/(sp*np.sqrt(1-1/n))).reshape(1,-1))[0]
    mean_D=ks_normal_rows(((means-grand)/(sp/np.sqrt(n)))[None])[0]
    braw=ks_normal_rows(((boot-bgrand[:,None,None])/bsp[:,None,None]).reshape(B,-1))
    bres=ks_normal_rows((br/(bsp*np.sqrt(1-1/n))[:,None,None]).reshape(B,-1))
    bmean=ks_normal_rows((bm-bgrand[:,None])/(bsp[:,None]/np.sqrt(n)))
    qmean,amean=q_rows(means[None]);bqm,bam=q_rows(bm)
    qvar,avar=q_rows(np.log(within)[None]);bqv,bav=q_rows(np.log(boot.var(2,ddof=1)))
    delta_mean=future.mean()-grand
    # Prespecified internal stability split: first 12 vs last 13 Phase I groups.
    split=12
    dm=train[split:].mean()-train[:split].mean()
    vr=within[split:].mean()/within[:split].mean()
    bdm=boot[:,split:].mean((1,2))-boot[:,:split].mean((1,2))
    bvr=boot[:,split:].var(2,ddof=1).mean(1)/boot[:,:split].var(2,ddof=1).mean(1)
    tests=[
        {"test":"Pooled raw diameter normality","statistic":"KS D","value":raw_D,"p_boot":p_mc(braw,raw_D)},
        {"test":"Within-group residual normality","statistic":"KS D","value":res_D,"p_boot":p_mc(bres,res_D)},
        {"test":"Subgroup mean normality","statistic":"KS D","value":mean_D,"p_boot":p_mc(bmean,mean_D)},
        {"test":"Subgroup mean serial dependence","statistic":"Ljung-Box Q5","value":qmean[0],"p_boot":p_mc(bqm,qmean[0])},
        {"test":"Log subgroup variance serial dependence","statistic":"Ljung-Box Q5","value":qvar[0],"p_boot":p_mc(bqv,qvar[0])},
        {"test":"Phase I mean stability (groups 1-12 vs 13-25)","statistic":"Mean difference","value":dm,"p_boot":p_mc(np.abs(bdm),abs(dm))},
        {"test":"Phase I variance stability (groups 1-12 vs 13-25)","statistic":"Variance ratio","value":vr,"p_boot":p_mc(np.abs(np.log(bvr)),abs(np.log(vr)))}]
    table=pd.DataFrame(tests);table["p_holm7"]=holm(table.p_boot)
    table.to_csv(out/"piston_model_checks.csv",index=False)
    trend_rows=[]
    for j,(name,values) in enumerate([("subgroup mean",means),("log subgroup variance",np.log(within))]):
        s,tau=mann_kendall(values)
        slope=stats.theilslopes(values,np.arange(m)).slope
        det=values-np.arange(m)*slope
        for length in [1,3,5]:
            generator=np.random.default_rng(np.random.SeedSequence([SEED,6,j,length]))
            ids=block_indices([np.arange(m)],m,length,B,generator)
            null=np.array([abs(mann_kendall(det[ind])[0]) for ind in ids])
            trend_rows.append({"series":name,"MK_S":s,"Kendall_tau":tau,"Sen_slope_per_group":slope,
                               "block_length":length,"p_boot":p_mc(null,abs(s))})
    trend=pd.DataFrame(trend_rows);trend.to_csv(out/"piston_trends.csv",index=False)
    gamma=100.;delta=.05
    z=stats.norm.ppf(1-1/(2*gamma))
    mu_radius=stats.t.ppf(1-delta/4,nu)*sp/np.sqrt(m*n)
    sigma_upper=sp*np.sqrt(nu/stats.chi2.ppf(delta/2,nu))
    width=mu_radius+z*sigma_upper/np.sqrt(n)
    plugin_width=z*sp/np.sqrt(n)
    allmeans=x.mean(1);allstd=x.std(1,ddof=1)
    signals=np.abs(allmeans-grand)>width
    plugin_signals=np.abs(allmeans-grand)>plugin_width
    series=pd.DataFrame({"sample":np.arange(1,41),"Phase":np.where(np.arange(40)<25,"I","II"),
                         "subgroup_mean":allmeans,"subgroup_sd":allstd,"frozen_LCL":grand-width,
                         "frozen_UCL":grand+width,"signal":signals,
                         "plugin_LCL":grand-plugin_width,"plugin_UCL":grand+plugin_width,"plugin_signal":plugin_signals})
    series.to_csv(out/"piston_monitoring.csv",index=False)
    summary={"source":"qcc pistonrings; Montgomery 1991 textbook example", "source_units":"recorded diameter units; dataset documentation does not specify units",
             "Phase_I_groups":25,"Phase_II_groups":15,"subgroup_size":5,"mean":grand,"pooled_within_sd":sp,
             "within_df":nu,"mean_95_CI":[grand-stats.t.ppf(.975,nu)*sp/np.sqrt(m*n),grand+stats.t.ppf(.975,nu)*sp/np.sqrt(m*n)],
             "sd_95_CI":[sp*np.sqrt(nu/stats.chi2.ppf(.975,nu)),sp*np.sqrt(nu/stats.chi2.ppf(.025,nu))],
             "target_ARL":gamma,"training_confidence":1-delta,"mean_radius":mu_radius,"sigma_upper":sigma_upper,
             "normal_quantile":z,"frozen_LCL":grand-width,"frozen_UCL":grand+width,
             "plugin_LCL":grand-plugin_width,"plugin_UCL":grand+plugin_width,
             "conditional_ARL_at_fitted_parameters":float(1/(2*stats.norm.sf(width/(sp/np.sqrt(n))))),
             "phaseI_signalled_samples":list(np.flatnonzero(signals[:25])+1),
             "phaseII_signalled_samples":list(np.flatnonzero(signals[25:])+26),
             "plugin_phaseII_signalled_samples":list(np.flatnonzero(plugin_signals[25:])+26),
             "phaseII_mean_difference":delta_mean,"bootstrap_replications":B,
             "guarantee_scope":"At least95% over Phase I samples under a common independent Gaussian subgroup model; diagnostics do not prove that model.",
             "field_claim":"Published textbook illustration only; signal count is not a labelled detection rate; no practitioner feedback collected."}
    dump(out/"piston_summary.json",summary)
    np.savez_compressed(out/"piston_bootstrap.npz",raw_KS=braw,residual_KS=bres,mean_KS=bmean,
                        mean_Q5=bqm,logvariance_Q5=bqv,mean_difference=bdm,variance_ratio=bvr)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"pdf.fonttype":42})
    fig=plt.figure(figsize=(9,8),layout="constrained");gs=fig.add_gridspec(3,2,height_ratios=[1.3,1,1])
    ax=fig.add_subplot(gs[0,:])
    ax.plot(np.arange(1,26),allmeans[:25],"o-",color="#245c83",ms=3,label="Phase I")
    ax.plot(np.arange(26,41),allmeans[25:],"o-",color="#b66a2a",ms=3,label="Phase II")
    ax.scatter(np.arange(1,41)[signals],allmeans[signals],marker="x",s=45,color="#a1212b",label="Signal")
    for value in [grand-width,grand+width]:ax.axhline(value,color="#a1212b",ls="--",lw=1)
    ax.axhline(grand,color="black",lw=.7);ax.axvline(25.5,color="black",ls=":",lw=.8)
    ax.set_ylabel("Mean diameter");ax.set_xlabel("Subgroup");ax.legend(ncol=3,frameon=False,loc="upper left")
    ax.set_title("(a) Frozen subgroup-mean chart with finite-reference uncertainty",loc="left")
    ax=fig.add_subplot(gs[1,0]);lags=np.arange(1,6)
    ax.fill_between(lags,*np.quantile(bam,[.025,.975],axis=0),color="#245c83",alpha=.15)
    ax.bar(lags-.12,amean[0],width=.24,color="#245c83",label="ACF")
    pacf=[]
    for p in lags:
        w=np.lib.stride_tricks.sliding_window_view(means,p+1)
        coef=np.linalg.lstsq(np.c_[np.ones(len(w)),w[:,-2::-1]],w[:,-1],rcond=None)[0]
        pacf.append(coef[-1])
    ax.plot(lags+.12,pacf,"o",color="#b66a2a",ms=4,label="Partial ACF")
    ax.axhline(0,color="black",lw=.7);ax.set_ylim(-.6,.6);ax.set_xticks(lags)
    ax.set_title("(b) Phase I subgroup means",loc="left");ax.set_xlabel("Lag in subgroups");ax.legend(frameon=False)
    ax=fig.add_subplot(gs[1,1]);theory=stats.norm.ppf((np.arange(1,126)-.5)/125)
    res=np.sort((centered/(sp*np.sqrt(1-1/n))).ravel())
    ax.scatter(theory,res,s=8,color="#245c83");ax.plot([-3,3],[-3,3],color="black",lw=.8)
    ax.set_xlabel("Normal quantile");ax.set_ylabel("Standardized within-group residual")
    ax.set_title("(c) Phase I residual normality",loc="left")
    ax=fig.add_subplot(gs[2,0]);ax.fill_between(lags,*np.quantile(bav,[.025,.975],axis=0),color="#245c83",alpha=.15)
    ax.bar(lags,avar[0],width=.45,color="#245c83");ax.axhline(0,color="black",lw=.7)
    ax.set_ylim(-.6,.6);ax.set_xticks(lags);ax.set_xlabel("Lag in subgroups")
    ax.set_title("(d) Phase I log subgroup variances",loc="left")
    ax=fig.add_subplot(gs[2,1]);ax.plot(np.arange(1,41),allstd,"o-",color="#245c83",ms=3)
    ax.axvline(25.5,color="black",ls=":",lw=.8);ax.axhline(sp,color="black",lw=.7)
    ax.set_xlabel("Subgroup");ax.set_ylabel("Within-subgroup standard deviation")
    ax.set_title("(e) Recorded dispersion",loc="left")
    fig.savefig(figdir/"revision_phase1_piston.pdf",bbox_inches="tight");plt.close(fig)
    print("Piston rings",json.dumps(summary,default=lambda z:z.tolist() if hasattr(z,"tolist") else str(z)),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--bootstrap",type=int,default=999)
    ap.add_argument("--reuse",action="store_true")
    ap.add_argument("--piston-only",action="store_true")
    args=ap.parse_args()
    out=ROOT/"results/revision_phase1";out.mkdir(exist_ok=True,parents=True)
    fig=ROOT/"figures";fig.mkdir(exist_ok=True)
    if args.piston_only:
        piston_case(out,fig)
        return
    start=time.time()
    protocol={"seed":SEED,"bootstrap_replications":args.bootstrap,"fit_interval":["2020-02-01","2020-02-15"],
              "validation_interval":["2020-02-15","2020-03-01"],"right_endpoints_excluded":True,
              "features":FEATURES,"AR_orders":list(range(MAX_AR+1)),"AR_common_warmup":MAX_AR,
              "AR_selection":"minimum training BIC among stationary fits; repeat complete order selection in every bootstrap refit",
              "gap_handling":"split whenever consecutive timestamps differ from ten minutes; no interpolation",
              "KS":"Gaussian AR bootstrap on complete ten-minute calendar grid, apply observed missingness mask, reselect order and refit on synthetic training period",
              "portmanteau":"segmented Ljung-Box Q24, calibrated by same Gaussian AR bootstrap",
              "trend":"Mann-Kendall S, moving-block null bootstrap after Sen detrending on calendar time",
              "stability":"two-period mean difference and log variance ratio, moving-block pooled null",
              "block_lengths":BLOCKS,"primary_block_length":24,
              "p_formula":"(1 + exceedances)/(B + 1)","multiplicity":"Holm across seven variables per test and period",
              "qualification_sensitivity":"unchanged original model and limits; contiguous reference blocks only",
              "fault_free_status":"not externally verified; no physical in-control guarantee or field detection rate is claimed"}
    dump(out/"protocol.json",protocol)
    data=pd.read_csv(ROOT/"data/metropt_10min.csv",parse_dates=["timestamp"]).set_index("timestamp")
    fit=data.loc[(data.index>="2020-02-01")&(data.index<"2020-02-15")]
    val=data.loc[(data.index>="2020-02-15")&(data.index<"2020-03-01")]
    fg,vg=segments(fit),segments(val)
    metadata={}
    for name,frame,groups in [("fit",fit,fg),("validation",val,vg)]:
        metadata[name]={"n":len(frame),"segments":len(groups),"segment_lengths":[len(g) for g in groups],
                        "first":str(frame.index.min()),"last":str(frame.index.max()),
                        "source_rows_min":int(frame.source_rows.min()),"source_rows_max":int(frame.source_rows.max()),
                        "source_rows_below30":int((frame.source_rows<30).sum()),
                        "expected_calendar_bins":2016 if name=="fit" else 2160,
                        "retained_rule":"all originally supplied nonempty bins; no outcome-dependent removal"}
    dump(out/"data_split.json",metadata)
    if args.reuse:
        acf_data=json.loads((out/"acf_pacf.json").read_text())
        for key in acf_data:
            acf_data[key]={k:np.asarray(v) for k,v in acf_data[key].items()}
    else:
        timestamps=fit.index.append(val.index)
        calendar_positions=((timestamps-timestamps[0]).total_seconds()/600).to_numpy(dtype=int)
        bootstrap_diagnostics(fit[FEATURES].to_numpy(),val[FEATURES].to_numpy(),fg,vg,args.bootstrap,out,calendar_positions)
        trends_and_stability(fit,val,fg,vg,args.bootstrap,out)
        fixed_limit_resampling(fit[FEATURES].to_numpy(),val[FEATURES].to_numpy(),vg,out)
        acf_data=json.loads((out/"acf_pacf.json").read_text())
        for key in acf_data:
            acf_data[key]={k:np.asarray(v) for k,v in acf_data[key].items()}
    plots(fit,val,acf_data,fig)
    dump(out/("plot_execution.json" if args.reuse else "execution.json"),{"seconds":time.time()-start,"completed":True,"bootstrap_replications":args.bootstrap})
    print("Completed",out,"seconds",round(time.time()-start,2),flush=True)


if __name__=="__main__":
    main()
