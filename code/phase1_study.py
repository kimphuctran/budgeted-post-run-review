"""Prespecified reference-uncertainty study; no original portfolio is retuned.

Part A: 30 cells, 10,000 independent Phase-I sufficient statistics per cell.
Every conditional null/alternative alarm probability is evaluated analytically
(multinomial: complete support summation), not by censored run-length simulation.
Part B: one 65-anchor Gaussian-mean confidence cover for three frozen charts.
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import beta, binom, chi2, ncx2, norm, poisson
from charts import task_from_id, score_paths, run_lengths
from reference_certificates import (binomial_upper, poisson_upper,
    upper_count_limit, gaussian_uv_envelope, cover_lower_bounds,
    gaussian_mean_cover_radius)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase1"
SCHEMAS = ["continuous_univariate", "binomial_univariate", "poisson_univariate",
           "continuous_multivariate", "multinomial_multivariate"]
SPEC = {
 "name": "Reference uncertainty and finite-cover qualification",
 "seed": 2026103107, "reference_sizes": [50, 200, 1000],
 "gammas": [100, 300], "replications": 10000, "delta_reference": .05,
 "methods": ["plugin", "confidence_envelope"],
 "nulls": {"continuous_univariate": {"mean": 0., "sd": 1., "unknown": "mean and variance"},
   "binomial_univariate": {"subgroup": 20, "p": .05, "unknown": "p"},
   "poisson_univariate": {"mean": 2., "unknown": "mean at fixed unit exposure"},
   "continuous_multivariate": {"dimension": 4, "mean": [0.,0.,0.,0.], "covariance": "known identity", "unknown": "mean only"},
   "multinomial_multivariate": {"subgroup": 50, "p": [.52,.21,.16,.11], "unknown": "category probabilities"}},
 "alternatives": {"continuous_univariate": [{"mean": .5,"sd":1.},{"mean":0.,"sd":1.3}],
   "binomial_univariate": [.075,.1], "poisson_univariate": [2.5,3.],
   "continuous_multivariate": [{"mean":[.75,0.,0.,0.],"sd":1.},{"mean":[0.,0.,0.,0.],"sd":1.25}],
   "multinomial_multivariate": [[.49,.24,.16,.11],[.44,.29,.16,.11]]},
 "inference": "Exact conditional geometric ARL per reference; uncertainty summaries describe fresh reference sampling. CP intervals for violation rates are pointwise 95%, not simultaneous across cells.",
 "coverage_scope": "Each cell's reference guarantee is at least 0.95, within its declared iid family; not a joint claim across all cells or an unknown industrial family.",
 "cover": {"task": "continuous_univariate_000", "reference_size":200,
   "anchors":65,"null_paths_per_anchor":4096,"horizon":400,"gamma":100,
   "delta_reference":.025,"delta_mc":.025,"unknown":"mean only, variance known 1",
   "thresholds":"Original frozen thresholds; scores applied to observations centered at independent Phase-I mean.",
   "coupling":"Independent streams per anchor; no outcome-dependent grid refinement or threshold change."},
 "separation": "Elementary envelope charts are separate qualification examples, not the original 128-chart comparison and not an RL performance experiment."
}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, x): Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def freeze():
    paths = [Path(__file__), ROOT/"code/reference_certificates.py", ROOT/"code/charts.py",
             ROOT/"data/banks/continuous_univariate_000.npz"]
    obj = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "specification": SPEC, "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    p = ROOT/"protocol_phase1.json"
    if p.exists():
        old=json.loads(p.read_text())
        if old["specification"] != SPEC or old["source_sha256"] != obj["source_sha256"]:
            raise RuntimeError("Protocol/source mismatch; record an explicit amendment before rerunning")
        return old
    dump(p,obj); return obj


def multinomial_support(n=50):
    rows=np.array([(a,b,c,n-a-b-c) for a in range(n+1)
                   for b in range(n-a+1) for c in range(n-a-b+1)],dtype=np.int16)
    coef=gammaln(n+1)-gammaln(rows+1).sum(axis=1)
    return rows,coef


def multinomial_alarm(limits,p,rows,coef):
    pmf=np.exp(coef+xlogy(rows,np.asarray(p)).sum(axis=1))
    assert abs(pmf.sum()-1)<2e-13
    keys,inv=np.unique(limits,axis=0,return_inverse=True)
    values=np.array([pmf[np.any(rows>=k,axis=1)].sum() for k in keys])
    return values[inv]


def cp_interval(k,n):
    return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1. if k==n else float(beta.ppf(.975,k+1,n-k))]


def cell(schema, si, n, gamma):
    rng=np.random.default_rng(np.random.SeedSequence([SPEC["seed"],1,si,n,gamma]))
    R=SPEC["replications"];delta=SPEC["delta_reference"];alpha=1/gamma
    arr={}; details={}
    if schema=="continuous_univariate":
        center=rng.normal(0,1/np.sqrt(n),R);scale=np.sqrt(rng.chisquare(n-1,R)/(n-1))
        h,a,b=gaussian_uv_envelope(n,gamma,delta)
        limits=[norm.isf(alpha/2),h]
        covered=(np.abs(center)<=a*scale)&(1<=b*scale)
        arr.update(reference_mean=center,reference_sd=scale,limit=np.asarray(limits))
        qs=[];alts=[]
        for cut in limits:
            qs.append(norm.sf(cut*scale-center)+norm.sf(cut*scale+center))
            alts.append([norm.sf((cut*scale+center-z["mean"])/z["sd"])+
                         norm.cdf((-cut*scale+center-z["mean"])/z["sd"])
                         for z in SPEC["alternatives"][schema]])
        details={"mean_radius_in_sample_sd":a,"sigma_upper_in_sample_sd":b}
    elif schema=="continuous_multivariate":
        center=rng.normal(0,1/np.sqrt(n),(R,4));r2=chi2.isf(delta,4)/n
        limits=[chi2.isf(alpha,4),ncx2.isf(alpha,4,r2)]
        nc=(center**2).sum(axis=1);covered=nc<=r2
        qs=[ncx2.sf(h,4,nc) for h in limits]
        alts=[[ncx2.sf(h/z["sd"]**2,4,((center-np.asarray(z["mean"]))**2).sum(axis=1)/z["sd"]**2)
               for z in SPEC["alternatives"][schema]] for h in limits]
        arr.update(reference_mean=center,limit=np.asarray(limits));details={"squared_mean_radius":float(r2)}
    elif schema=="binomial_univariate":
        total=rng.binomial(20*n,.05,R);hat=total/(20*n);up=binomial_upper(total,20*n,delta)
        limits=[upper_count_limit("binomial",p,alpha,20) for p in [hat,up]]
        covered=.05<=up
        qs=[binom.sf(k-1,20,.05) for k in limits]
        alts=[[binom.sf(k-1,20,p) for p in SPEC["alternatives"][schema]] for k in limits]
        arr.update(reference_total=total,parameter_estimate=hat,parameter_upper=up,limit=np.asarray(limits))
    elif schema=="poisson_univariate":
        total=rng.poisson(2*n,R);hat=total/n;up=poisson_upper(total,n,delta)
        limits=[upper_count_limit("poisson",p,alpha) for p in [hat,up]]
        covered=2<=up
        qs=[poisson.sf(k-1,2) for k in limits]
        alts=[[poisson.sf(k-1,p) for p in SPEC["alternatives"][schema]] for k in limits]
        arr.update(reference_total=total,parameter_estimate=hat,parameter_upper=up,limit=np.asarray(limits))
    else:
        p=np.asarray(SPEC["nulls"][schema]["p"]);total=rng.multinomial(50*n,p,R)
        hat=total/(50*n);up=binomial_upper(total,50*n,delta/4)
        limits=[upper_count_limit("binomial",p0,alpha/4,50) for p0 in [hat,up]]
        covered=np.all(p<=up,axis=1);rows,coef=multinomial_support()
        qs=[multinomial_alarm(k,p,rows,coef) for k in limits]
        alts=[[multinomial_alarm(k,p0,rows,coef) for p0 in SPEC["alternatives"][schema]] for k in limits]
        arr.update(reference_total=total,parameter_estimate=hat,parameter_upper=up,limit=np.asarray(limits))
    q=np.asarray(qs);qa=np.asarray(alts)
    assert q.shape==(2,R) and qa.shape==(2,2,R)
    assert np.all(np.isfinite(q)) and np.all((q>0)&(q<1))
    assert np.all((qa>0)&(qa<1))
    # A direct numerical check of the mathematical implication, not an estimate of coverage.
    covered_violations=int(np.sum(covered & (q[1] > alpha+5e-13)))
    assert covered_violations==0,(schema,n,gamma)
    arr.update(null_alarm_probability=q,alternative_alarm_probability=qa,confidence_region_covers_truth=covered)
    cid=f"{schema}_n{n}_g{gamma}"
    np.savez_compressed(OUT/f"{cid}.npz",**arr)
    result=[]
    for mi,method in enumerate(SPEC["methods"]):
        arl=1/q[mi];v=int(np.sum(q[mi]>alpha+5e-13));ci=cp_interval(v,R)
        result.append({"cell":cid,"schema":schema,"reference_size":n,"gamma":gamma,"method":method,
           "replications":R,"reference_coverage":float(np.mean(covered)),"covered_reference_violations":covered_violations,
           "violation_count":v,"violation_rate":v/R,"violation_cp_low":ci[0],"violation_cp_high":ci[1],
           "arl_ratio_p05":float(np.quantile(arl/gamma,.05)),"arl_ratio_median":float(np.median(arl/gamma)),
           "arl_ratio_p95":float(np.quantile(arl/gamma,.95)),
           "alternative1_arl_median":float(np.median(1/qa[mi,0])),
           "alternative2_arl_median":float(np.median(1/qa[mi,1]))})
    return result,{"cell":cid,**details}


def cover_study():
    s=SPEC["cover"];J=s["anchors"];R=s["null_paths_per_anchor"];H=s["horizon"]
    rng0=np.random.default_rng(np.random.SeedSequence([SPEC["seed"],2,0]))
    reference_mean=float(rng0.normal(0,1/np.sqrt(s["reference_size"])))
    a=float(norm.isf(s["delta_reference"]/2)/np.sqrt(s["reference_size"]))
    offsets=np.linspace(-a,a,J);all_T=np.empty((J,3,R),dtype=np.int16)
    with np.load(ROOT/"data/banks/continuous_univariate_000.npz") as z: thresholds=z["thresholds"].copy()
    task=task_from_id(s["task"])
    for j,offset in enumerate(offsets):
        rng=np.random.default_rng(np.random.SeedSequence([SPEC["seed"],2,j+1]))
        x=rng.normal(offset,1.,(R,H,1))
        all_T[j]=run_lengths(score_paths(task,{},x),thresholds)
    means=np.minimum(all_T,H).mean(axis=2)
    epsilon=gaussian_mean_cover_radius(a,J,H)
    entries,lower=cover_lower_bounds(means,R,H,s["delta_mc"],epsilon)
    np.savez_compressed(OUT/"gaussian_cover.npz",run_lengths=all_T,anchor_offsets=offsets,
                        rmst=means,anchor_lcb=entries,uniform_lcb=lower,thresholds=thresholds)
    report={"reference_mean":reference_mean,"confidence_half_width":a,
       "confidence_interval":[reference_mean-a,reference_mean+a],"realized_truth_covered":abs(reference_mean)<=a,
       "tv_cover_radius":epsilon,"rmst_transport_penalty":(H-1)*epsilon,
       "null_paths":J*R,"observation_values":J*R*H,
       "guarantee_confidence":1-s["delta_reference"]-s["delta_mc"],
       "charts":[{"chart":name,"threshold":float(h),"minimum_anchor_rmst":float(means[:,c].min()),
                  "uniform_lcb":float(lower[c]),"eligible":bool(lower[c]>=s["gamma"])}
                  for c,(name,h) in enumerate(zip(["Shewhart_absZ","EWMA_0.10","CUSUM_0.50"],thresholds))]}
    dump(OUT/"cover_summary.json",report)
    return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");a=ap.parse_args()
    freeze()
    if not a.execute:
        print(json.dumps({"protocol":str(ROOT/"protocol_phase1.json"),"status":"frozen; execute with --execute"}));return
    if OUT.exists() and any(OUT.iterdir()):raise RuntimeError("Output already exists; inspect rather than overwrite")
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();rows=[];details=[]
    for si,schema in enumerate(SCHEMAS):
        for n in SPEC["reference_sizes"]:
            for gamma in SPEC["gammas"]:
                r,d=cell(schema,si,n,gamma);rows.extend(r);details.append(d)
        print("completed",schema,flush=True)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    cover=cover_study()
    report={"status":"complete","protocol_sha256":sha(ROOT/"protocol_phase1.json"),
       "cells":30,"reference_samples":30*SPEC["replications"],"method_evaluations":60*SPEC["replications"],
       "exact_probability_evaluations":180*SPEC["replications"],"covered_reference_violations":sum(r["covered_reference_violations"] for r in rows[::2]),
       "cover":cover,"cell_parameters":details,"elapsed_seconds":time.perf_counter()-start,
       "artifact_sha256":{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}}
    dump(OUT/"manifest.json",report);print(json.dumps({k:v for k,v in report.items() if k not in ["cell_parameters","artifact_sha256"]},indent=2))


if __name__=="__main__":main()
