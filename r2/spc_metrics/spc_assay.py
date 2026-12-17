"""Matched-null, uncensored run-length assay for the second QREI revision.

Standalone extension: imports the original implementation without altering it.
Run with: python spc_assay.py --stage all
All pseudo-random phases have distinct fixed seeds. No validation observation
is used to tune a threshold, a kernel, a learner, or a decision rule.
"""
from __future__ import annotations
import argparse, ctypes, dataclasses, json, math, sys, time, subprocess, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, binom
import joblib
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'project'
if not (ROOT/'code/rl.py').exists():
    ROOT=next((p for p in HERE.parents if (p/'code/rl.py').exists()),None)
    if ROOT is None:raise FileNotFoundError('Place this directory inside the supplied project containing code/rl.py.')
sys.path.insert(0,str(ROOT/'code'))
from rl import (Config, fit_model, solve, outcome_bin, choose_chart, query_advantage,
                automatic_posterior, reviewed_posterior, predict)
from revision_supervised import (fit_supervised, supervised_chart,
                                supervised_request, stage_values)

OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
NAMES=['Shewhart','EWMA','CUSUM','Sequential-rank EWMA']
DELTAS=np.array([.25,.5,1.,1.5,2.,3.])
GAMMAS=[100,300]
N_CAL=160000
N_NULL=200000
N_TRAIN=16000
N_PROBE=200000
N_CAMPAIGN=20000
CONCENTRATION=.8
CFG=Config()
POLICIES=['fixed','myopic_none','planning_none','planning_periodic','planning_selective']
POLICIES += [f'{a}_{k}' for a in ['RF','XGB','ANN']
             for k in ['stage_none','stage_periodic','distilled_selective']]
_LIB=None

def seed(*keys):
    return int(np.random.SeedSequence([20261204,2891,*map(int,keys)]).generate_state(1,dtype=np.uint64)[0])

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')

def kernel():
    global _LIB
    if _LIB is None:
        src=HERE/'runlength_kernel.cpp'; dll=HERE/'runlength_kernel.so'
        if not dll.exists() or dll.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(dll)],check=True)
        _LIB=ctypes.CDLL(str(dll))
        P=ctypes.POINTER(ctypes.c_double); I=ctypes.POINTER(ctypes.c_int)
        _LIB.calibrate_grid.argtypes=[ctypes.c_int,P,ctypes.c_int,ctypes.c_int,ctypes.c_uint64,I]
        _LIB.normal_lengths.argtypes=[ctypes.c_double,P,ctypes.c_int,ctypes.c_uint64,I]
    return _LIB

def lengths(delta,limits,n,s):
    limits=np.ascontiguousarray(limits,dtype=np.float64)
    out=np.zeros((4,n),np.int32)
    rc=kernel().normal_lengths(float(delta),limits.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,s,out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    if rc or not np.all(out>0): raise RuntimeError('Simulation failed; never substitute censored times.')
    return out

def quantile_discrete(x,p=.5):
    return int(np.partition(x,int(math.ceil(len(x)*p))-1)[int(math.ceil(len(x)*p))-1])

def moments(x):
    x=np.asarray(x,float); mu=x.mean(); sd=x.std(ddof=1)
    se=sd/math.sqrt(len(x))
    sorted_x=np.sort(x)
    k=int(binom.ppf(.025,len(x),.5))
    lower=sorted_x[max(k-1,0)]; upper=sorted_x[min(len(x)-k,len(x)-1)]
    return dict(n=len(x),ARL=mu,MCSE=se,lower95=mu-1.959963984540054*se,
        upper95=mu+1.959963984540054*se,SDRL=sd,MRL=quantile_discrete(x),
        MRL_lower95=int(lower),MRL_upper95=int(upper),maximum=int(x.max()),censored=0)

def protocol():
    p=dict(name='Uncensored matched-null permanent-shift assay',gamma=GAMMAS,
        null_target_multiple=1.6,deltas=DELTAS.tolist(),charts=NAMES,
        calibration_paths=N_CAL,independent_null_paths=N_NULL,
        selection_paths_per_shift=N_TRAIN,independent_probe_paths_per_shift=N_PROBE,
        independent_campaigns=N_CAMPAIGN,runs_per_campaign=CFG.horizon,
        model_config=dataclasses.asdict(CFG),cost='min(T,4*gamma)/(4*gamma) + .01*review + .005*switch',
        time_origin='Each new run resets all accumulators; a permanent shift is present at its first observation.',
        termination='Continue until the first signal. H=4*gamma is an outcome-binning scale and cost cap, not a censoring horizon.',
        regime_concentration=CONCENTRATION,
        regimes=f'{CONCENTRATION} on delta=.25 or delta=3, respectively; remaining mass spread equally over the other five shifts. Regime persistence is .95 in both concentration settings.',
        history_estimands=['Scenario-conditional: completed-run histories and contemporaneous scenario from the persistent-regime campaign.',
          'Common-history probe: uniform run boundary across the same campaigns; next independent probe shift is externally set and does not change chart-choice weights.',
          'Null probe: same frozen-history chart-choice weights, evaluated on independent in-control trajectories; not an all-in-control campaign.'],
        uncertainty='First-order Monte Carlo standard error from probe covariance plus campaign-cluster variability of selection weights; conditional on frozen calibration and fitted models.',
        rank='Exact marginal simulation by independent uniform sequential ranks. A stationary continuous whole-run shift does not alter this chart law.',
        coupling='Gaussian trajectories shared across Shewhart, EWMA, CUSUM. Independent exact marginal sequential-rank stream; paired policy calculations use this declared coupling.',
        no_retuning=True)
    dump(OUT/'protocol.json',p)

def calibrate():
    grids={100:{1:(2.20,2.50),2:(3.7,4.3),3:(2.20,2.55)},
           300:{1:(2.65,2.95),2:(4.75,5.4),3:(2.55,2.95)}}
    allrows=[]
    for g in GAMMAS:
        target=1.6*g; limits=[float(norm.isf(1/(2*target)))]
        saved={}
        for c in [1,2,3]:
            grid=np.linspace(*grids[g][c],121)
            out=np.empty((len(grid),N_CAL),np.int32)
            rc=kernel().calibrate_grid(c,grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(grid),N_CAL,seed(1,g,c),out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
            if rc: raise RuntimeError('Unfinished calibration path')
            mu=out.mean(1)
            if not (mu[0]<target<mu[-1]): raise RuntimeError('Calibration grid does not bracket target')
            h=float(np.interp(target,mu,grid)); limits.append(h)
            saved[f'grid_{c}']=grid;saved[f'mean_{c}']=mu
            print('calibrated',g,NAMES[c],h,flush=True)
        np.savez_compressed(OUT/f'calibration_grid_{g}.npz',**saved)
        dump(OUT/f'limits_{g}.json',dict(gamma=g,target=target,limits=limits))
        t=lengths(0.,limits,N_NULL,seed(2,g))
        np.savez_compressed(OUT/f'null_{g}.npz',T=t)
        rows=[]
        for c in range(4):
            row=dict(gamma=g,target=target,chart=NAMES[c],limit=limits[c],**moments(t[c]))
            # Independent finite-sample restricted-mean Hoeffding certificate.
            # Simultaneous one-sided family over 2 gammas x 4 charts.
            H=4*g
            lower=float(np.minimum(t[c],H).mean()-(H-1)*math.sqrt(math.log(8/.05)/(2*N_NULL)))
            row.update(restricted_mean=float(np.minimum(t[c],H).mean()),ARL_lower_Hoeffding=lower,
                       qualified=lower>=g)
            rows.append(row)
        if not all(r['qualified'] for r in rows):raise RuntimeError('Qualification failed; no retuning')
        allrows.extend(rows)
        print('independent null',g,[(r['chart'],round(r['ARL'],3),round(r['MCSE'],3)) for r in rows],flush=True)
    pd.DataFrame(allrows).to_csv(OUT/'null_fixed.csv',index=False)

def prepare_and_fit():
    for g in GAMMAS:
        limits=json.loads((OUT/f'limits_{g}.json').read_text())['limits']; H=4*g
        train=np.stack([lengths(d,limits,N_TRAIN,seed(3,g,i)) for i,d in enumerate(DELTAS)])
        meta={'H':H,'certified':[True]*4,'gamma':g,'scenario_names':DELTAS.tolist()}
        model=fit_model(np.minimum(train,H+1),meta,CFG)
        if CONCENTRATION!=.8:
            S=len(DELTAS)
            weights=np.full((2,S),(1-CONCENTRATION)/(S-1))
            weights[0,0]=CONCENTRATION;weights[1,-1]=CONCENTRATION
            model['weights']=weights
            model['O']=np.einsum('zs,sco->coz',weights,model['scenario_O'])
            model['K']=np.einsum('zs,sco,sy->coyz',weights,model['scenario_O'],model['channel'])
            model['cost']=np.einsum('zs,sc->cz',weights,model['scenario_cost'])
        plans={m:solve(model,CFG,m) for m in ['none','periodic','selective']}
        tosave={f'model_{k}':v for k,v in model.items()}
        for mode,plan in plans.items():
            for k,v in plan.items():tosave[f'{mode}_{k}']=v
        np.savez_compressed(OUT/f'model_{g}.npz',**tosave)
        np.savez_compressed(OUT/f'selection_{g}.npz',T=train)
        print('fitting supervised',g,'cost',model['cost'].tolist(),flush=True)
        fitted=fit_supervised(model,CFG,seed=int(seed(4,g)%(2**32-1)),plan=plans['selective'])
        joblib.dump(fitted,OUT/f'learners_{g}.joblib',compress=3)
        dump(OUT/f'learning_diagnostics_{g}.json',fitted['diagnostics'])
        print('frozen learners',g,flush=True)

def load(g):
    with np.load(OUT/f'model_{g}.npz') as z:
        model={k[6:]:z[k] for k in z.files if k.startswith('model_')}
        plans={m:{k:z[f'{m}_{k}'] for k in ['Q','V']} for m in ['none','periodic','selective']}
    return model,plans,joblib.load(OUT/f'learners_{g}.joblib')

def campaign(g):
    model,plans,fitted=load(g); M=N_CAMPAIGN; N=CFG.horizon; S=len(DELTAS); C=4; H=4*g
    gen=np.random.default_rng(seed(5,g)); limits=json.loads((OUT/f'limits_{g}.json').read_text())['limits']
    z=np.zeros((M,N),np.int8); z[:,0]=gen.random(M)<CFG.initial_belief
    for k in range(1,N):z[:,k]=np.where(gen.random(M)<CFG.stay,z[:,k-1],1-z[:,k-1])
    scenario=(gen.random((M,N,1))>np.cumsum(model['weights'],axis=1)[z]).sum(2).clip(0,S-1)
    answer=(gen.random((M,N,1))>np.cumsum(model['channel'],axis=1)[scenario]).sum(2).clip(0,S)
    potential=np.empty((M,N,C),np.int32)
    for s,delta in enumerate(DELTAS):
        mask=scenario==s
        potential[mask]=lengths(delta,limits,int(mask.sum()),seed(6,g,s)).T
        print('fresh campaign paths',g,float(delta),int(mask.sum()),flush=True)
    np.savez_compressed(OUT/f'campaign_potential_{g}.npz',scenario=scenario,state=z,answer=answer,T=potential)
    choices_all=[]; query_all=[]; time_all=[]; summary=[]
    fixed=int(model['cost'].mean(1).argmin())
    for policy in POLICIES:
        b=np.full(M,CFG.initial_belief); prev=np.full(M,C,int); tokens=np.full(M,CFG.budget,int)
        choices=np.zeros((M,N),np.int8); queries=np.zeros((M,N),bool); ts=np.zeros((M,N),np.int32)
        cost=np.zeros(M); switches=np.zeros(M,int)
        for k in range(N):
            n=N-k
            if policy=='fixed': c=np.full(M,fixed,int)
            elif policy=='myopic_none':c=stage_values(model,CFG,b,prev).argmin(1)
            elif policy.startswith('planning_'):c=choose_chart(model,plans[policy[9:]],n,tokens,prev,b)
            else:
                alg,kind=policy.split('_',1)
                c=supervised_chart(fitted,alg,model,CFG,b,n,tokens,prev,distilled=kind=='distilled_selective')
            t=potential[np.arange(M),k,c]; o=outcome_bin(t,H)
            if policy=='planning_selective':
                q=(tokens>0)&(n>1)&(query_advantage(model,plans['selective'],CFG,n,tokens,c,o,b)>0)
            elif policy.endswith('distilled_selective'):
                q=supervised_request(fitted,policy.split('_',1)[0],model,CFG,b,n,tokens,c,o)
            elif policy.endswith('periodic'):q=(tokens>0)&(n>1)&(k%6==0)
            else:q=np.zeros(M,bool)
            post=automatic_posterior(model,b,c,o)
            if q.any():post[q]=reviewed_posterior(model,b[q],c[q],o[q],answer[q,k])
            b=predict(post,CFG.stay)
            switched=(prev!=C)&(prev!=c)
            cost+=np.minimum(t,H)/H+CFG.review_cost*q+CFG.switch_cost*switched
            switches+=switched;tokens-=q;prev=c
            choices[:,k]=c;queries[:,k]=q;ts[:,k]=t
        if queries.sum(1).max()>CFG.budget or queries[:,-1].any():raise AssertionError('Review-budget error')
        choices_all.append(choices);query_all.append(queries);time_all.append(ts)
        for j in range(M):summary.append(dict(gamma=g,policy=policy,campaign=j,cost=cost[j],
            requests=int(queries[j].sum()),switches=int(switches[j]),ARL_campaign=ts[j].mean()))
        print('replay',g,policy,'cost',round(float(cost.mean()),6),'reviews',round(float(queries.sum(1).mean()),5),flush=True)
    np.savez_compressed(OUT/f'campaign_decisions_{g}.npz',policies=POLICIES,scenario=scenario,
        choices=np.stack(choices_all),queries=np.stack(query_all),T=np.stack(time_all))
    pd.DataFrame(summary).to_csv(OUT/f'campaign_summary_{g}.csv',index=False)

def probes():
    rows=[]
    for g in GAMMAS:
        limits=json.loads((OUT/f'limits_{g}.json').read_text())['limits']
        # A common exact rank stream enforces the pathwise invariance across
        # constant location shifts; it remains independent of all histories.
        # The null sample is valid for every delta by the rank invariance law.
        with np.load(OUT/f'null_{g}.npz') as z:rank_reference=z['T'][3].copy()
        if len(rank_reference)!=N_PROBE:raise RuntimeError('Rank probe size differs from null stream')
        tt=[]
        for s,d in enumerate(DELTAS):
            t=lengths(d,limits,N_PROBE,seed(7,g,s));tt.append(t)
            t[3]=rank_reference
            for c,name in enumerate(NAMES):rows.append(dict(gamma=g,delta=d,chart=name,**moments(t[c])))
            print('probe',g,d,[(NAMES[c],round(float(t[c].mean()),3)) for c in range(4)],flush=True)
        np.savez_compressed(OUT/f'probes_{g}.npz',T=np.stack(tt))
    pd.DataFrame(rows).to_csv(OUT/'fixed_shift_metrics.csv',index=False)

def null_campaign():
    rows=[]
    M=2000; N=CFG.horizon; C=4
    for g in GAMMAS:
        model,plans,fitted=load(g); H=4*g
        limits=json.loads((OUT/f'limits_{g}.json').read_text())['limits']
        potential=lengths(0.,limits,M*N,seed(8,g)).T.reshape(M,N,C)
        # The six-class training vocabulary contains only nonzero shifts.
        # Hence this null deployment check explicitly supplies missing review
        # responses, not fabricated null labels outside the fitted channel.
        missing=model['channel'].shape[1]-1
        fixed=int(model['cost'].mean(1).argmin())
        for policy in POLICIES:
            b=np.full(M,CFG.initial_belief); prev=np.full(M,C,int); tokens=np.full(M,CFG.budget,int)
            times=np.zeros((M,N),np.int32);requests=np.zeros((M,N),bool);choices=np.zeros((M,N),np.int8)
            for k in range(N):
                n=N-k
                if policy=='fixed': c=np.full(M,fixed,int)
                elif policy=='myopic_none':c=stage_values(model,CFG,b,prev).argmin(1)
                elif policy.startswith('planning_'):c=choose_chart(model,plans[policy[9:]],n,tokens,prev,b)
                else:
                    alg,kind=policy.split('_',1)
                    c=supervised_chart(fitted,alg,model,CFG,b,n,tokens,prev,distilled=kind=='distilled_selective')
                t=potential[np.arange(M),k,c];o=outcome_bin(t,H)
                if policy=='planning_selective':
                    q=(tokens>0)&(n>1)&(query_advantage(model,plans['selective'],CFG,n,tokens,c,o,b)>0)
                elif policy.endswith('distilled_selective'):
                    q=supervised_request(fitted,policy.split('_',1)[0],model,CFG,b,n,tokens,c,o)
                elif policy.endswith('periodic'):q=(tokens>0)&(n>1)&(k%6==0)
                else:q=np.zeros(M,bool)
                post=automatic_posterior(model,b,c,o)
                if q.any():post[q]=reviewed_posterior(model,b[q],c[q],o[q],np.full(q.sum(),missing,int))
                b=predict(post,CFG.stay);tokens-=q;prev=c
                times[:,k]=t;requests[:,k]=q;choices[:,k]=c
            avg=times.mean(1);mu=avg.mean();se=avg.std(ddof=1)/math.sqrt(M)
            row=dict(gamma=g,policy=policy,ARL=float(mu),cluster_MCSE=float(se),
                lower95=float(mu-1.959963984540054*se),upper95=float(mu+1.959963984540054*se),
                SDRL=float(times.std(ddof=1)),MRL=quantile_discrete(times.ravel()),
                n_campaigns=M,n_runs=M*N,requests_per_campaign=float(requests.sum(1).mean()),
                feedback='all requested responses missing',censored=0)
            for c in range(C):row[f'share_{c}']=float((choices==c).mean())
            rows.append(row)
        print('all-null deployment check',g,'completed',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'null_campaign_check.csv',index=False)

def mixture_metrics(t,counts,denominator):
    # Counts/denominator are whole-campaign cluster records. Probe paths are
    # independent of these histories. There is no weighted-median shortcut.
    w=counts.sum(0)/denominator.sum(); mu=t.mean(1); second=(t.astype(float)**2).mean(1)
    mean=float(w@mu); var=float(w@second-mean*mean)
    influence=(counts@mu-mean*denominator)/denominator.mean()
    history_var=influence.var(ddof=1)/len(counts)
    probe_var=(w@t).var(ddof=1)/t.shape[1]
    se=math.sqrt(max(0,history_var+probe_var))
    size=int(t.max())+1
    cdf=np.array([np.bincount(x,minlength=size).cumsum()/len(x) for x in t])
    mixture=w@cdf
    mrl=int(np.searchsorted(mixture,.5,side='left'))
    return dict(ARL=mean,MCSE=se,lower95=mean-1.959963984540054*se,upper95=mean+1.959963984540054*se,
        SDRL=math.sqrt(max(0,var)),MRL=mrl,history_MCSE=math.sqrt(history_var),probe_MCSE=math.sqrt(probe_var),
        history_runs=int(denominator.sum()),probe_paths_per_chart=t.shape[1],
        **{f'share_{c}':float(w[c]) for c in range(4)})

def summarize():
    mixture_rows=[]; realized=[]; weights=[]; contrasts=[]
    for g in GAMMAS:
        with np.load(OUT/f'campaign_decisions_{g}.npz') as z:
            cs=z['choices'];ss=z['scenario'];times=z['T']
        with np.load(OUT/f'null_{g}.npz') as z:null=z['T']
        with np.load(OUT/f'probes_{g}.npz') as z:pro=z['T']
        M,N=ss.shape
        for pi,policy in enumerate(POLICIES):
            common=np.stack([(cs[pi]==c).sum(1) for c in range(4)],axis=1)
            denom=np.full(M,N)
            mixture_rows.append(dict(gamma=g,policy=policy,estimand='common_history',delta=0.,
                **mixture_metrics(null,common,denom)))
            for s,d in enumerate(DELTAS):
                scenario_mask=ss==s
                count=np.stack([((cs[pi]==c)&scenario_mask).sum(1) for c in range(4)],axis=1)
                den=scenario_mask.sum(1)
                for estimand,counts,denominator in [('common_history',common,denom),('scenario_conditional',count,den)]:
                    mixture_rows.append(dict(gamma=g,policy=policy,estimand=estimand,delta=d,
                        **mixture_metrics(pro[s],counts,denominator)))
                vals=times[pi][scenario_mask]; mu=vals.mean()
                numerator=(times[pi]*scenario_mask).sum(1)
                infl=(numerator-mu*den)/den.mean();se=infl.std(ddof=1)/math.sqrt(M)
                realized.append(dict(gamma=g,policy=policy,delta=d,ARL=float(mu),cluster_MCSE=float(se),
                    SDRL=float(vals.std(ddof=1)),MRL=quantile_discrete(vals),n_runs=len(vals),n_campaigns=M))
                for c in range(4):weights.append(dict(gamma=g,policy=policy,delta=d,chart=NAMES[c],
                    share=float(count[:,c].sum()/den.sum())))
        # Direct, paired campaign differences preserve the entire adaptive
        # history. These are MC contrasts, conditional on fitted models.
        sel=POLICIES.index('planning_selective')
        for pi,policy in enumerate(POLICIES):
            if pi==sel:continue
            for s,d in enumerate(DELTAS):
                mask=ss==s;den=mask.sum(1)
                difference=((times[sel].astype(float)-times[pi])*mask).sum(1)
                mean=difference.sum()/den.sum()
                influence=(difference-mean*den)/den.mean()
                se=influence.std(ddof=1)/math.sqrt(M)
                contrasts.append(dict(gamma=g,delta=d,comparator=policy,difference=float(mean),MCSE=float(se),
                    lower95=float(mean-1.959963984540054*se),upper95=float(mean+1.959963984540054*se)))
    pd.DataFrame(mixture_rows).to_csv(OUT/'policy_mixture_metrics.csv',index=False)
    pd.DataFrame(realized).to_csv(OUT/'realized_policy_metrics.csv',index=False)
    pd.DataFrame(weights).to_csv(OUT/'scenario_selection_shares.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_ARL_contrasts.csv',index=False)
    benchmarks=[]
    for g in GAMMAS:
        h=json.loads((OUT/f'limits_{g}.json').read_text())['limits'][0]
        for d in np.r_[0.,DELTAS]:
            p=norm.sf(h-d)+norm.cdf(-h-d)
            benchmarks.append(dict(gamma=g,delta=float(d),ARL_exact=1/p,SDRL_exact=math.sqrt(1-p)/p,
                MRL_exact=int(math.ceil(math.log(.5)/math.log1p(-p)))))
    pd.DataFrame(benchmarks).to_csv(OUT/'shewhart_exact.csv',index=False)
    print('All metric summaries saved.',flush=True)

def main():
    global OUT,CONCENTRATION
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','calibrate','fit','campaign','probes','nullcheck','summarize'],default='all')
    parser.add_argument('--concentration',type=float,choices=[.8,.95],default=.8)
    args=parser.parse_args();CONCENTRATION=args.concentration
    if CONCENTRATION!=.8:
        base=HERE/'results';OUT=HERE/'results_c095';OUT.mkdir(exist_ok=True)
        for pattern in ['limits_*.json','null_*.npz','calibration_grid_*.npz','null_fixed.csv',
                        'probes_*.npz','fixed_shift_metrics.csv']:
            for p in base.glob(pattern):shutil.copy2(p,OUT/p.name)
    protocol()
    for stage,fn in [('calibrate',calibrate),('fit',prepare_and_fit),('campaign',lambda:[campaign(g) for g in GAMMAS]),
                     ('probes',probes),('nullcheck',null_campaign),('summarize',summarize)]:
        if args.stage in ['all',stage]:
            tick=time.time();fn();print('stage completed',stage,'seconds',round(time.time()-tick,2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
