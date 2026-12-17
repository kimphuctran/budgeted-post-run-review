"""Independent sensitivity to approximately matched null ARLs.

The original study and its frozen sources are never altered. The two
memoryless attribute charts use a frozen randomized boundary with analytically
known null hazard. All other charts use deterministic calibration-only limits.
Every outcome, mismatch and certification rejection is retained.
"""
from __future__ import annotations
import argparse, dataclasses, datetime, hashlib, json, math, os, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, poisson, norm
from charts import task_from_id, chart_names, parameters, generate_paths, score_paths, run_lengths, fit_threshold, model_fingerprint
from rl import Config, fit_model, solve
from expanded_replay import draw_tape, replay_policy, factorized_model
from expanded_study import policy_fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/matched_arl'
SCHEMAS=['continuous_univariate','binomial_univariate','poisson_univariate','continuous_multivariate','multinomial_multivariate']
TASKS=[f'{s}_{j:03d}' for s in SCHEMAS for j in [0,4]]
POLICIES=['planning_no_review','selective_joint','periodic_joint','selective_factorized']
PAIRS=[('selective_joint','planning_no_review'),('selective_joint','periodic_joint'),('selective_joint','selective_factorized')]
PORTFOLIOS=['original_limits','matched_limits']
SETTINGS=[{'name':'nominal','environment':{}},{'name':'persistence_0p5','environment':{'stay':.5}}]
N_CAL=4096;N_CERT=8192;N_MATCH=4096;N_SELECT=384;N_TEST=768;N_CAMPAIGNS=10000
CHUNK=128;FAMILY=32;DELTA=.05

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def seed(tid,phase,scenario=0):
    return int.from_bytes(hashlib.sha256(f'QREI-matched-arl-20261030:{tid}:{phase}:{scenario}'.encode()).digest()[:8],'little')
def rng(tid,phase,scenario=0):return np.random.default_rng(seed(tid,phase,scenario))
def save_npz(path,**payload):
    temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**payload)
    with open(temp,'rb') as f:os.fsync(f.fileno())
    os.replace(temp,path)

def specification():
    return {'study':'Approximate ARL-matching sensitivity; explicitly separate from the original minimum-ARL experiment',
      'tasks':TASKS,'target_null_mean_multiple':1.5,'null_calibration_paths':N_CAL,'null_calibration_horizon_multiple':12,
      'null_certification_paths':N_CERT,'null_certification_horizon_multiple':4,'certificate_family_size':FAMILY,'certificate_family_error':DELTA,
      'null_matching_assessment_paths':N_MATCH,'null_matching_assessment_horizon_multiple':20,
      'selection_paths_per_scenario':N_SELECT,'assessment_paths_per_scenario':N_TEST,'alternative_horizon_multiple':3,
      'alternative_scenarios':4,'chunk_size':CHUNK,'campaigns_per_task_law':N_CAMPAIGNS,
      'portfolios':PORTFOLIOS,'policies':POLICIES,'cost_contrasts':PAIRS,'settings':SETTINGS,'config':dataclasses.asdict(Config()),
      'reference_fits':'Reuse original frozen reference models exactly; no refit, including PCA and nearest-neighbour references.',
      'randomized_boundary':'Binomial and Poisson ExactTail only: P0(S>h)+rho*P0(S=h)=1/(1.5*gamma); independent U at each observation. Boundary membership is stored as integer counts. Poisson mass beyond tabulation is included by its exact survival function and alarms with probability one.',
      'other_limits':'Deterministic binary-search fit from calibration scores to mean min(T,12gamma)=1.5gamma; discrete overshoot retained.',
      'original_portfolio':'Original limits and certificate masks reused; new selection/assessment paths shared with the matched portfolio. Original policies are refitted on these new selection paths.',
      'independence':'Distinct SHA256 seed namespaces for null calibration, certification, matching assessment, alternative selection, assessment, randomized-boundary coins, and campaign tapes. Source protocol is frozen before any new simulated paths. Chart limits freeze before certification; complete policy tables freeze before alternative assessment and tapes.',
      'seed_rule':'first8SHA256bytes little endian of QREI-matched-arl-20261030:{task}:{phase}:{scenario}',
      'null_uncertainty':'Normal Monte Carlo intervals for the independent matching mean of min(T,20gamma), pointwise95 and Bonferroni95 over32chart estimates. No finite-horizon mean is labelled an exact ARL. Randomized ExactTail ARLs are analytically known under the specified null.',
      'campaign_uncertainty':'Paired conditional normal Monte Carlo intervals. Aggregate contrasts equal-weight10fixedtasks. Bonferroni across12aggregate cost contrasts (2portfolios x2laws x3comparators); task-level and schema-level intervals descriptive unadjusted.',
      'selection_rules':'No retuning from certificate/matching/test results. Uncertified matched charts excluded. A wholly empty portfolio is recorded and its policy comparison omitted rather than replaced by a favourable task.',
      'query_tie_tolerance':1e-12,'scope':'No human-participant data, industrial-site inference, equal-ARL efficiency dominance, or fresh reference-fit uncertainty.'}

def prepare():
    path=ROOT/'protocol_matched_arl.json';spec=specification()
    if path.exists():
        old=json.loads(path.read_text())
        if old['specification']!=json.loads(json.dumps(spec)):raise RuntimeError('Frozen matching protocol differs')
        for name,digest in old['source_sha256'].items():
            if sha(ROOT/'code'/name)!=digest:raise RuntimeError('Frozen source changed: '+name)
    else:
        write_json(path,{'created_utc':utc(),'specification':spec,'source_sha256':{n:sha(ROOT/'code'/n) for n in ['matched_arl_study.py','charts.py','rl.py','expanded_replay.py','expanded_kernel.cpp']}})
    return path

def exact_tail_rule(task,original_h):
    if task.schema not in ('binomial_univariate','poisson_univariate'):return None
    par=parameters(task)
    if task.schema=='binomial_univariate':
        law=binom(par['n'],par['p0']);k=np.arange(par['n']+1);tail=0.0
    else:
        law=poisson(par['mu0']);K=int(law.ppf(1-1e-14))+8;k=np.arange(K+1);tail=float(law.sf(K))
    s=-np.minimum(law.logcdf(k),law.logsf(k-1));mass=law.pmf(k)
    desired=1/(1.5*task.gamma)
    choices=[]
    for boundary in np.unique(s):
        above=float(mass[s>boundary].sum()+tail);equal=float(mass[s==boundary].sum())
        if above<=desired<=above+equal:
            rho=(desired-above)/equal
            choices.append((float(boundary),float(rho),above,equal))
    if len(choices)!=1:raise AssertionError(('Randomized boundary not unique',task.task_id,choices))
    h,rho,above,equal=choices[0]
    lut=np.where(s>h,1.,np.where(s==h,rho,0.))
    original_hazard=float(mass[s>original_h].sum()+tail)
    achieved=float((mass*lut).sum()+tail)
    assert 0<=rho<=1 and abs(achieved-desired)<1e-14
    assert np.all(s[k>=k[-1]-1]>h) if task.schema=='poisson_univariate' else True
    return {'boundary_score':h,'boundary_probability':rho,'boundary_counts':k[s==h].tolist(),
            'always_alarm_counts':k[s>h].tolist(),'probability_lut':lut.tolist(),'table_max_count':int(k[-1]),
            'tabulation_residual_mass':tail,'null_strict_tail_mass':above,'null_boundary_mass':equal,
            'target_hazard':desired,'verified_hazard':achieved,'exact_null_arl':1/achieved,
            'original_threshold':float(original_h),'original_exact_hazard':original_hazard,'original_exact_null_arl':1/original_hazard}

def randomized_lengths(scores,limits,x,coin_rng,rule):
    out=run_lengths(scores,limits)
    if rule is not None:
        y=np.asarray(x[:,:,0],dtype=int);lut=np.asarray(rule['probability_lut'])
        # Poisson residual counts above the tabulation always exceed the boundary.
        probs=lut[np.minimum(y,len(lut)-1)]
        mask=coin_rng.random(y.shape)<probs
        out[0]=np.where(mask.any(axis=1),mask.argmax(axis=1)+1,y.shape[1]+1)
    return out

def paired_banks(task,reference,old_limits,new_limits,rule,phase,n,horizon,scenario=None):
    gen=rng(task.task_id,phase,0 if scenario is None else scenario)
    coins=rng(task.task_id,phase+'_coins',0 if scenario is None else scenario)
    old=[];new=[]
    for offset in range(0,n,CHUNK):
        x=generate_paths(task,min(CHUNK,n-offset),horizon,gen,scenario)
        scores=score_paths(task,reference,x)
        old.append(run_lengths(scores,old_limits))
        new.append(randomized_lengths(scores,new_limits,x,coins,rule))
    return np.concatenate(old,axis=1),np.concatenate(new,axis=1)

def calibrate(task,reference,original_limits,rule):
    horizon=12*task.gamma;C=len(original_limits)
    gen=rng(task.task_id,'null_calibration')
    with tempfile.TemporaryDirectory(prefix='qrei_matched_cal_') as temp:
        scores=np.lib.format.open_memmap(Path(temp)/'scores.npy',mode='w+',dtype=np.float64,shape=(C,N_CAL,horizon))
        for offset in range(0,N_CAL,CHUNK):
            x=generate_paths(task,min(CHUNK,N_CAL-offset),horizon,gen)
            scores[:,offset:offset+len(x),:]=score_paths(task,reference,x)
        scores.flush()
        limits=np.asarray([rule['boundary_score'] if c==0 and rule is not None else fit_threshold(scores[c],horizon,1.5*task.gamma) for c in range(C)])
        # Scores and integer counts are replayed from the same calibration RNG for
        # reporting only; no additional threshold fit uses the randomized coins.
        del scores
    old_T,new_T=paired_banks(task,reference,original_limits,limits,rule,'null_calibration',N_CAL,horizon)
    return limits,old_T,new_T

def fit_policies(selection,meta,cfg):
    model=fit_model(selection,meta,cfg);factor=factorized_model(model)
    return [('planning_no_review',model,solve(model,cfg,'none'),'none'),
            ('selective_joint',model,solve(model,cfg,'selective'),'selective'),
            ('periodic_joint',model,solve(model,cfg,'periodic'),'periodic'),
            ('selective_factorized',factor,solve(factor,cfg,'selective'),'selective')]

def run_task(tid):
    start=time.perf_counter();task=task_from_id(tid);dest=OUT/'tasks'/tid
    dest.mkdir(parents=True,exist_ok=True);manifest=dest/'manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text())
        for name,digest in m['files_sha256'].items():
            if sha(dest/name)!=digest:raise RuntimeError('Completed output hash mismatch: '+str(dest/name))
        return m
    source=ROOT/'data/banks'/f'{tid}.npz';original_meta=json.loads(source.with_suffix('.json').read_text())
    with np.load(source,allow_pickle=False) as z:
        reference={k[6:]:z[k] for k in z.files if k.startswith('model_')};old_limits=z['thresholds']
    assert model_fingerprint(reference)==original_meta['model_sha256']
    rule=exact_tail_rule(task,old_limits[0])
    new_limits,cal_old,cal_new=calibrate(task,reference,old_limits,rule)
    write_json(dest/'frozen_limits.json',{'created_utc':utc(),'frozen_before_certification':True,'task_id':tid,
               'original_bank_sha256':sha(source),'reference_model_sha256':model_fingerprint(reference),
               'original_limits':old_limits.tolist(),'matched_limits':new_limits.tolist(),'randomized_exact_tail':rule,
               'calibration_restricted_means_original':np.minimum(cal_old,12*task.gamma).mean(1).tolist(),
               'calibration_restricted_means_matched':np.minimum(cal_new,12*task.gamma).mean(1).tolist()})
    cert_old,cert_new=paired_banks(task,reference,old_limits,new_limits,rule,'null_certification',N_CERT,4*task.gamma)
    cert_mean=np.minimum(cert_new,4*task.gamma).mean(1)
    radius=(4*task.gamma-1)*math.sqrt(math.log(FAMILY/DELTA)/(2*N_CERT))
    lcb=np.maximum(1,cert_mean-radius);eligible=lcb>=task.gamma
    write_json(dest/'certificate.json',{'created_utc':utc(),'means':cert_mean.tolist(),'radius':radius,'lcb':lcb.tolist(),
               'certified':eligible.tolist(),'delta_per_chart':DELTA/FAMILY,'no_retuning':True})
    match_old,match_new=paired_banks(task,reference,old_limits,new_limits,rule,'null_matching_assessment',N_MATCH,20*task.gamma)
    save_npz(dest/'null_banks.npz',calibration_original_T=cal_old,calibration_matched_T=cal_new,
             certificate_original_T=cert_old,certificate_matched_T=cert_new,
             matching_original_T=match_old,matching_matched_T=match_new)
    selection_old=[];selection_new=[]
    for s in range(4):
        a,b=paired_banks(task,reference,old_limits,new_limits,rule,'alternative_selection',N_SELECT,3*task.gamma,s)
        selection_old.append(a);selection_new.append(b)
    selections=[np.stack(selection_old),np.stack(selection_new)];cfg=Config()
    metas=[dict(original_meta),dict(original_meta)]
    metas[1].update(thresholds=new_limits.tolist(),certified=eligible.tolist(),lcb=lcb.tolist(),
                    randomized_exact_tail=rule,matching_protocol_sha256=sha(ROOT/'protocol_matched_arl.json'))
    fitted={};model_payload={}
    for port,selection,meta in zip(PORTFOLIOS,selections,metas):
        if not any(meta['certified']):continue
        fitted[port]=fit_policies(selection,meta,cfg)
        for name,model,plan,mode in fitted[port]:
            for key in ['O','K','cost','feasible']:
                model_payload[f'{port}__{name}__{key}']=model[key]
            for key in ['V','Q']:model_payload[f'{port}__{name}__{key}']=plan[key]
    save_npz(dest/'frozen_models.npz',**model_payload)
    write_json(dest/'frozen_policy_registry.json',{'created_utc':utc(),'frozen_before_alternative_assessment_and_tapes':True,
               'policy_sha256':{p:policy_fingerprint(v,cfg) for p,v in fitted.items()},
               'archive_sha256':sha(dest/'frozen_models.npz'),'config':dataclasses.asdict(cfg),
               'selection_hashes':{p:hashlib.sha256(np.ascontiguousarray(s).tobytes()).hexdigest() for p,s in zip(PORTFOLIOS,selections)}})
    assessment_old=[];assessment_new=[]
    for s in range(4):
        a,b=paired_banks(task,reference,old_limits,new_limits,rule,'alternative_assessment',N_TEST,3*task.gamma,s)
        assessment_old.append(a);assessment_new.append(b)
    assessments=[np.stack(assessment_old),np.stack(assessment_new)]
    save_npz(dest/'alternative_banks.npz',selection_original_T=selections[0],selection_matched_T=selections[1],
             assessment_original_T=assessments[0],assessment_matched_T=assessments[1])
    for spec in SETTINGS:
        base=fitted['original_limits'][0][1]
        tape=draw_tape(base,cfg,assessments[0],N_CAMPAIGNS,seed(tid,'campaign_'+spec['name']),spec['environment'])
        payload={'portfolio_names':np.asarray(list(fitted)),'policy_names':np.asarray(POLICIES),'task_id':np.asarray(tid),
                 'setting':np.asarray(spec['name']),'seed':np.asarray(seed(tid,'campaign_'+spec['name']),dtype=np.uint64)}
        for port,assessment in zip(PORTFOLIOS,assessments):
            if port not in fitted:continue
            values=[replay_policy(model,plan,cfg,assessment,tape,mode) for name,model,plan,mode in fitted[port]]
            for key in ['cost','detection_cost','reviews','switches','brier']:
                a=np.stack([v[key] for v in values]);payload[f'{port}__{key}']=a.astype(np.int8) if key in ['reviews','switches'] else a
        save_npz(dest/(spec['name']+'.npz'),**payload)
    files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='manifest.json'}
    info={'task_id':tid,'completed_utc':utc(),'elapsed_seconds':time.perf_counter()-start,
          'candidate_count':len(old_limits),'matched_certified_count':int(eligible.sum()),
          'empty_matched_portfolio':not eligible.any(),'files_sha256':files,'complete':True}
    write_json(manifest,info);return info

def summarize():
    null_rows=[];policy_rows=[];task_contrasts=[];original_exact=[];diffs={}
    for tid in TASKS:
        task=task_from_id(tid);dest=OUT/'tasks'/tid;frozen=json.loads((dest/'frozen_limits.json').read_text());cert=json.loads((dest/'certificate.json').read_text())
        rule=frozen['randomized_exact_tail']
        if rule is not None:
            original_exact.append({'task_id':tid,'gamma':task.gamma,'chart':'ExactTail',
               'original_exact_null_arl':rule['original_exact_null_arl'],'original_arl_over_gamma':rule['original_exact_null_arl']/task.gamma,
               'matched_exact_null_arl':rule['exact_null_arl'],'boundary_probability':rule['boundary_probability'],
               'boundary_counts':','.join(str(x) for x in rule['boundary_counts'])})
        with np.load(dest/'null_banks.npz',allow_pickle=False) as z:
            for port,prefix in zip(PORTFOLIOS,['original','matched']):
                t=z[f'matching_{prefix}_T'];y=np.minimum(t,20*task.gamma)
                for c,name in enumerate(chart_names(task)):
                    mean=float(y[c].mean());se=float(y[c].std(ddof=1)/np.sqrt(N_MATCH));q=norm.ppf(1-.05/(2*FAMILY))
                    null_rows.append({'task_id':tid,'schema':task.schema,'gamma':task.gamma,'portfolio':port,'chart':name,'chart_index':c,
                       'target_arl':1.5*task.gamma,'restricted_mean':mean,'restricted_mean_over_target':mean/(1.5*task.gamma),'mc_se':se,
                       'mc95_low':mean-1.959963984540054*se,'mc95_high':mean+1.959963984540054*se,
                       'family95_low':mean-q*se,'family95_high':mean+q*se,'right_censored_fraction':float((t[c]>20*task.gamma).mean()),
                       'certificate_lcb':cert['lcb'][c] if port=='matched_limits' else float('nan'),
                       'certified':cert['certified'][c] if port=='matched_limits' else True})
        for spec in SETTINGS:
            with np.load(dest/(spec['name']+'.npz'),allow_pickle=False) as z:
                for port in PORTFOLIOS:
                    if port+'__cost' not in z:continue
                    vals={key:z[port+'__'+key] for key in ['cost','detection_cost','reviews','switches','brier']}
                    for ip,name in enumerate(POLICIES):
                        policy_rows.append({'task_id':tid,'schema':task.schema,'gamma':task.gamma,'portfolio':port,'setting':spec['name'],'policy':name,
                                            **{k:float(v[ip].mean()) for k,v in vals.items()}})
                    for name,base in PAIRS:
                        d=vals['cost'][POLICIES.index(name)]-vals['cost'][POLICIES.index(base)]
                        est=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
                        task_contrasts.append({'task_id':tid,'schema':task.schema,'gamma':task.gamma,'portfolio':port,'setting':spec['name'],
                           'policy':name,'comparator':base,'estimate':est,'mc_se':se,'mc95_low':est-1.959963984540054*se,'mc95_high':est+1.959963984540054*se})
                        diffs.setdefault((port,spec['name'],name,base),[]).append(d)
    pd.DataFrame(null_rows).to_csv(OUT/'null_alignment.csv',index=False)
    pd.DataFrame(original_exact).to_csv(OUT/'exact_attribute_arl.csv',index=False)
    means=pd.DataFrame(policy_rows);means.to_csv(OUT/'task_policy_means.csv',index=False)
    means.groupby(['portfolio','setting','policy'],sort=False)[['cost','detection_cost','reviews','switches','brier']].mean().reset_index().to_csv(OUT/'policy_means.csv',index=False)
    pd.DataFrame(task_contrasts).to_csv(OUT/'task_contrasts.csv',index=False)
    contrast_rows=[]
    for (port,setting,name,base),data in diffs.items():
        a=np.stack(data);estimate=float(a.mean());se=float(np.sqrt(a.var(axis=1,ddof=1).sum()/a.shape[1])/a.shape[0]);q=norm.ppf(1-.05/(2*12))
        contrast_rows.append({'portfolio':port,'setting':setting,'policy':name,'comparator':base,'tasks':len(a),'estimate':estimate,'mc_se':se,
           'mc95_low':estimate-1.959963984540054*se,'mc95_high':estimate+1.959963984540054*se,
           'family95_low':estimate-q*se,'family95_high':estimate+q*se})
    pd.DataFrame(contrast_rows).to_csv(OUT/'contrasts.csv',index=False)
    matched=pd.DataFrame(null_rows);matched=matched[matched.portfolio=='matched_limits']
    write_json(OUT/'summary.json',{'completed_utc':utc(),'protocol_sha256':sha(ROOT/'protocol_matched_arl.json'),
       'matched_certified_configurations':int(matched.certified.sum()),'matched_configurations':len(matched),
       'matched_null_restricted_mean_over_target_min':float(matched.restricted_mean_over_target.min()),
       'matched_null_restricted_mean_over_target_max':float(matched.restricted_mean_over_target.max()),
       'matched_null_max_censoring':float(matched.right_censored_fraction.max()),
       'contrasts':contrast_rows,'scope':'Conditional campaign Monte Carlo given new path banks and frozen reference fits. Approximate ARL matching assessed independently; exact null ARL only for analytically randomized ExactTail rules. No universal chart dominance or human feedback trial.'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--prepare',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    prepare();OUT.mkdir(parents=True,exist_ok=True)
    if a.prepare:return
    if a.summarize:summarize();return
    start=time.perf_counter();completed=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(run_task,tid):tid for tid in TASKS}
        for f in as_completed(jobs):
            result=f.result();completed.append(result)
            print(json.dumps({'task':result['task_id'],'seconds':round(result['elapsed_seconds'],2),'certified':result['matched_certified_count'],'completed':len(completed)}),flush=True)
    summarize()
    write_json(OUT/'manifest.json',{'completed_utc':utc(),'protocol_sha256':sha(ROOT/'protocol_matched_arl.json'),'elapsed_seconds':time.perf_counter()-start,
       'null_paths':10*(N_CAL+N_CERT+N_MATCH),'alternative_paths':10*4*(N_SELECT+N_TEST),
       'null_observation_vectors':sum(task_from_id(t).gamma for t in TASKS)*(N_CAL*12+N_CERT*4+N_MATCH*20),
       'alternative_observation_vectors':sum(task_from_id(t).gamma for t in TASKS)*4*(N_SELECT+N_TEST)*3,
       'independent_campaign_tapes':10*2*N_CAMPAIGNS,'policy_campaigns':10*2*N_CAMPAIGNS*2*4,
       'policy_run_evaluations':10*2*N_CAMPAIGNS*2*4*24,'tasks':sorted(completed,key=lambda x:x['task_id'])})

if __name__=='__main__':main()
