"""Independently check saved matching-study results and their frozen provenance."""
from pathlib import Path
import datetime,hashlib,json,math,zipfile
import numpy as np
import pandas as pd
from scipy.stats import binom,poisson,norm
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/matched_arl'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    protocol=json.loads((ROOT/'protocol_matched_arl.json').read_text());spec=protocol['specification']
    for name,digest in protocol['source_sha256'].items():assert sha(ROOT/'code'/name)==digest,(name,'source changed')
    files=0;npzs=0;cost_rows=0;exact_rules=[];derived=[]
    contrast=pd.read_csv(OUT/'contrasts.csv')
    all_diffs={}
    for tid in spec['tasks']:
        dest=OUT/'tasks'/tid;manifest=json.loads((dest/'manifest.json').read_text());limits=json.loads((dest/'frozen_limits.json').read_text());cert=json.loads((dest/'certificate.json').read_text())
        meta=json.loads((ROOT/'data/banks'/f'{tid}.json').read_text());gamma=meta['gamma'];H=3*gamma
        assert limits['original_limits']==meta['thresholds']
        assert sha(ROOT/'data/banks'/f'{tid}.npz')==limits['original_bank_sha256']
        for name,digest in manifest['files_sha256'].items():
            assert sha(dest/name)==digest,(tid,name);files+=1
            if name.endswith('.npz'):
                with zipfile.ZipFile(dest/name) as z:assert z.testzip() is None,(tid,name)
                npzs+=1
        with np.load(dest/'null_banks.npz',allow_pickle=False) as z:
            means=np.minimum(z['certificate_matched_T'],4*gamma).mean(1)
            radius=(4*gamma-1)*math.sqrt(math.log(32/.05)/(2*8192))
            lcbs=np.maximum(1,means-radius)
            np.testing.assert_allclose(lcbs,cert['lcb'],atol=1e-12,rtol=0)
            assert np.array_equal(lcbs>=gamma,cert['certified'])
            for prefix,n,mult in [('calibration',4096,12),('certificate',8192,4),('matching',4096,20)]:
                for portfolio in ['original','matched']:
                    a=z[prefix+'_'+portfolio+'_T'];assert a.shape==(len(meta['chart_names']),n)
                    assert np.all((a>=1)&(a<=mult*gamma+1))
        with np.load(dest/'alternative_banks.npz',allow_pickle=False) as z:
            for phase,n in [('selection',384),('assessment',768)]:
                for port in ['original','matched']:
                    a=z[phase+'_'+port+'_T'];assert a.shape==(4,len(meta['chart_names']),n)
                    assert np.all((a>=1)&(a<=H+1))
        rule=limits['randomized_exact_tail']
        if rule:
            par=meta['parameters']
            law=binom(par['n'],par['p0']) if 'n' in par else poisson(par['mu0'])
            # Independently sum probabilities on the integer-count event sets,
            # including the Poisson survival beyond the finite table.
            a=float(law.pmf(rule['always_alarm_counts']).sum())
            b=float(law.pmf(rule['boundary_counts']).sum())
            if 'n' not in par:a+=float(law.sf(rule['table_max_count']))
            hazard=a+rule['boundary_probability']*b
            assert abs(hazard-1/(1.5*gamma))<1e-14
            assert abs(1/hazard-rule['exact_null_arl'])<1e-9
            exact_rules.append({'task_id':tid,'recomputed_null_arl':1/hazard,'expected_null_arl':1.5*gamma})
        for setting in ['nominal','persistence_0p5']:
            with np.load(dest/(setting+'.npz'),allow_pickle=False) as z:
                for port in ['original_limits','matched_limits']:
                    cost=z[port+'__cost'];detect=z[port+'__detection_cost'];reviews=z[port+'__reviews'];switches=z[port+'__switches']
                    assert cost.shape==(4,10000)
                    assert np.all((reviews>=0)&(reviews<=4)) and np.all(reviews[0]==0)
                    assert np.all((switches>=0)&(switches<=23))
                    np.testing.assert_allclose(cost,detect+.01*reviews+.005*switches,atol=5e-13,rtol=0)
                    cost_rows+=cost.size
                    for j,comparator in [(0,'planning_no_review'),(2,'periodic_joint'),(3,'selective_factorized')]:
                        all_diffs.setdefault((port,setting,comparator),[]).append(cost[1]-cost[j])
    for (port,setting,comparator),values in all_diffs.items():
        a=np.stack(values);est=a.mean();se=np.sqrt(a.var(axis=1,ddof=1).sum()/10000)/10
        row=contrast[(contrast.portfolio==port)&(contrast.setting==setting)&(contrast.comparator==comparator)].iloc[0]
        assert abs(est-row.estimate)<2e-14 and abs(se-row.mc_se)<2e-14
        z=norm.isf(.05/(2*12))
        assert abs(row.family95_low-(est-z*se))<2e-14
        assert abs(row.family95_high-(est+z*se))<2e-14
        derived.append({'portfolio':port,'setting':setting,'comparator':comparator,'estimate':float(est)})
    report={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'protocol_sha256':sha(ROOT/'protocol_matched_arl.json'),'task_files_hash_checked':files,'npz_crc_checked':npzs,
      'policy_campaign_cost_identities_checked':cost_rows,'independent_exact_boundary_checks':exact_rules,
      'aggregate_cost_contrasts_recomputed':len(derived),'retained_certification_and_alignment_outcomes':True,
      'interval_scopes':'Null Bonferroni32 separately within each portfolio; campaign family12joint across both portfolios and laws.',
      'original_banks_and_core_sources_unchanged':True}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
