"""Reproducible MetroPT-3 component study. No physical or human trial is claimed."""
from pathlib import Path
import argparse, hashlib, itertools, json, time, zipfile
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
import joblib

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['TP2','TP3','H1','DV_pressure','Reservoirs','Oil_temperature','Motor_current']
NAMES=['Hotelling T2','MEWMA','5-nearest-neighbour','Isolation Forest']
SCENARIOS=['pressure_location','temperature_drift','variance_increase','relationship_break']
CFG={'seed':2026102407,'gamma':100,'H0':400,'H':300,'block_length':6,
     'calibration_runs':1024,'certification_runs':4096,'selection_runs':192,
     'assessment_runs':384,'family_delta':.01,'calibration_restricted_mean_multiplier':1.45,
     'mewma_lambda':.2,'review_evidence':'No human responses collected',
     'fit_period':'2020-02-01 <= timestamp < 2020-02-15',
     'reference_period':'2020-02-15 <= timestamp < 2020-03-01',
     'monitoring_period':'timestamp >= 2020-03-01'}

def dump(p,x):
    p.write_text(json.dumps(x,indent=2,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o)))

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def aggregate(raw, dest):
    with zipfile.ZipFile(raw) as z:
        n=next(n for n in z.namelist() if n.lower().endswith('.csv'))
        with z.open(n) as f:
            d=pd.read_csv(f,usecols=['timestamp']+FEATURES,parse_dates=['timestamp'])
    if d['timestamp'].duplicated().any():raise ValueError('Duplicated timestamps require explicit handling')
    d=d.sort_values('timestamp').set_index('timestamp')
    count=d.resample('10min').size()
    a=d.resample('10min').mean().dropna()
    a['source_rows']=count.loc[a.index]
    a.to_csv(dest,index_label='timestamp',float_format='%.17g')
    return a,{'raw_rows':len(d),'aggregated_rows':len(a),'first':str(d.index.min()),
              'last':str(d.index.max()),'median_raw_step_seconds':float(d.index.to_series().diff().dt.total_seconds().median()),
              'raw_zip_sha256':digest(raw),'aggregation':'Unweighted mean within each observed 10-minute bin; empty bins omitted; no interpolation'}

class Detectors:
    def __init__(self, fit):
        self.mean=fit.mean(0);self.sd=fit.std(0,ddof=1)
        if np.any(self.sd<=0):raise ValueError('Constant feature')
        Z=(fit-self.mean)/self.sd
        self.cov=LedoitWolf().fit(Z).covariance_
        val,vec=np.linalg.eigh(self.cov);self.W=vec@np.diag(1/np.sqrt(val))
        refidx=np.linspace(0,len(Z)-1,min(512,len(Z)),dtype=int)
        self.reference=Z[refidx]@self.W;self.tree=cKDTree(self.reference)
        self.iforest=IsolationForest(n_estimators=64,max_samples=256,random_state=CFG['seed'],n_jobs=1).fit(Z)
    def state(self):
        return {k:getattr(self,k) for k in ('mean','sd','cov','W','reference','iforest')}
    @classmethod
    def from_state(cls,state):
        obj=cls.__new__(cls)
        for k,v in state.items():setattr(obj,k,v)
        obj.tree=cKDTree(obj.reference)
        return obj
    def instant(self,X):
        shape=X.shape[:-1];Z=((X-self.mean)/self.sd).reshape(-1,7);V=Z@self.W
        t2=(V*V).sum(1)
        knn=self.tree.query(V,k=5,workers=1)[0][:,-1]
        iso=-self.iforest.score_samples(Z)
        return np.stack([t2,knn,iso],axis=-1).reshape(*shape,3)
    def scores(self,X):
        single=X.ndim==2
        if single:X=X[None]
        I=self.instant(X)
        V=((X-self.mean)/self.sd)@self.W
        Z=lfilter([CFG['mewma_lambda']],[1,-(1-CFG['mewma_lambda'])],V,axis=1)
        e=(Z*Z).sum(2)/(CFG['mewma_lambda']/(2-CFG['mewma_lambda']))
        S=np.stack([I[:,:,0],e,I[:,:,1],I[:,:,2]],axis=-1)
        return S[0] if single else S
    def one_score(self,X,c):
        if c==1:
            V=((X-self.mean)/self.sd)@self.W
            Z=lfilter([.2],[1,-.8],V,axis=0)
            return (Z*Z).sum(1)/(.2/1.8)
        Z=(X-self.mean)/self.sd
        if c==0:return ((Z@self.W)**2).sum(1)
        if c==2:return self.tree.query(Z@self.W,k=5,workers=1)[0][:,-1]
        return -self.iforest.score_samples(Z)

def block_indices(rng,n,H,M):
    starts=rng.integers(0,n,size=(M,(H+5)//6))
    return ((starts[:,:,None]+np.arange(6))%n).reshape(M,-1)[:,:H]

def bootstrap_scores(model,ref,rng,M,H):
    idx=block_indices(rng,len(ref),H,M)
    instant=model.instant(ref)[idx]
    V=((ref-model.mean)/model.sd)@model.W
    Z=lfilter([.2],[1,-.8],V[idx],axis=1)
    e=(Z*Z).sum(2)/(.2/1.8)
    return np.stack([instant[:,:,0],e,instant[:,:,1],instant[:,:,2]],axis=-1)

def first(S,h):
    hit=S>h
    return np.where(hit.any(axis=1),hit.argmax(axis=1)+1,S.shape[1]+1)

def calibrate(S,target):
    lo=0.;hi=float(S.max()+1)
    for _ in range(45):
        mid=(lo+hi)/2
        if np.minimum(first(S,mid),S.shape[1]).mean()<target:lo=mid
        else:hi=mid
    return hi

def changed(model,ref,rng,M,s):
    X=ref[block_indices(rng,len(ref),CFG['H'],M)].copy()
    if s==0:
        X[:,:,1]+=1.0*model.sd[1];X[:,:,4]+=1.0*model.sd[4]
    elif s==1:
        X[:,:,5]+=np.linspace(0,2.5,CFG['H'])[None,:]*model.sd[5]
    elif s==2:
        X=model.mean+1.65*(X-model.mean)
    else:
        # Replace H1 by an independently bootstrapped marginal stream.
        other=ref[block_indices(rng,len(ref),CFG['H'],M)]
        X[:,:,2]=other[:,:,2]
    return X

def alarm_features(model,X,T):
    rows=[]
    for x,t in zip(X,T):
        t=min(int(t),len(x));v=((x[max(0,t-24):t]-model.mean)/model.sd)
        n=len(v);u=np.arange(n,dtype=float);u-=u.mean()
        slope=(u[:,None]*v).sum(0)/max(float((u*u).sum()),1.)
        rows.append(np.r_[v.mean(0),v.std(0),slope,v[-1],t/CFG['H'],n/24])
    return np.asarray(rows)

def explain(model,X,c,h,fit):
    # Lexicographic minimum among a finite, predeclared candidate family.
    inst=model.one_score(fit,c if c!=1 else 0)
    anchor=fit[int(inst.argmin())]
    W=min(24,len(X));start=len(X)-W
    before=model.one_score(X,c)
    feasible=[]
    for k in range(1,8):
        for group in itertools.combinations(range(7),k):
            for alpha in np.linspace(.1,1,10):
                Y=X.copy()
                for j in group:Y[start:,j]=(1-alpha)*Y[start:,j]+alpha*anchor[j]
                S=model.one_score(Y,c)
                if S.max()<=h-1e-10:
                    cost=float(np.abs((Y-X)/model.sd).sum())
                    feasible.append((cost,group,float(alpha),Y,S))
                    break
        if feasible:break
    if not feasible:
        return {'accepted':False,'window':W,'candidate_family':'all feature subsets, alpha=.1,.2,...,1; convex edit toward a fit-period observed anchor'},None,None
    cost,group,alpha,Y,S=min(feasible,key=lambda q:q[0])
    return {'accepted':True,'features':[FEATURES[j] for j in group],'feature_indices':list(group),
            'alpha':alpha,'standardized_L1_cost':cost,'window':W,'start_index_one_based':start+1,
            'original_score_at_alarm':float(before[-1]),'edited_score_at_alarm':float(S[-1]),
            'edited_maximum_all_prefixes':float(S.max()),'threshold':float(h),
            'all_prefix_valid':bool(np.all(S<=h-1e-10)),
            'original_terminal':X[-1].tolist(),'edited_terminal':Y[-1].tolist(),
            'anchor':anchor.tolist(),'physical_causal_claim':False},Y,S

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,default=ROOT/'data/metropt_raw.zip');args=ap.parse_args()
    out=ROOT/'results/metropt';out.mkdir(parents=True,exist_ok=True)
    dump(out/'protocol.json',CFG) # Written before models and outcomes.
    t0=time.time();derived=ROOT/'data/metropt_10min.csv'
    if args.raw.exists():a,provenance=aggregate(args.raw,derived)
    else:
        a=pd.read_csv(derived,parse_dates=['timestamp'],float_precision='round_trip').set_index('timestamp')
        provenance=json.loads((out/'data_provenance.json').read_text())
    dump(out/'data_provenance.json',provenance)
    fit=a.loc[(a.index>='2020-02-01')&(a.index<'2020-02-15'),FEATURES].to_numpy()
    ref=a.loc[(a.index>='2020-02-15')&(a.index<'2020-03-01'),FEATURES].to_numpy()
    mon=a.loc[a.index>='2020-03-01',FEATURES]
    model=Detectors(fit);joblib.dump(model.state(),out/'frozen_detectors.joblib',compress=3)
    ss=np.random.SeedSequence(CFG['seed']).spawn(20)
    cal=bootstrap_scores(model,ref,np.random.default_rng(ss[0]),CFG['calibration_runs'],CFG['H0'])
    h=np.array([calibrate(cal[:,:,c],1.45*CFG['gamma']) for c in range(4)])
    cert=bootstrap_scores(model,ref,np.random.default_rng(ss[1]),CFG['certification_runs'],CFG['H0'])
    ct=np.stack([first(cert[:,:,c],h[c]) for c in range(4)],axis=1)
    mean=np.minimum(ct,CFG['H0']).mean(0)
    bound=(CFG['H0']-1)*np.sqrt(np.log(4/CFG['family_delta'])/(2*CFG['certification_runs']))
    lcb=mean-bound;eligible=lcb>=CFG['gamma']
    if not eligible.any():raise RuntimeError('No certified detector; abstain')
    pd.DataFrame({'chart':NAMES,'threshold':h,'restricted_mean':mean,'lower_bound':lcb,'certified':eligible}).to_csv(out/'certification.csv',index=False)
    np.savez_compressed(out/'certification_runs.npz',run_lengths=ct)
    selX=[];selT=[]
    for s in range(4):
        X=changed(model,ref,np.random.default_rng(ss[2+s]),CFG['selection_runs'],s)
        S=model.scores(X);T=np.stack([first(S[:,:,c],h[c]) for c in range(4)],axis=1)
        selX.append(X);selT.append(T)
    sl=np.minimum(np.stack(selT),CFG['H']).mean((0,1))/CFG['H']
    chosen=int(np.where(eligible,sl,np.inf).argmin())
    dump(out/'frozen_selection.json',{'chosen_index':chosen,'chosen_chart':NAMES[chosen],
        'selection_loss':sl,'eligible':eligible,'thresholds':h,'scenario_weights':[.25]*4})
    trainF=np.concatenate([alarm_features(model,X,T[:,chosen]) for X,T in zip(selX,selT)])
    trainY=np.repeat(np.arange(4),CFG['selection_runs'])
    train_alarm=np.concatenate([T[:,chosen]<=CFG['H'] for T in selT])
    rf=RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=CFG['seed'],n_jobs=1)
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced'))
    rf.fit(trainF[train_alarm],trainY[train_alarm]);lr.fit(trainF[train_alarm],trainY[train_alarm])
    testF=[];testY=[];test_alarm=[];testT=[]
    for s in range(4):
        X=changed(model,ref,np.random.default_rng(ss[6+s]),CFG['assessment_runs'],s)
        S=model.scores(X);T=np.stack([first(S[:,:,c],h[c]) for c in range(4)],axis=1)
        testT.append(T);testF.append(alarm_features(model,X,T[:,chosen]));testY.extend([s]*len(X));test_alarm.extend(T[:,chosen]<=CFG['H'])
    tf=np.concatenate(testF);ty=np.asarray(testY);ta=np.asarray(test_alarm)
    pred=rf.predict(tf[ta]);predlr=lr.predict(tf[ta])
    cm=confusion_matrix(ty[ta],pred,labels=np.arange(4))
    np.savez_compressed(out/'component_banks.npz',selection_T=np.stack(selT),assessment_T=np.stack(testT),
        train_features=trainF,train_labels=trainY,train_alarm=train_alarm,
        test_features=tf,test_labels=ty,test_alarm=ta,rf_prediction=pred,logistic_prediction=predlr)
    joblib.dump({'rf':rf,'logistic':lr},out/'frozen_recognizers.joblib',compress=3)
    tl=np.minimum(np.stack(testT),CFG['H']).mean((0,1))/CFG['H']
    pd.DataFrame({'chart':NAMES,'selection_loss':sl,'assessment_loss':tl,'eligible':eligible}).to_csv(out/'selection.csv',index=False)
    fieldS=model.scores(mon.to_numpy());fieldT=[int(first(fieldS[None,:,c],h[c])[0]) for c in range(4)]
    T=min(fieldT[chosen],len(mon));X=mon.iloc[:T].to_numpy()
    alarm_observed=fieldT[chosen]<=len(mon)
    if alarm_observed:
        expl,Y,editedscore=explain(model,X,chosen,h[chosen],fit)
        pattern_scores=dict(zip(SCENARIOS,rf.predict_proba(alarm_features(model,X[None],np.array([T])))[0].tolist()))
    else:
        expl={'accepted':False,'reason':'No field alarm observed; explanation not requested'}
        Y=None;editedscore=None;pattern_scores=None
    case={'chart':NAMES[chosen],'run_length':fieldT[chosen],'alarm_observed':fieldT[chosen]<=len(mon),
          'timestamp':str(mon.index[T-1]),'score':float(fieldS[T-1,chosen]),'threshold':float(h[chosen]),
          'explanation':expl,'pattern_scores':pattern_scores,
          'scores_are_calibrated_probabilities':False,'field_fault_ground_truth_used':False}
    pd.DataFrame(fieldS[:max(T+24,96)],columns=NAMES,index=mon.index[:max(T+24,96)]).to_csv(out/'field_first_alarm_scores.csv',index_label='timestamp')
    hist=mon.iloc[:T].copy()
    for c,n in enumerate(NAMES):hist['score_'+str(c)]=fieldS[:T,c]
    if Y is not None:
        for j,n in enumerate(FEATURES):hist['edited_'+n]=Y[:,j]
        hist['edited_selected_score']=editedscore
    hist.to_csv(out/'field_alarm_history.csv',index_label='timestamp')
    summary={'config':CFG,'data':provenance,'fit_rows':len(fit),'reference_rows':len(ref),'monitor_rows':len(mon),
      'chosen_chart':NAMES[chosen],'chosen_index':chosen,'chart_names':NAMES,'thresholds':h,'lower_bounds':lcb,'eligible':eligible,
      'selection_losses':sl,'assessment_losses':tl,'scenario_labels':SCENARIOS,
      'diagnostic_train_alarm_count':int(train_alarm.sum()),'diagnostic_test_count':len(ty),
      'diagnostic_test_alarm_count':int(ta.sum()),'diagnostic_coverage':float(ta.mean()),
      'rf_accuracy_alarm_conditional':float(accuracy_score(ty[ta],pred)),
      'rf_balanced_accuracy_alarm_conditional':float(balanced_accuracy_score(ty[ta],pred)),
      'logistic_accuracy_alarm_conditional':float(accuracy_score(ty[ta],predlr)),
      'logistic_balanced_accuracy_alarm_conditional':float(balanced_accuracy_score(ty[ta],predlr)),
      'confusion_matrix':cm,'first_field_alarm':case,'seconds':time.time()-t0}
    dump(out/'summary.json',summary)
    print(json.dumps({'chosen':NAMES[chosen],'lcb':lcb.tolist(),'T':T,'rf_accuracy':summary['rf_accuracy_alarm_conditional'],
                      'explanation_accepted':expl['accepted'],'seconds':summary['seconds']}),flush=True)

if __name__=='__main__':main()
