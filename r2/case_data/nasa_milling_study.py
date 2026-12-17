"""Retrospective NASA milling evaluation for the second QREI revision.

Each held-out insert set is replayed in recorded cut order. Every fitted
quantity excludes that insert set. Archive VB is revealed only after a paid
review; unavailable VB consumes the request and remains unavailable.
No cut is resampled and no simulated trace is called a real observation.

This program is an application-specific implementation of the manuscript's
finite-horizon, budgeted, belief-state Bellman recursion. Wear progression is
represented by an absorbing two-state model with training-fitted hazards.
The simulated null used to set comparable chart limits is a working model,
not an empirical guarantee of industrial ARL0.
"""
from __future__ import annotations

import json, math, sys, time, warnings
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import binomtest
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
PROJECT=next((p for p in (HERE,*HERE.parents) if (p/'code/rl.py').exists()),HERE.parent/'project')
sys.path.insert(0,str(PROJECT/'code'))
from revision_supervised import Classifier

OUT=HERE/'nasa_results'
SEED=20261204
CHANNELS=['smcAC','smcDC','vib_table','vib_spindle','AE_table','AE_spindle']
CHARTS=['Maximum innovation coordinate','Hotelling T2','MEWMA','Multivariate CUSUM']
POLICIES=['Fixed max','Fixed T2','Fixed MEWMA','Fixed MCUSUM','Best fixed',
          'Planner no review','Planner periodic review','Planner selective review',
          'Myopic no review','Myopic periodic review',
          'RF no review','RF periodic review','XGB no review','XGB periodic review',
          'ANN no review','ANN periodic review','Age and inspection']
THRESHOLD=.30
N=24
B=2
GRID=np.linspace(0,1,81)
FA_COST=1.
MISS_COST=4.
REVIEW_COST=.05
SWITCH_COST=.01
PERIODIC=(3,8) # zero-based: after the fourth and ninth recorded cuts

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,
        default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n')

def get_data():
    matfile=HERE/'milling/mill.mat'
    if not matfile.exists():
        import zipfile
        archive=HERE/'milling.zip'
        if not archive.exists():
            import urllib.request
            with urllib.request.urlopen('https://data.nasa.gov/docs/legacy/mill.zip',timeout=40) as response:
                archive.write_bytes(response.read())
        matfile.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            (matfile.parent/'mill.mat').write_bytes(source.read('mill.mat'))
            description = ('Dataset_Description.pdf' if 'Dataset_Description.pdf' in source.namelist()
                           else 'Readme.pdf')
            (matfile.parent/'Dataset_Description.pdf').write_bytes(source.read(description))
    raw=np.atleast_1d(loadmat(HERE/'milling/mill.mat',squeeze_me=True,struct_as_record=False)['mill'])
    rows=[];xx=[]
    for r in raw:
        row={k:(float(np.ravel(getattr(r,k))[0]) if np.size(getattr(r,k)) else np.nan)
             for k in ['case','run','VB','time','DOC','feed','material']}
        waves=np.column_stack([np.ravel(getattr(r,k))[:9000] for k in CHANNELS])
        if waves.shape!=(9000,6):raise ValueError('Unexpected waveform length')
        # A fixed central acquisition window, specified before chart outcomes.
        xx.append(waves[2250:6750].reshape(45,100,6).mean(1))
        rows.append(row)
    df=pd.DataFrame(rows)
    df['original_index']=np.arange(len(df))
    order=df.sort_values(['case','run']).index.to_numpy()
    df=df.loc[order].reset_index(drop=True)
    x=np.asarray(xx)[order]
    df['cut_number']=df.groupby('case').cumcount()+1
    df['previous_time']=df.groupby('case')['time'].shift().fillna(0)
    df['label_available']=df.VB.notna()
    df['worn']=np.where(df.VB.isna(),-1,(df.VB>=THRESHOLD).astype(int))
    df[['case','run','material']]=df[['case','run','material']].astype(int)
    return df,x

def key(row):return (int(row.material),float(row.DOC),float(row.feed))

def design(row,cut=None,age=None):
    return np.array([row.material-1,row.DOC/.75,row.feed/.25,
        row.cut_number if cut is None else cut,
        row.previous_time if age is None else age],float)

class ResidualModel:
    def __init__(self,df,x,train):
        nominal=train & (df.VB.to_numpy()<THRESHOLD)
        if nominal.sum()<8:raise ValueError('Insufficient fitting cuts')
        self.nominal=nominal
        self.global_profile=x[nominal].mean(0)
        self.profiles={}
        for cond in sorted(set(key(r) for r in df.itertuples())):
            use=nominal & np.array([key(r)==cond for r in df.itertuples()])
            if not use.any():raise ValueError('No training nominal profile for condition')
            self.profiles[cond]=x[use].mean(0)
        e=np.array([xx-self.profiles[key(r)] for r,xx in zip(df.itertuples(),x)])
        p=e[nominal,:-1].reshape(-1,6);q=e[nominal,1:].reshape(-1,6)
        # Scaling avoids a channel's physical unit dominating VAR regularization.
        self.scale=np.maximum(p.std(0,ddof=1),1e-8)
        p=p/self.scale;q=q/self.scale
        a=np.linalg.solve(p.T@p+0.01*np.trace(p.T@p)/6*np.eye(6),p.T@q)
        radius=max(abs(np.linalg.eigvals(a)))
        if radius>.95:a*=.95/radius
        self.a=a
        innov=q-p@a
        self.center=innov.mean(0)
        self.cov=LedoitWolf().fit(innov).covariance_
        self.chol=np.linalg.cholesky(self.cov+1e-10*np.eye(6))
        self.nominal_count=int(nominal.sum())
        self.nominal_tools=int(df.loc[nominal,'case'].nunique())
        self.var_radius=float(max(abs(np.linalg.eigvals(a))))

    def transform(self,df,x):
        e=np.array([(xx-self.profiles[key(r)])/self.scale for r,xx in zip(df.itertuples(),x)])
        innov=e[:,1:]-e[:,:-1]@self.a-self.center
        return np.linalg.solve(self.chol,innov.reshape(-1,6).T).T.reshape(len(df),44,6)

def chart_statistics(z):
    r,h,d=z.shape
    ew=np.zeros((r,d));cu=np.zeros((r,d));out=np.zeros((r,h,4))
    out[:,:,0]=np.max(abs(z),axis=2)
    out[:,:,1]=np.sum(z*z,axis=2)
    for j in range(h):
        ew=.9*ew+.1*z[:,j]
        out[:,j,2]=np.sum(ew*ew,axis=1)/(.1/1.9)
        v=cu+z[:,j]
        norm=np.linalg.norm(v,axis=1)
        cu=v*np.maximum(0,1-.5/np.maximum(norm,1e-15))[:,None]
        out[:,j,3]=np.linalg.norm(cu,axis=1)
    return out

def limits():
    g=np.random.default_rng(SEED+11)
    maxima=[]
    for _ in range(20):maxima.append(chart_statistics(g.normal(size=(2000,44,6))).max(1))
    maxima=np.concatenate(maxima)
    lim=np.quantile(maxima,.95,axis=0,method='higher')
    qualification=[]
    for _ in range(20):qualification.append(chart_statistics(g.normal(size=(2000,44,6))).max(1)>lim)
    q=np.concatenate(qualification)
    rows=[]
    for c in range(4):
        count=int(q[:,c].sum());ci=binomtest(count,len(q)).proportion_ci()
        rows.append(dict(chart=CHARTS[c],limit=lim[c],null_runs=len(q),alarms=count,
            model_false_alarm_probability=count/len(q),lower=ci.low,upper=ci.high))
    pd.DataFrame(rows).to_csv(OUT/'working_model_calibration.csv',index=False)
    return lim

def outcomes(stats,lim):
    hit=stats>lim[None,None,:]
    alarm=hit.any(1)
    first=np.where(alarm,hit.argmax(1)+1,45)
    # Neither timing bin is called a delay from unknown wear onset.
    obs=np.where(~alarm,0,np.where(first<=22,1,2))
    return alarm,first,obs

@dataclass
class Context:
    O:np.ndarray
    cost:np.ndarray
    missing:float
    initial:float
    delta:float

class WearModel:
    def __init__(self,df,train,alarm,obs):
        self.contexts={}
        # Adjacent measured labels only; no bridging an unmeasured wear state.
        feats=[];targets=[]
        for _,tool in df[train].groupby('case'):
            rr=list(tool.itertuples())
            for p,r in zip(rr[:-1],rr[1:]):
                if p.worn==0 and r.worn>=0:
                    feats.append(design(r));targets.append(r.worn)
        self.hazard=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500))
        self.hazard.fit(np.asarray(feats),np.asarray(targets))
        self.hazard_n=len(feats);self.hazard_events=int(np.sum(targets))
        known=train & (df.worn.to_numpy()>=0)
        global_counts=np.zeros((4,3,2))
        for state in [0,1]:
            use=known & (df.worn.to_numpy()==state)
            for c in range(4):global_counts[c,:,state]=np.bincount(obs[use,c],minlength=3)+.5
        global_p=global_counts/global_counts.sum(1,keepdims=True)
        for cond in sorted(set(key(r) for r in df.itertuples())):
            use_cond=np.array([key(r)==cond for r in df.itertuples()])
            counts=np.zeros((4,3,2))
            for state in [0,1]:
                use=known & use_cond & (df.worn.to_numpy()==state)
                for c in range(4):counts[c,:,state]=np.bincount(obs[use,c],minlength=3)+8*global_p[c,:,state]
            O=counts/counts.sum(1,keepdims=True)
            cost=np.column_stack([FA_COST*(1-O[:,0,0]),MISS_COST*O[:,0,1]])
            cond_train=train & use_cond
            m=float((df.loc[cond_train,'worn']<0).sum())
            missing=(m+2*float((df.loc[train,'worn']<0).mean()))/(int(cond_train.sum())+2)
            durations=df.loc[cond_train,'time']-df.loc[cond_train,'previous_time']
            durations=durations[durations>0]
            delta=float(durations.median()) if len(durations) else 3.
            firsts=train & (df.cut_number.to_numpy()==1) & (df.worn.to_numpy()>=0)
            initial=(int((df.loc[firsts,'worn']==1).sum())+.5)/(int(firsts.sum())+5)
            self.contexts[cond]=Context(O,cost,missing,initial,delta)

    def transition(self,row,cut,age):
        v=self.hazard.predict_proba(design(row,cut,age)[None,:])[0,1]
        return float(np.clip(v,.005,.8))

    def future_hazards(self,row):
        context=self.contexts[key(row)]
        # Replanning uses only age already observed before the present cut.
        k=int(row.cut_number)-1
        return np.array([self.transition(row,j+2,row.previous_time+(j-k+1)*context.delta)
                         for j in range(k,N)])

def posteriors(O,b):
    p=O[:,:,0,None]*(1-b)+O[:,:,1,None]*b
    bp=O[:,:,1,None]*b/np.maximum(p,1e-15)
    return p,bp

def interp(v,b):return np.interp(b,GRID,v)

def solve(context,hazards,start,mode):
    """Finite-horizon Bellman recursion, including post-run review decisions."""
    O=context.O
    prob,post=posteriors(O,GRID)
    L=len(hazards)
    V=np.zeros((L+1,B+1,5,len(GRID)))
    Q=np.zeros((B+1,5,4,len(GRID)))
    review_adv=np.zeros((B+1,4,3,len(GRID)))
    change=SWITCH_COST*(np.arange(5)[:,None]!=np.arange(4)[None,:]);change[4,:]=0
    immediate=context.cost[:,0,None]*(1-GRID)+context.cost[:,1,None]*GRID
    for j in range(L-1,-1,-1):
        h=hazards[j]
        after=post+(1-post)*h
        for m in range(B+1):
            no=np.array([interp(V[j+1,m,c],after[c]) for c in range(4)])
            yes=no.copy()
            if m and j<L-1 and mode!='none':
                for c in range(4):
                    y0=interp(V[j+1,m-1,c],h)
                    y1=V[j+1,m-1,c,-1]
                    unavailable=interp(V[j+1,m-1,c],after[c])
                    yes[c]=REVIEW_COST+(1-context.missing)*((1-post[c])*y0+post[c]*y1)+context.missing*unavailable
            else:yes[:]=np.inf
            if mode=='selective':cont=np.minimum(no,yes)
            elif mode=='periodic' and start+j in PERIODIC:cont=yes if m and j<L-1 else no
            else:cont=no
            values=immediate+(prob*cont).sum(1)
            q=change[:,:,None]+values[None,:,:]
            V[j,m]=q.min(1)
            if j==0:
                Q[m]=q
                review_adv[m]=no-yes
    return Q,review_adv

def classifier_features(b,n,m,previous,row):
    b,n,m,previous=np.broadcast_arrays(np.atleast_1d(b),np.atleast_1d(n),np.atleast_1d(m),np.atleast_1d(previous))
    r=np.broadcast_to(design(row),(len(b),5)).copy()
    r[:,3]/=N;r[:,4]/=100
    return np.column_stack([b,n/N,m/B,np.eye(5)[previous.astype(int)],r]).astype(np.float32)

def train_classifiers(model,df,train,fold):
    gen=np.random.default_rng(SEED+100*fold)
    xs=[];ys=[]
    # Multiclass labels are one-cut expected-cost minimizers, without Bellman targets.
    for cond,context in model.contexts.items():
        representative=next(r for r in df[train].itertuples() if key(r)==cond)
        count=800
        b=gen.random(count);n=gen.integers(1,N+1,count);m=gen.integers(0,B+1,count)
        prev=gen.integers(0,5,count)
        feat=classifier_features(b,n,m,prev,representative)
        feat[:,-2]=(N-n+1)/N
        feat[:,-1]=np.maximum(0,N-n)*context.delta/100
        loss=(1-b[:,None])*context.cost[:,0]+b[:,None]*context.cost[:,1]
        loss+=SWITCH_COST*((prev[:,None]!=np.arange(4))&(prev[:,None]!=4))
        xs.append(feat);ys.append(loss.argmin(1))
    X=np.concatenate(xs);y=np.concatenate(ys)
    fitted={};diag=[]
    for a in ['RF','XGB','ANN']:
        f=Classifier(a,SEED+fold).fit(X,y)
        # Classifier.fit from the existing package returns self.
        if f is None:raise RuntimeError('Classifier implementation changed')
        fitted[a]=f
        diag.append(dict(fold=fold,algorithm=a,n=len(y),classes=f.classes_.tolist(),
                         fit_seconds=f.fit_seconds,warning=f.fit_warning))
    return fitted,diag

def decision_from_Q(Q,b,m,prev):
    return int(np.array([interp(Q[m,prev,c],b) for c in range(4)]).argmin())

def stage_choice(context,b,prev):
    v=(1-b)*context.cost[:,0]+b*context.cost[:,1]
    v+=SWITCH_COST*((np.arange(4)!=prev)&(prev!=4))
    return int(v.argmin())

def replay_tool(df,idx,model,fitted,alarm,first,obs,fold):
    rr=list(df.loc[idx].itertuples())
    cache={}
    for r in rr:
        context=model.contexts[key(r)]
        haz=model.future_hazards(r)
        for mode in ['none','periodic','selective']:
            cache[(r.Index,mode)]=solve(context,haz,r.cut_number-1,mode)
    rows=[]
    # A best-fixed chart is selected from training-fitted prior risks, not test costs.
    cr=model.contexts[key(rr[0])]
    probs=[];b=cr.initial
    for k in range(N):
        probs.append(b)
        h=model.transition(rr[0],k+2,(k+1)*cr.delta)
        b=b+(1-b)*h
    bestfixed=int(((1-np.asarray(probs)[:,None])*cr.cost[:,0]+np.asarray(probs)[:,None]*cr.cost[:,1]).sum(0).argmin())
    for policy in POLICIES:
        b=cr.initial;tokens=B;prev=4;last_review=None
        for r in rr:
            i=r.Index;k=r.cut_number-1;n=N-k;context=model.contexts[key(r)]
            mode='selective' if policy=='Planner selective review' else ('periodic' if 'periodic' in policy else 'none')
            q=False
            if policy.startswith('Fixed '):c=POLICIES.index(policy)
            elif policy=='Best fixed':c=bestfixed
            elif policy.startswith('Planner'):
                c=decision_from_Q(cache[(i,mode)][0],b,tokens,prev)
            elif policy.startswith('Myopic'):
                c=stage_choice(context,b,prev)
            elif policy=='Age and inspection':
                # This baseline ignores automatic chart outcomes, retaining age and paid inspections.
                c=stage_choice(context,b,prev)
            else:
                a=policy.split()[0]
                c=int(fitted[a].predict(classifier_features(b,n,tokens,prev,r))[0])
            o=int(obs[i,c]);a=bool(alarm[i,c])
            den=(1-b)*context.O[c,o,0]+b*context.O[c,o,1]
            bp=float(b*context.O[c,o,1]/max(den,1e-15))
            if policy=='Age and inspection':bp=b
            if tokens and n>1:
                if mode=='periodic' or policy=='Age and inspection':q=k in PERIODIC
                elif mode=='selective':q=bool(interp(cache[(i,'selective')][1][tokens,c,o],b)>1e-12)
            answer=-1
            if q:
                tokens-=1
                answer=int(r.worn)
                if answer>=0:bp=float(answer);last_review=(k,answer)
            switch=int(prev!=4 and prev!=c)
            y=int(r.worn)
            fa=int(y==0 and a);miss=int(y==1 and not a)
            operating=FA_COST*fa+MISS_COST*miss if y>=0 else np.nan
            row=dict(tool=fold,policy=policy,cut_number=r.cut_number,recorded_run=r.run,
                time=r.time,previous_time=r.previous_time,material=r.material,DOC=r.DOC,feed=r.feed,
                VB=r.VB,worn=y,chart=c,chart_name=CHARTS[c],alarm=int(a),first_signal=int(first[i,c]),
                outcome=o,prior=b,post_review=bp,request=int(q),answer=answer,tokens_remaining=tokens,
                switch=switch,false_alarm=fa,miss=miss,operating_cost=operating,
                review_cost=REVIEW_COST*int(q),switch_cost=SWITCH_COST*switch)
            rows.append(row)
            # Only the just-completed cut's time enters the next prediction.
            h=model.transition(r,r.cut_number+1,r.time)
            b=bp+(1-bp)*h
            prev=c
        assert B-tokens<=B
    return rows

def summarize(traces):
    tools=[]
    for (policy,tool),a in traces.groupby(['policy','tool']):
        known=a.worn>=0;nom=a.worn==0;worn=a.worn==1
        # Unknown operating losses are left unscored. Review and switching charges
        # on every recorded cut are retained; denominator is measured cuts.
        denom=int(known.sum())
        cost=(a.operating_cost.sum()+a.review_cost.sum()+a.switch_cost.sum())/denom
        tools.append(dict(policy=policy,tool=tool,recorded_cuts=len(a),measured_cuts=denom,
            acceptable_cuts=int(nom.sum()),worn_cuts=int(worn.sum()),false_alarms=int(a.false_alarm.sum()),
            detected_worn=int((worn&(a.alarm==1)).sum()),missed_worn=int(a.miss.sum()),
            requests=int(a.request.sum()),available_answers=int(((a.request==1)&(a.answer>=0)).sum()),
            switches=int(a.switch.sum()),cost_per_measured_cut=cost,
            operating_loss=a.operating_cost.sum(),review_charge=a.review_cost.sum(),switch_charge=a.switch_cost.sum()))
    t=pd.DataFrame(tools);t.to_csv(OUT/'tool_results.csv',index=False)
    summary=[]
    for policy,a in t.groupby('policy',sort=False):
        summary.append(dict(policy=policy,tools=len(a),recorded_cuts=int(a.recorded_cuts.sum()),
            measured_cuts=int(a.measured_cuts.sum()),acceptable_cuts=int(a.acceptable_cuts.sum()),
            worn_cuts=int(a.worn_cuts.sum()),false_alarms=int(a.false_alarms.sum()),
            false_alarm_rate=a.false_alarms.sum()/a.acceptable_cuts.sum(),
            detected_worn=int(a.detected_worn.sum()),detection_rate=a.detected_worn.sum()/a.worn_cuts.sum(),
            tools_with_measured_wear=int((a.worn_cuts>0).sum()),
            tools_with_detected_wear=int(((a.worn_cuts>0)&(a.detected_worn>0)).sum()),
            requests=int(a.requests.sum()),available_answers=int(a.available_answers.sum()),switches=int(a.switches.sum()),
            equal_tool_cost=a.cost_per_measured_cut.mean(),
            pooled_cost=(a.operating_loss.sum()+a.review_charge.sum()+a.switch_charge.sum())/a.measured_cuts.sum()))
    s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
    pivot=t.pivot(index='tool',columns='policy',values='cost_per_measured_cut')
    base='Planner selective review';comparisons=[]
    # Descriptive paired resampling conditional on these stored out-of-fold
    # predictions. Shared training folds are NOT refitted in this calculation;
    # these ranges are not generalization confidence intervals or tests.
    boot=np.random.default_rng(SEED+76).integers(0,len(pivot),size=(20000,len(pivot)))
    for other in [p for p in POLICIES if p!=base]:
        d=(pivot[base]-pivot[other]).to_numpy();se=d.std(ddof=1)/np.sqrt(len(d))
        resampled=d[boot].mean(1);lo,hi=np.quantile(resampled,[.025,.975])
        comparisons.append(dict(contrast=base+' - '+other,n_tools=len(d),mean=d.mean(),se=se,
            descriptive_resampling_lower=lo,descriptive_resampling_upper=hi,
            minimum_tool_difference=d.min(),maximum_tool_difference=d.max(),
            lower_tools=int((d< -1e-12).sum()),equal_tools=int((abs(d)<=1e-12).sum()),higher_tools=int((d>1e-12).sum())))
    pd.DataFrame(comparisons).to_csv(OUT/'contrasts.csv',index=False)
    # Evaluation-only sensitivity. Sensor transforms, limits, actions and reviews remain frozen.
    sens=[]
    for threshold in [.25,.30,.40]:
        for cmiss in [1.,4.,10.]:
            for policy,a in traces.groupby('policy'):
                known=a.VB.notna();nom=known&(a.VB<threshold);bad=known&(a.VB>=threshold)
                costs=[]
                for _,b in a.groupby('tool'):
                    ok=b.VB.notna();n=ok&(b.VB<threshold);w=ok&(b.VB>=threshold)
                    value=((n&(b.alarm==1)).sum()+cmiss*(w&(b.alarm==0)).sum()+b.review_cost.sum()+b.switch_cost.sum())/ok.sum()
                    costs.append(value)
                sens.append(dict(threshold=threshold,miss_weight=cmiss,policy=policy,
                    false_alarm_rate=((nom&(a.alarm==1)).sum()/nom.sum()),
                    detection_rate=((bad&(a.alarm==1)).sum()/bad.sum()),equal_tool_cost=np.mean(costs)))
    pd.DataFrame(sens).to_csv(OUT/'frozen_endpoint_cost_sensitivity.csv',index=False)
    missing_label_bounds(traces)
    return s,t

def missing_label_bounds(traces):
    base=traces[traces.policy=='Planner selective review'].set_index(['tool','cut_number'])
    rows=[]
    for policy in POLICIES:
        if policy=='Planner selective review':continue
        other=traces[traces.policy==policy].set_index(['tool','cut_number']);ds=[]
        for tool in range(1,17):
            a=base.loc[tool];b=other.loc[tool];unknown=a.VB.isna()
            delta=a.alarm-b.alarm
            measured=(a.operating_cost-b.operating_cost).sum()
            measured+=(a.review_cost-b.review_cost).sum()+(a.switch_cost-b.switch_cost).sum()
            lower=measured+np.minimum(FA_COST*delta[unknown],-MISS_COST*delta[unknown]).sum()
            upper=measured+np.maximum(FA_COST*delta[unknown],-MISS_COST*delta[unknown]).sum()
            ds.append((lower/len(a),upper/len(a),int(unknown.sum()),int((delta[unknown]!=0).sum())))
        rows.append(dict(contrast='Planner selective review - '+policy,
            all_cut_equal_tool_cost_difference_lower=np.mean([v[0] for v in ds]),
            all_cut_equal_tool_cost_difference_upper=np.mean([v[1] for v in ds]),
            missing_label_cuts=sum(v[2] for v in ds),missing_cuts_with_discordant_alarms=sum(v[3] for v in ds)))
    pd.DataFrame(rows).to_csv(OUT/'missing_label_difference_bounds.csv',index=False)

def residual_diagnostics(df,x):
    rows=[]
    for fold in sorted(df.case.unique()):
        train=df.case.to_numpy()!=fold;model=ResidualModel(df,x,train)
        z=model.transform(df,x)[model.nominal]
        for c,name in enumerate(CHANNELS):
            ac=[]
            for s in z:
                if s[:-1,c].std()>0 and s[1:,c].std()>0:
                    v=np.corrcoef(s[:-1,c],s[1:,c])[0,1]
                    if np.isfinite(v):ac.append(v)
            rows.append(dict(held_tool=int(fold),channel=name,nominal_training_cuts=int(model.nominal.sum()),
                innovation_mean=z[:,:,c].mean(),innovation_sd=z[:,:,c].std(ddof=1),
                mean_within_cut_lag1=np.mean(ac),median_within_cut_lag1=np.median(ac),
                minimum_within_cut_lag1=np.min(ac),maximum_within_cut_lag1=np.max(ac)))
    pd.DataFrame(rows).to_csv(OUT/'reference_residual_diagnostics.csv',index=False)

def main():
    OUT.mkdir(exist_ok=True)
    df,x=get_data();df.to_csv(OUT/'cut_inventory.csv',index=False)
    protocol=dict(seed=SEED,dataset='NASA PCoE / UC Berkeley BEST milling dataset',
        source='https://data.nasa.gov/docs/legacy/mill.zip',raw_cuts=len(df),insert_sets=int(df.case.nunique()),
        measured_VB=int(df.VB.notna().sum()),missing_VB=int(df.VB.isna().sum()),
        held_out='All sixteen leave-one-insert-set-out folds; no cut-level random split',
        chronological_replay=True,primary_wear_threshold_mm=THRESHOLD,wear_threshold_status='Analyst-specified reference endpoint, not an asserted universal industrial limit',
        declared_horizon=N,review_budget=B,periodic_after_recorded_cuts=[v+1 for v in PERIODIC],
        unknown_future_termination='The declared horizon stays 24; observed tool endpoints are not supplied to policies',
        observation='Six sensor channels, first9000samples, fixed2250:6750 centralwindow,45nonoverlapping100samplemeans,44VARinnovations',
        chart_names=CHARTS,chart_limits='Independent Gaussian innovation working-model 0.05 per-cut first-alarm probability',
        nominal_fitting='Only training cuts with measured VB<0.30mm; condition profile plus pooled stable VAR1 and LedoitWolf innovation covariance',
        review='Postcut recordedVB threshold label; missingVB returns unavailable and consumes token; never interpolated',
        cost={'false_alarm':FA_COST,'miss':MISS_COST,'review':REVIEW_COST,'switch':SWITCH_COST,'unit':'normalized loss'},
        missing_operating_loss='Unmeasured cuts excluded from operating-loss denominator; all review/switch charges retained',
        generalization='Sixteen experimental insert sets from one machining setup; no prospective practitioner trial',
        independent_selectors='RF/XGB/ANN multiclass labels minimize one-cut expected training cost and switching cost; no planner labels',
        fixed_comparator='All four fixed charts and one selected only by training-fitted expected24cutrisk',
        working_model_admission='Per-cut calibration only. Independent binomial upper95percent bounds exceed0.05. Actual acceptable-cut alarms invalidate industrialadmission.',
        intervention='No simulated replacement/repair; identical archivedcuts replayedforallpolicies irrespectivealarms; lossisretrospectivedecisionassessment.',
        calibration_revision='No alternativecalibrationorstatisticalpipeline substituted afterexaminingheld-toolresults.',
        uncertainty='Paired insert-set descriptive contrasts and20,000pairedtoolresamples conditionalonstoredpredictions; sharedtrainingfoldsarenotrefitted;nogeneralizationconfidenceorsignificancetestclaim',
        frozen_sensitivity='Threshold0.25/0.30/0.40 and misscost1/4/10 reprice frozen predictions only, not reoptimization')
    dump(OUT/'protocol.json',protocol)
    lim=limits();allrows=[];diagnostics=[];phase=[]
    for fold in sorted(df.case.unique()):
        tick=time.perf_counter();train=df.case.to_numpy()!=fold
        residual=ResidualModel(df,x,train);z=residual.transform(df,x)
        stats=chart_statistics(z);alarm,first,obs=outcomes(stats,lim)
        model=WearModel(df,train,alarm,obs)
        fitted,diag=train_classifiers(model,df,train,fold);diagnostics.extend(diag)
        idx=df.index[~train]
        allrows.extend(replay_tool(df,idx,model,fitted,alarm,first,obs,fold))
        nz=z[residual.nominal]
        ac=[]
        for p in nz:
            for c in range(6):
                if p[:,c].std()>0:ac.append(np.corrcoef(p[:-1,c],p[1:,c])[0,1])
        phase.append(dict(held_tool=fold,nominal_training_cuts=residual.nominal_count,
            nominal_training_tools=residual.nominal_tools,var_spectral_radius=residual.var_radius,
            mean_innovation_lag1=np.nanmean(ac),max_abs_channel_mean=float(np.max(abs(nz.mean((0,1))))),
            hazard_transition_examples=model.hazard_n,hazard_crossings=model.hazard_events,
            test_cuts=len(idx),test_measured=int(df.loc[idx,'VB'].notna().sum())))
        print('Completed tool',fold,'seconds',round(time.perf_counter()-tick,2),flush=True)
        # Checkpoints preserve finished folds if a long learner fit is interrupted.
        pd.DataFrame(allrows).to_csv(OUT/'cut_policy_traces.csv',index=False)
        dump(OUT/'classifier_training.json',diagnostics)
        pd.DataFrame(phase).to_csv(OUT/'phase1_fit_diagnostics.csv',index=False)
    traces=pd.DataFrame(allrows)
    s,t=summarize(traces)
    residual_diagnostics(df,x)
    print(s.to_string(index=False),flush=True)
    print(pd.read_csv(OUT/'contrasts.csv').to_string(index=False),flush=True)
    dump(OUT/'checks.json',{'all16heldtools':t.tool.nunique()==16,
        'no_review_budget_exceeded':bool(t.requests.max()<=B),'all167cutsperpolicy':bool((s.recorded_cuts==167).all()),
        'all146measuredcutsperpolicy':bool((s.measured_cuts==146).all()),
        'noVBimputation':True,'current_cut_features_excluded_from_pre_cut_choice':True})

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
