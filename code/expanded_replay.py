"""Fast paired replay for the prespecified extension; all models stay frozen.

Builds a small local C++ kernel (g++ required) and uses NumPy for all seeded
random draws. No fitted parameters are inferred from assessment tapes.
"""
from __future__ import annotations
import ctypes, dataclasses, hashlib, json, subprocess, tempfile
from pathlib import Path
import numpy as np
from rl import Config, response_channel, fit_model, solve

ROOT=Path(__file__).resolve().parents[1]
_LIB=None

def _library():
    global _LIB
    if _LIB is None:
        src=Path(__file__).with_name('expanded_kernel.cpp')
        digest=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        target=Path(tempfile.gettempdir())/f'qrei_expanded_{digest}.so'
        if not target.exists():
            tmp=target.with_suffix(f'.{__import__("os").getpid()}.tmp.so')
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
            tmp.replace(target)
        _LIB=ctypes.CDLL(str(target))
        _LIB.replay_kernel.argtypes=[ctypes.c_int]*9+[ctypes.c_double]*6+[ctypes.c_void_p]*20+[ctypes.c_int]
        _LIB.replay_kernel.restype=None
    return _LIB

def draw_tape(model, config, test_T, campaigns, seed, environment=None):
    """Independent campaigns with common latent paths for all policies.

    Environment can set stay, review_error, review_missing (scalars or N-long
    arrays), scenario_missing (S-long), biased_error (incorrect label s+1), or
    weights (2 by S). Constant ordinary laws match rl.replay random draws.
    """
    env=dict(environment or {})
    S,C,R=test_T.shape;M,N=campaigns,config.horizon
    def seq(key, default):
        return np.broadcast_to(np.asarray(env.get(key,default),float),(N,))
    stays=seq('stay',config.stay);errors=seq('review_error',config.review_error)
    missing=seq('review_missing',config.review_missing)
    if any(np.any((v<0)|(v>1)) for v in [stays,errors,missing]):raise ValueError('Probability outside [0,1]')
    rng=np.random.default_rng(seed)
    z=np.zeros((M,N),np.int8);z[:,0]=rng.random(M)<config.initial_belief
    for k in range(1,N):z[:,k]=np.where(rng.random(M)<stays[k],z[:,k-1],1-z[:,k-1])
    weights=np.asarray(env.get('weights',model['weights']),float)
    if weights.shape!=(2,S) or not np.allclose(weights.sum(1),1):raise ValueError('Invalid regime weights')
    scenarios=(rng.random((M,N,1))>np.cumsum(weights,axis=1)[z]).sum(axis=2).clip(0,S-1)
    reps=rng.integers(R,size=(M,N))
    channels=np.stack([response_channel(S,errors[k],missing[k]) for k in range(N)])
    if env.get('biased_error',False):
        channels[:,:,:]=0
        for k in range(N):
            for s in range(S):
                channels[k,s,s]=(1-missing[k])*(1-errors[k])
                channels[k,s,(s+1)%S]=(1-missing[k])*errors[k]
                channels[k,s,S]=missing[k]
    if 'scenario_missing' in env:
        sm=np.asarray(env['scenario_missing'],float)
        if sm.shape!=(S,) or np.any((sm<0)|(sm>1)):raise ValueError('Invalid scenario missing rates')
        for k in range(N):
            channels[k,:,:S]*=(1-sm)[:,None]/np.maximum(1-missing[k],1e-300)
            channels[k,:,S]=sm
    answer=(rng.random((M,N,1))>np.cumsum(channels,axis=2)[np.arange(N)[None,:],scenarios]).sum(axis=2).clip(0,S)
    return {'regime':np.ascontiguousarray(z,dtype=np.int8),
            'scenario':np.ascontiguousarray(scenarios,dtype=np.int8),
            'replicate':np.ascontiguousarray(reps,dtype=np.int32),
            'answer':np.ascontiguousarray(answer,dtype=np.int8)}

def factorized_model(model):
    """Deliberate ablation: incorrectly assert O independent of Y given Z."""
    result=dict(model)
    y_given_z=model['weights']@model['channel']
    result['K']=np.einsum('coz,zy->coyz',model['O'],y_given_z)
    assert np.allclose(result['K'].sum(axis=2),result['O'])
    return result

def replay_policy(model, plan, config, test_T, tape, mode='selective',
                  actual_review_cost=None, actual_switch_cost=None,
                  query_tolerance=1e-12, trace=False):
    """Return independent per-campaign arrays conditional on banks and law.

    Modes are none/selective/periodic. Planner and actual charges may differ;
    actual charges must be common across policies when comparing costs.
    """
    codes={'none':0,'selective':1,'periodic':2}
    if mode not in codes:raise ValueError(mode)
    S,C,R=test_T.shape;M,N=tape['regime'].shape
    if N!=config.horizon:raise ValueError('Tape and policy horizon disagree')
    floats={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in [('O',model['O']),('K',model['K']),('V',plan['V']),('Q',plan['Q'])]}
    arrays=[floats['O'],floats['K'],floats['V'],floats['Q'],np.ascontiguousarray(model['feasible'],dtype=np.uint8),np.ascontiguousarray(test_T,dtype=np.int16)]
    arrays += [np.ascontiguousarray(tape[k],dtype=dt) for k,dt in [('regime',np.int8),('scenario',np.int8),('replicate',np.int32),('answer',np.int8)]]
    result={k:np.zeros(M,np.float64) for k in ['detection_cost','reviews','switches','brier','cost']}
    arrays += list(result.values())
    tr={'chart':np.empty((M,N) if trace else (1,),np.int8),
        'query':np.empty((M,N) if trace else (1,),np.uint8),
        'prior':np.empty((M,N) if trace else (1,),np.float64),
        'posterior':np.empty((M,N) if trace else (1,),np.float64),
        'advantage':np.empty((M,N) if trace else (1,),np.float64)}
    arrays+=list(tr.values())
    # Ten input arrays, five aggregate outputs, and five optional trace outputs.
    args=[M,N,config.budget,config.grid_size,C,S,R,int(model['H']),codes[mode],
          config.stay,config.initial_belief,config.review_cost,
          config.review_cost if actual_review_cost is None else actual_review_cost,
          config.switch_cost if actual_switch_cost is None else actual_switch_cost,query_tolerance]
    _library().replay_kernel(*args,*[a.ctypes.data for a in arrays],int(trace))
    if not all(np.isfinite(v).all() for v in result.values()):raise FloatingPointError('Nonfinite replay result')
    if trace:result['trace']=tr
    return result

def self_test():
    """Meaningful independent comparison with original vectorized implementation."""
    from rl import replay, solve_all, POLICIES
    rng=np.random.default_rng(74911)
    a=rng.integers(1,302,size=(4,3,90))
    meta={'H':300,'certified':[True,False,True]}
    cfg=Config(horizon=12,budget=2,grid_size=31)
    model=fit_model(a,meta,cfg);plans=solve_all(model,cfg)
    old,rec=replay(model,plans,cfg,a,campaigns=79,seed=4427)
    tape=draw_tape(model,cfg,a,79,4427)
    assert np.array_equal(tape['regime'],rec['regime'])
    assert np.array_equal(tape['scenario'],rec['scenario'])
    assert np.array_equal(tape['replicate'],rec['replicate'])
    assert np.array_equal(tape['answer'],rec['available_answer'])
    checks=[]
    for mode,name in [('none','planning_no_review'),('selective','planning_selective_review'),('periodic','planning_periodic_review')]:
        v=replay_policy(model,plans[mode],cfg,a,tape,mode,query_tolerance=0,trace=True)
        ref=[r for r in old if r['policy']==name];ip=POLICIES.index(name)
        for key in ['cost','detection_cost','reviews','switches']:
            assert np.allclose(v[key],[r[key] for r in ref],atol=2e-13),key
        assert np.array_equal(v['trace']['chart'],rec['chart'][ip])
        assert np.array_equal(v['trace']['query'],rec['query'][ip])
        assert np.allclose(v['trace']['posterior'],rec['b_posterior'][ip],atol=3e-8)
        checks.append(name)
    return {'status':'passed','campaigns':79,'horizon':12,'policies':checks,'tape_exact':True,
            'cost_absolute_tolerance':2e-13,'policy_actions_exact':True,'uncertified_chart_excluded':True}

if __name__=='__main__':print(json.dumps(self_test(),indent=2))
