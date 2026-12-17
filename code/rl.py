"""Empirical-model RL for chart choice and budgeted post-run review.

The observation kernel is learned from selection banks only. Bellman planning
uses a one-dimensional belief grid; runtime belief filtering uses the full
joint outcome/response kernel. No kernel parameter is fitted during replay.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclasses.dataclass(frozen=True)
class Config:
    horizon: int = 24
    budget: int = 4
    grid_size: int = 81
    stay: float = 0.95
    review_error: float = 0.10
    review_missing: float = 0.10
    review_cost: float = 0.01
    switch_cost: float = 0.005
    pseudocount: float = 0.5
    initial_belief: float = 0.5


POLICIES = ["fixed_no_review", "myopic_no_review", "planning_no_review",
            "myopic_periodic_review", "planning_periodic_review",
            "planning_random_review", "planning_early_review",
            "planning_selective_review", "regime_oracle"]
PLANNING_MODES = ["none", "periodic", "random", "early", "selective"]


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def outcome_bin(T, H):
    return np.searchsorted(np.array([.05, .15, .35, .65, 1.0])*H,
                           np.asarray(T), side="left")


def regime_weights(S):
    if S < 2:
        raise ValueError("At least two scenarios are required")
    w = np.full((2, S), .2/(S-1))
    w[0, 0] = .8
    w[1, -1] = .8
    return w


def response_channel(S, error, missing):
    if not (0 <= error <= 1 and 0 <= missing <= 1):
        raise ValueError("Invalid channel probability")
    h = np.full((S, S+1), (1-missing)*error/(S-1))
    h[:, -1] = missing
    h[np.arange(S), np.arange(S)] = (1-missing)*(1-error)
    return h


def fit_model(selection_T, meta, config=Config()):
    t = np.asarray(selection_T)
    S, C, R = t.shape
    H = int(meta["H"])
    if np.any((t < 1) | (t > H+1)):
        raise ValueError("Run lengths outside declared support")
    feasible = np.asarray(meta["certified"], bool)
    if len(feasible) != C or not feasible.any():
        raise ValueError("No certified action or invalid certificate mask")
    obs = outcome_bin(t, H)
    p = np.empty((S, C, 6))
    for s in range(S):
        for c in range(C):
            p[s, c] = (np.bincount(obs[s,c], minlength=6)+config.pseudocount)/(R+6*config.pseudocount)
    weights = regime_weights(S)
    channel = response_channel(S, config.review_error, config.review_missing)
    marginal = np.einsum("zs,sco->coz", weights, p)
    joint = np.einsum("zs,sco,sy->coyz", weights, p, channel)
    scenario_cost = np.minimum(t, H).mean(axis=-1)/H
    cost = np.einsum("zs,sc->cz", weights, scenario_cost)
    model = {"O": marginal, "K": joint, "cost": cost,
             "scenario_O": p, "scenario_cost": scenario_cost,
             "weights": weights, "channel": channel, "feasible": feasible,
             "H": np.array(H), "config_json": np.array(json.dumps(dataclasses.asdict(config))),
             "meta_json": np.array(json.dumps(meta, sort_keys=True))}
    if not np.allclose(joint.sum(axis=2), marginal, atol=1e-13):
        raise AssertionError("Joint/marginal inconsistency")
    if not np.allclose(joint.sum(axis=(1,2)), 1, atol=1e-13):
        raise AssertionError("Joint kernel not normalized")
    return model


def predict(posterior, stay):
    return (1-stay)+(2*stay-1)*np.asarray(posterior)


def belief_information(model, b):
    """Arrays C,O,G and C,O,Y,G, using PRE-outcome belief b."""
    b = np.asarray(b)
    O, K = model["O"], model["K"]
    po = O[:,:,0,None]*(1-b)+O[:,:,1,None]*b
    p1o = O[:,:,1,None]*b/po
    poy = K[:,:,:,0,None]*(1-b)+K[:,:,:,1,None]*b
    # Responses having zero channel probability are harmless zero-weight terms.
    p1oy = np.divide(K[:,:,:,1,None]*b, poy,
                    out=np.broadcast_to(p1o[:,:,None,:],poy.shape).copy(), where=poy>0)
    return po, p1o, poy/po[:,:,None,:], p1oy


def solve(model, config, mode):
    """Bellman grid values and action Q values; all costs undiscounted."""
    if mode not in PLANNING_MODES:
        raise ValueError(mode)
    C = model["cost"].shape[0]
    G, B, N = config.grid_size, config.budget, config.horizon
    grid = np.linspace(0,1,G)
    V = np.zeros((N+1,B+1,C+1,G), np.float64)
    Q = np.zeros((N+1,B+1,C+1,C,G), np.float64)
    po, p1o, py, p1oy = belief_information(model, grid)
    bo, by = predict(p1o,config.stay), predict(p1oy,config.stay)
    immediate = model["cost"][:,0,None]*(1-grid)+model["cost"][:,1,None]*grid
    change = np.full((C+1,C), config.switch_cost)
    change[np.arange(C),np.arange(C)] = 0
    change[C,:] = 0
    for n in range(1,N+1):
        episode = N-n
        for m in range(B+1):
            no = np.empty_like(bo)
            for c in range(C):
                no[c] = np.interp(bo[c], grid, V[n-1,m,c])
            if m and n>1 and mode != "none":
                yes = np.empty_like(no)
                for c in range(C):
                    v = np.interp(by[c], grid, V[n-1,m-1,c])
                    yes[c] = config.review_cost+(py[c]*v).sum(axis=1)
                if mode == "selective":
                    continuation = np.minimum(no,yes)
                elif mode == "periodic":
                    continuation = yes if episode % 6 == 0 else no
                elif mode == "early":
                    continuation = yes
                else:
                    chance = min(1.0,m/(n-1))
                    continuation = (1-chance)*no+chance*yes
            else:
                continuation = no
            cost = immediate+(po*continuation).sum(axis=1)
            q = change[:,:,None]+cost[None,:,:]
            q[:,~model["feasible"],:] = np.inf
            Q[n,m] = q
            V[n,m] = q.min(axis=1)
    return {"V":V,"Q":Q}


def solve_oracle(model, config):
    C = len(model["feasible"])
    N = config.horizon
    V = np.zeros((N+1,C+1,2))
    Q = np.zeros((N+1,C+1,C,2))
    tr = np.array([[config.stay,1-config.stay],[1-config.stay,config.stay]])
    change = np.full((C+1,C),config.switch_cost)
    change[np.arange(C),np.arange(C)]=0
    change[C]=0
    for n in range(1,N+1):
        q = model["cost"]+V[n-1,:C]@tr.T
        Q[n] = q[None,:,:]+change[:,:,None]
        Q[n,:,~model["feasible"],:] = np.inf
        V[n] = Q[n].min(axis=1)
    return Q


def interp_values(V, n, m, c, b):
    b,m,c = np.broadcast_arrays(np.asarray(b),np.asarray(m),np.asarray(c))
    pos = np.clip(b,0,1)*(V.shape[-1]-1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo+1,V.shape[-1]-1)
    f = pos-lo
    return (1-f)*V[n,m,c,lo]+f*V[n,m,c,hi]


def choose_chart(model, plan, n, m, previous, b):
    Q=plan["Q"]
    b,m,previous=np.broadcast_arrays(np.atleast_1d(b),np.atleast_1d(m),np.atleast_1d(previous))
    pos=np.clip(b,0,1)*(Q.shape[-1]-1)
    lo=np.floor(pos).astype(int); hi=np.minimum(lo+1,Q.shape[-1]-1); f=pos-lo
    C=len(model["feasible"])
    c=np.arange(C)[None,:]
    q0=Q[n,m[:,None],previous[:,None],c,lo[:,None]]
    q1=Q[n,m[:,None],previous[:,None],c,hi[:,None]]
    # Multiplication of inf by zero is avoided for rejected charts.
    vals=np.where(model["feasible"][None,:],
                  (1-f[:,None])*np.where(np.isfinite(q0),q0,0)+f[:,None]*np.where(np.isfinite(q1),q1,0),np.inf)
    return vals.argmin(axis=1)


def automatic_posterior(model,b,c,o):
    k=model["O"][c,o]
    return k[...,1]*b/(k[...,0]*(1-b)+k[...,1]*b)


def reviewed_posterior(model,b,c,o,y):
    k=model["K"][c,o,y]
    den=k[...,0]*(1-b)+k[...,1]*b
    if np.any(den<=0):
        raise ValueError("Response has zero probability under specified response model")
    return k[...,1]*b/den


def query_advantage(model,plan,config,n,m,c,o,b):
    """Net advantage: no-review continuation minus review cost/continuation."""
    b,m,c,o=np.broadcast_arrays(np.atleast_1d(b),np.atleast_1d(m),np.atleast_1d(c),np.atleast_1d(o))
    out=np.full(b.shape,-np.inf)
    active=(m>0)&(n>1)
    if not active.any():return out
    ba,ma,ca,oa=b[active],m[active],c[active],o[active]
    auto=automatic_posterior(model,ba,ca,oa)
    no=interp_values(plan["V"],n-1,ma,ca,predict(auto,config.stay))
    k=model["K"][ca,oa]
    joint=k[:,:,0]*(1-ba[:,None])+k[:,:,1]*ba[:,None]
    probs=joint/joint.sum(axis=1,keepdims=True)
    post=np.divide(k[:,:,1]*ba[:,None],joint,out=np.broadcast_to(auto[:,None],joint.shape).copy(),where=joint>0)
    vy=interp_values(plan["V"],n-1,ma[:,None]-1,ca[:,None],predict(post,config.stay))
    out[active]=no-config.review_cost-(probs*vy).sum(axis=1)
    return out


def solve_all(model,config):
    return {mode:solve(model,config,mode) for mode in PLANNING_MODES}


def save_model(path,model,plans,config):
    items=dict(model)
    items["config_json"]=np.array(json.dumps(dataclasses.asdict(config),sort_keys=True))
    for mode,p in plans.items():
        items[mode+"_V"]=p["V"]
        items[mode+"_Q"]=p["Q"]
    np.savez_compressed(path,**items)


def load_model(path):
    with np.load(path,allow_pickle=False) as z:
        model={k:z[k] for k in ("O","K","cost","scenario_O","scenario_cost","weights","channel","feasible","H","config_json","meta_json")}
        plans={mode:{"V":z[mode+"_V"],"Q":z[mode+"_Q"]} for mode in PLANNING_MODES if mode+"_V" in z}
    config=Config(**json.loads(str(model["config_json"])))
    return model,plans,config


def replay(model,plans,config,test_T,campaigns=400,seed=20261024,environment=None):
    """Shared latent paths/scenarios/bank indices/answers across all policies."""
    env={"stay":config.stay,"review_error":config.review_error,"review_missing":config.review_missing}
    if environment:env.update(environment)
    S,C,R=test_T.shape; M,N=campaigns,config.horizon
    rng=np.random.default_rng(seed)
    z=np.zeros((M,N),np.int8);z[:,0]=rng.random(M)<config.initial_belief
    for k in range(1,N):z[:,k]=np.where(rng.random(M)<env["stay"],z[:,k-1],1-z[:,k-1])
    u=rng.random((M,N));cum=np.cumsum(model["weights"],axis=1)
    scenarios=(u[:,:,None]>cum[z]).sum(axis=2).clip(0,S-1)
    reps=rng.integers(R,size=(M,N))
    chan=response_channel(S,env["review_error"],env["review_missing"])
    ans=(rng.random((M,N,1))>np.cumsum(chan,axis=1)[scenarios]).sum(axis=2).clip(0,S)
    random_schedule=np.zeros((M,N),bool)
    for i in range(M):
        random_schedule[i,rng.choice(N-1,size=min(config.budget,N-1),replace=False)]=True
    shape=(len(POLICIES),M,N)
    records={"chart":np.zeros(shape,np.int8),"T":np.zeros(shape,np.int16),
             "outcome":np.zeros(shape,np.int8),"query":np.zeros(shape,bool),
             "answer":np.full(shape,-1,np.int8),"b_prior":np.zeros(shape,np.float32),
             "b_posterior":np.zeros(shape,np.float32),"b_next":np.zeros(shape,np.float32),
             "advantage":np.full(shape,np.nan,np.float32),"loss":np.zeros(shape,np.float32),
             "switch":np.zeros(shape,bool),"remaining_budget":np.zeros(shape,np.int8)}
    campaign=[]
    oracle=solve_oracle(model,config)
    initial_cost=model["cost"]@np.array([1-config.initial_belief,config.initial_belief])
    fixed=np.where(model["feasible"],initial_cost,np.inf).argmin()
    for ip,policy in enumerate(POLICIES):
        b=np.full(M,config.initial_belief);previous=np.full(M,C,int);m=np.full(M,config.budget,int)
        total_detect=np.zeros(M);total_review=np.zeros(M);total_switch=np.zeros(M)
        for k in range(N):
            n=N-k
            if policy=="fixed_no_review":c=np.full(M,fixed)
            elif policy.startswith("myopic"):
                v=model["cost"][:,0][None,:]*(1-b[:,None])+model["cost"][:,1][None,:]*b[:,None]
                v+=config.switch_cost*((previous[:,None]!=np.arange(C))&(previous[:,None]!=C))
                v[:,~model["feasible"]]=np.inf;c=v.argmin(axis=1)
            elif policy=="regime_oracle":
                c=oracle[n,previous,:,z[:,k]].argmin(axis=1)
                b=z[:,k].astype(float)
            else:
                mode={"planning_no_review":"none","planning_periodic_review":"periodic",
                      "planning_random_review":"random","planning_early_review":"early",
                      "planning_selective_review":"selective"}[policy]
                c=choose_chart(model,plans[mode],n,m,previous,b)
            t=test_T[scenarios[:,k],c,reps[:,k]];o=outcome_bin(t,int(model["H"]))
            auto=automatic_posterior(model,b,c,o)
            advantage=np.full(M,np.nan)
            if policy=="planning_selective_review":
                advantage=query_advantage(model,plans["selective"],config,n,m,c,o,b)
                query=(advantage>0)&(m>0)&(n>1)
            elif "periodic" in policy:query=np.full(M,k%6==0)&(m>0)&(n>1)
            elif policy=="planning_early_review":query=(m>0)&(n>1)
            elif policy=="planning_random_review":query=random_schedule[:,k]&(m>0)&(n>1)
            else:query=np.zeros(M,bool)
            post=auto.copy()
            if query.any():post[query]=reviewed_posterior(model,b[query],c[query],o[query],ans[query,k])
            next_b=predict(post,config.stay)
            switched=(previous!=C)&(previous!=c)
            loss=np.minimum(t,int(model["H"]))/int(model["H"])
            total_detect+=loss;total_review+=query*config.review_cost;total_switch+=switched*config.switch_cost
            m-=query
            for key,val in (("chart",c),("T",t),("outcome",o),("query",query),("b_prior",b),
                            ("b_posterior",post),("b_next",next_b),("advantage",advantage),
                            ("loss",loss),("switch",switched),("remaining_budget",m)):
                records[key][ip,:,k]=val
            records["answer"][ip,query,k]=ans[query,k]
            b=next_b;previous=c
        for i in range(M):
            campaign.append({"policy":policy,"campaign":i,"cost":float(total_detect[i]+total_review[i]+total_switch[i]),
                             "detection_cost":float(total_detect[i]),"review_cost":float(total_review[i]),
                             "switch_cost":float(total_switch[i]),"reviews":int(records["query"][ip,i].sum()),
                             "switches":int(records["switch"][ip,i].sum())})
    records.update({"regime":z,"scenario":scenarios.astype(np.int8),"replicate":reps.astype(np.int16),
                    "available_answer":ans.astype(np.int8),"random_schedule":random_schedule,
                    "policy_names":np.array(POLICIES),"environment_json":np.array(json.dumps(env))})
    if records["query"][:,:,-1].any():raise AssertionError("Final-run query")
    if np.any(records["query"].sum(axis=-1)>config.budget):raise AssertionError("Budget exceeded")
    if not np.all(model["feasible"][records["chart"]]):raise AssertionError("Uncertified action")
    return campaign,records


def self_test():
    rng=np.random.default_rng(4)
    t=rng.integers(1,102,size=(4,3,60))
    meta={"H":100,"gamma":25,"certified":[True,False,True],"chart_names":["A","B","C"],"scenarios":["s0","s1","s2","s3"]}
    cfg=Config(horizon=6,budget=2,grid_size=11)
    model=fit_model(t,meta,cfg);plans=solve_all(model,cfg)
    b=np.array([.05,.2,.5,.95]);c=np.array([0,2,0,2]);o=np.array([1,3,5,2])
    a=automatic_posterior(model,b,c,o)
    missing=reviewed_posterior(model,b,c,o,np.full(4,4))
    assert np.allclose(a,missing)
    assert np.isneginf(query_advantage(model,plans["selective"],cfg,1,np.ones(4,int),c,o,b)).all()
    assert np.isneginf(query_advantage(model,plans["selective"],cfg,3,np.zeros(4,int),c,o,b)).all()
    assert np.allclose(plans["selective"]["V"][:,0],plans["none"]["V"][:,0])
    campaigns,rec=replay(model,plans,cfg,t,campaigns=12,seed=12)
    assert not (rec["chart"]==1).any()
    assert np.allclose(rec["query"][5].sum(axis=-1),cfg.budget)
    # A one-chart model cannot benefit from information; positive query charge.
    m1=fit_model(t[:,:1],{**meta,"certified":[True]},cfg)
    p1=solve(m1,cfg,"selective")
    gain=query_advantage(m1,p1,cfg,6,np.full(4,2),np.zeros(4,int),o,b)
    assert np.all(gain<0)
    # Horizon-one action equals the independently computed immediate argmin.
    for bb in (0,.2,.7,1):
        chosen=choose_chart(model,plans["selective"],1,2,3,bb)[0]
        costs=model["cost"]@np.array([1-bb,bb]);costs[~model["feasible"]]=np.inf
        assert chosen==costs.argmin()
    return {"status":"passed","checks":["joint_normalization","missing_uninformative","no_terminal_query","zero_budget_equivalence","certified_actions_only","random_exact_budget","common_best_no_query","one_step_optimum"]}


if __name__=="__main__":
    print(json.dumps(self_test(),indent=2))
