"""Frozen-policy audit of decision explanations; no new policy performance claim.

Run --preflight before --run. The run refuses an existing output directory.
A protocol, source hashes and existing model/bank hashes are frozen before
any fresh campaign tape is generated. Exact rational sensitivity regions and
floating replay agreement answer separate questions and are reported as such.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl import Config, load_model, choose_chart, query_advantage, outcome_bin
from expanded_replay import draw_tape, replay_policy
from decision_explanations import (chart_certificate, query_certificate,
    chart_regions, query_regions, containing_region, region_label,
    serialize_regions)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/decision_explanations'
SCHEMAS = ['continuous_univariate', 'binomial_univariate', 'poisson_univariate',
           'continuous_multivariate', 'multinomial_multivariate']
TASKS = [f'{schema}_{j:03d}' for schema in SCHEMAS for j in (0, 4)]
LAWS = [('nominal', {}), ('persistence_0p5', {'stay': .5})]
CAMPAIGNS = 250
QUERY_TOLERANCE = 1e-12
NUMERICAL_TOLERANCE = 2e-12
BOUNDARY_EXCLUSION = 1e-10
PROBE_BELIEFS = 101


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def seed_for(tid, law):
    key = f'QREI-decision-explanations-20261031-v1:{tid}:{law}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def model_path(tid):
    return ROOT / 'results/grid/models' / f'{tid}_g81.npz'


def specification():
    return {
        'study': 'Faithful cost decomposition and exact stored-table belief regions',
        'tasks': TASKS, 'laws': [{'name': name, 'environment': env} for name, env in LAWS],
        'campaigns_per_task_law': CAMPAIGNS, 'horizon': 24,
        'fresh_decision_states': len(TASKS) * len(LAWS) * CAMPAIGNS * 24,
        'policy': 'Existing frozen selective 81-point model; no refitting or tuning',
        'seed_rule': 'First8 SHA256bytes little endian of QREI-decision-explanations-20261031-v1:{task}:{law}',
        'query_tolerance': QUERY_TOLERANCE,
        'numerical_absolute_tolerance': NUMERICAL_TOLERANCE,
        'chart_explanation': 'Alternative minus selected stored-Q interpolation; nodal detection, switching and continuation residual interpolated with identical runtime weights',
        'query_explanation': 'Information component minus token opportunity component minus review charge; raw signed components retained',
        'backend_distinction': 'C++ query weights divide by stored O outcome probability; original Python function divides by sum of stored K joint probabilities. Each normalization is reconstructed and their difference is measured.',
        'scope': 'Numerical agreement on fresh fixed-bank simulated campaign tapes, and exact real-arithmetic regions conditional on frozen binary64 table constants; no causal, model-uncertainty, policy-performance or industrial validation claim',
        'exact_regions': {
            'states': 'All 24states of campaign0 in each of20fresh task-law cells, plus all48states of the two original prespecified selective worked trajectories',
            'chart': 'All common grid knots and pairwise affine roots; exact Fraction arithmetic with smallest-index tie rule',
            'query': 'Outcome-normalized C++ adapter at tolerance1e-12; grid-knot preimages under all Bayesian updates, then exact affine roots after multiplication by positive O probability',
            'original_case_query_scope': 'Original case states are re-evaluated by the outcome-normalized adapter for the interval audit; original-Python cost components are also reported. This is not a claim of bitwise equivalence between backends.',
            'radius': 'Distance from recorded belief to nearest different-decision region, capped at1, with exact endpoint inclusion; full-domain states explicitly tagged',
            'structural_states': 'No tokens or one run left yields no-query over the entire belief domain',
            'float_probe_check': f'{PROBE_BELIEFS}equally spaced beliefs in[0,1] per state; near-boundary probes within{BOUNDARY_EXCLUSION}reported separately, not silently passed',
            'mathematical_scope': 'Stored constants treated as exact rationals and interpolation evaluated over real inputs; floating arithmetic is evaluated only through the separately reported finite audit'
        },
        'prespecified_cases': ['continuous_multivariate_000/campaign0', 'multinomial_multivariate_000/campaign0'],
        'summary': 'All task-law cells, ties, small and negative components and structural decisions retained; descriptive numerical audit, no multiplicity-adjusted improvement claims',
        'figures': 'Prespecified multinomial run15 query and run16 chart comparison; all528state sensitivity radii and complete fresh query-component scatter'
    }


def freeze():
    protocol = ROOT / 'protocol_decision_explanations.json'
    if OUT.exists():
        raise RuntimeError('Output path already exists; refusing reuse of an audit run')
    if protocol.exists():
        raise RuntimeError('Protocol already exists; refusing silent overwrite')
    sources = ['decision_explanations.py', 'decision_explanation_study.py',
               'rl.py', 'expanded_replay.py', 'expanded_kernel.cpp']
    payload = {'created_utc': utc(), 'specification': specification(),
               'source_sha256': {s: sha(ROOT / 'code' / s) for s in sources}}
    write_json(protocol, payload)
    OUT.mkdir(parents=True)
    entries = []
    for tid in TASKS:
        p = model_path(tid)
        bank = ROOT / 'data/banks' / f'{tid}.npz'
        entries.append({'task_id': tid, 'model_path': str(p.relative_to(ROOT)),
                        'model_sha256': sha(p), 'bank_sha256': sha(bank),
                        'metadata_sha256': sha(bank.with_suffix('.json'))})
    registry = {'created_utc': utc(), 'protocol_sha256': sha(protocol),
                'frozen_before_new_tapes': True, 'models_and_banks': entries,
                'original_cases_sha256': {p.name: sha(p) for p in
                  [ROOT / 'results/cases/prespecified_continuous.csv',
                   ROOT / 'results/cases/prespecified_attribute.csv']},
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                            'platform': platform.platform()}}
    write_json(OUT / 'frozen_registry.json', registry)
    return registry


def original_cases():
    cases = []
    for label, tid in [('prespecified_continuous', 'continuous_multivariate_000'),
                       ('prespecified_attribute', 'multinomial_multivariate_000')]:
        frame = pd.read_csv(ROOT / 'results/cases' / (label + '.csv'),
                            float_precision='round_trip')
        frame = frame[frame.policy == 'planning_selective_review'].copy()
        model, plans, cfg = load_model(model_path(tid))
        previous = len(model['feasible'])
        for row in frame.to_dict('records'):
            m = int(row['remaining_budget']) + int(bool(row['query']))
            cases.append(dict(task_id=tid, law='original_case', campaign=0,
                run=int(row['episode']), n=cfg.horizon-int(row['episode'])+1,
                m=m, previous=previous, belief=float(row['prior']),
                chart=int(row['chart_id']), outcome=int(row['outcome_bin']),
                query=bool(row['query']), reference_backend='original_python',
                T=int(row['T'])))
            previous = int(row['chart_id'])
    return cases


def fresh_cell(tid, law, environment):
    model, plans, cfg = load_model(model_path(tid))
    plan = plans['selective']
    with np.load(ROOT / 'data/banks' / (tid + '.npz'), allow_pickle=False) as data:
        test_T = data['test_T']
    tape = draw_tape(model, cfg, test_T, CAMPAIGNS, seed_for(tid, law), environment)
    replay = replay_policy(model, plan, cfg, test_T, tape,
                           query_tolerance=QUERY_TOLERANCE, trace=True)
    tr = replay['trace']
    previous = np.full(CAMPAIGNS, len(model['feasible']), int)
    m = np.full(CAMPAIGNS, cfg.budget, int)
    state_frames, margin_frames, exact_states = [], [], []
    for k in range(cfg.horizon):
        n = cfg.horizon-k
        chart, belief = tr['chart'][:, k], tr['prior'][:, k]
        lengths = test_T[tape['scenario'][:, k], chart, tape['replicate'][:, k]]
        outcome = outcome_bin(lengths, int(model['H']))
        cert = chart_certificate(model, plan, cfg, n, m, previous, belief)
        query = query_certificate(model, plan, cfg, n, m, chart, outcome, belief,
                                  'outcome', QUERY_TOLERANCE)
        pyquery = query_certificate(model, plan, cfg, n, m, chart, outcome, belief,
                                    'joint', QUERY_TOLERANCE)
        core_chart = choose_chart(model, plan, n, m, previous, belief)
        core_query = query_advantage(model, plan, cfg, n, m, chart, outcome, belief)
        active = query['active']
        cpp_error = np.zeros(CAMPAIGNS)
        cpp_error[active] = query['advantage'][active] - tr['advantage'][active, k]
        py_error = np.zeros(CAMPAIGNS)
        py_error[active] = pyquery['advantage'][active] - core_query[active]
        cross_error = np.zeros(CAMPAIGNS)
        cross_error[active] = query['advantage'][active] - core_query[active]
        columns = dict(task_id=tid, law=law, campaign=np.arange(CAMPAIGNS), run=k+1,
            n=n, m=m.copy(), previous=previous.copy(), belief=belief,
            chart=chart, outcome=outcome, query=tr['query'][:, k].astype(bool),
            explained_chart=cert['selected'], python_chart=core_chart,
            explained_query=query['request'], python_query=core_query>QUERY_TOLERANCE,
            runner_up=cert['runner_up'], min_chart_margin=cert['min_margin'],
            chart_identity_error=np.abs(cert['residual']).max(axis=1),
            query_active=active, query_information=query['information_gain'],
            query_token_cost=query['token_opportunity'], query_charge=query['charge'],
            query_advantage=query['advantage'], query_identity_error=np.abs(query['residual']),
            cpp_query_value_error=np.abs(cpp_error), python_query_value_error=np.abs(py_error),
            backend_query_value_difference=np.abs(cross_error),
            response_weight_sum=query['weight_sum'], kernel_normalizer_defect=query['normalizer_defect'])
        state_frames.append(pd.DataFrame(columns))
        for c in range(len(model['feasible'])):
            use = cert['alternatives'][:, c]
            margin_frames.append(pd.DataFrame(dict(task_id=tid, law=law,
                campaign=np.arange(CAMPAIGNS)[use], run=k+1, selected=chart[use], alternative=c,
                total_margin=cert['margin'][use, c], detection_margin=cert['detection_margin'][use, c],
                switch_margin=cert['switch_margin'][use, c], future_margin=cert['future_margin'][use, c],
                residual=cert['residual'][use, c])))
        exact_states.append(dict(task_id=tid, law=law, campaign=0, run=k+1,
            n=n, m=int(m[0]), previous=int(previous[0]), belief=float(belief[0]),
            chart=int(chart[0]), outcome=int(outcome[0]), query=bool(tr['query'][0, k]),
            reference_backend='expanded_cpp', T=int(lengths[0])))
        m -= tr['query'][:, k]
        previous = chart.copy()
    target = OUT / 'traces' / f'{tid}_{law}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **{'tape_'+k: v for k,v in tape.items()},
                        **{'trace_'+k: v for k,v in tr.items()})
    return pd.concat(state_frames, ignore_index=True), pd.concat(margin_frames, ignore_index=True), exact_states


def region_audit(states):
    records, summary = [], []
    cache = {}
    for index, state in enumerate(states):
        tid = state['task_id']
        if tid not in cache:
            cache[tid] = load_model(model_path(tid))
        model, plans, cfg = cache[tid]
        plan = plans['selective']
        n, m, previous = state['n'], state['m'], state['previous']
        c, o, b = state['chart'], state['outcome'], state['belief']
        cr = chart_regions(model, plan, n, m, previous)
        qr = query_regions(model, plan, cfg, n, m, c, o, QUERY_TOLERANCE)
        chosen_chart = containing_region(cr, b)
        chosen_query = containing_region(qr, b)
        grid = np.linspace(0, 1, PROBE_BELIEFS)
        float_charts = choose_chart(model, plan, n, m, previous, grid)
        float_queries = query_certificate(model, plan, cfg, n, m, c, o, grid,
                                           'outcome', QUERY_TOLERANCE)['request']
        exact_charts = np.array([region_label(cr, x) for x in grid])
        exact_queries = np.array([region_label(qr, x) for x in grid])
        cb = np.array(sorted(set(float(r['left']) for r in cr[1:])))
        qb = np.array(sorted(set(float(r['left']) for r in qr[1:])))
        cnear = (np.abs(grid[:, None]-cb[None, :]).min(axis=1)<=BOUNDARY_EXCLUSION
                 if len(cb) else np.zeros(len(grid), bool))
        qnear = (np.abs(grid[:, None]-qb[None, :]).min(axis=1)<=BOUNDARY_EXCLUSION
                 if len(qb) else np.zeros(len(grid), bool))
        cmis = float_charts != exact_charts
        qmis = float_queries != exact_queries
        row = dict(state, chart_region_count=len(cr), query_region_count=len(qr),
            chart_region_left=float(chosen_chart['left']), chart_region_right=float(chosen_chart['right']),
            query_region_left=float(chosen_query['left']), query_region_right=float(chosen_query['right']),
            chart_radius=float(chosen_chart['radius']), query_radius=float(chosen_query['radius']),
            chart_full_domain=chosen_chart['entire_domain'], query_full_domain=chosen_query['entire_domain'],
            exact_chart=chosen_chart['decision'], exact_query=chosen_query['decision'],
            chart_state_mismatch=chosen_chart['decision']!=c,
            query_state_mismatch=chosen_query['decision']!=int(state['query']),
            chart_probe_count=len(grid), query_probe_count=len(grid),
            chart_near_boundary_probes=int(cnear.sum()), query_near_boundary_probes=int(qnear.sum()),
            chart_probe_mismatches=int(cmis.sum()), query_probe_mismatches=int(qmis.sum()),
            chart_away_boundary_mismatches=int((cmis&~cnear).sum()),
            query_away_boundary_mismatches=int((qmis&~qnear).sum()))
        summary.append(row)
        records.append(dict(state=state,
            query_region_backend='expanded_cpp_outcome_normalizer',
            query_region_tolerance=QUERY_TOLERANCE,
            exact_arithmetic_scope='Stored binary64 constants treated as rational real numbers',
            chart_regions=serialize_regions(cr), query_regions=serialize_regions(qr),
            chart_containing_region=serialize_regions(chosen_chart),
            query_containing_region=serialize_regions(chosen_query),
            probes=[dict(belief=float(grid[j]), chart_float=int(float_charts[j]),
                         chart_exact=int(exact_charts[j]), query_float=int(float_queries[j]),
                         query_exact=int(exact_queries[j]), near_chart_boundary=bool(cnear[j]),
                         near_query_boundary=bool(qnear[j]))
                    for j in np.flatnonzero(cmis|qmis|cnear|qnear)]))
        if (index+1)%24 == 0:
            print(json.dumps({'phase': 'exact_regions', 'states_complete': index+1,
                              'states_total':len(states)}), flush=True)
    return records, pd.DataFrame(summary)


def worked_case(states):
    original = [s for s in states if s['law']=='original_case'
                and s['task_id']=='multinomial_multivariate_000' and s['run'] in (15,16)]
    model, plans, cfg = load_model(model_path('multinomial_multivariate_000'))
    plan = plans['selective']
    names = json.loads(str(model['meta_json']))['chart_names']
    result = []
    for s in original:
        cert = chart_certificate(model, plan, cfg, s['n'], s['m'], s['previous'], s['belief'])
        q = query_certificate(model, plan, cfg, s['n'], s['m'], s['chart'], s['outcome'],
                              s['belief'], 'joint', 0.)
        rows = [dict(alternative=int(j), name=names[j], margin=float(cert['margin'][0,j]),
                     detection=float(cert['detection_margin'][0,j]),
                     switch=float(cert['switch_margin'][0,j]), future=float(cert['future_margin'][0,j]))
                for j in np.flatnonzero(cert['alternatives'][0])]
        result.append(dict(state=s, selected_chart_name=names[s['chart']], alternatives=rows,
                           query_components={k:float(q[k][0]) for k in
                            ['information_gain','token_opportunity','charge','advantage','residual']},
                           query_backend='original_python_joint_normalizer', query_tolerance=0.))
    return result


def figures(states, regions, cases):
    target = ROOT / 'figures'
    target.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42})
    fig, axes = plt.subplots(2,2,figsize=(11.5,7.5), constrained_layout=True)
    c15, c16 = cases
    ax = axes[0,0]
    alternatives = c16['alternatives']
    colors = ['#0072B2','#E69F00','#009E73']
    x = np.arange(len(alternatives))
    for k,key in enumerate(['detection','switch','future']):
        ax.bar(x+(k-1)*.23,[a[key] for a in alternatives],.23,label=key.capitalize(),color=colors[k])
    ax.scatter(x,[a['margin'] for a in alternatives],marker='D',s=42,color='black',label='Total margin',zorder=4)
    ax.set_xticks(x,['Deviance − LR-CUSUM','MEWMA − LR-CUSUM'])
    ax.axhline(0,color='gray',linewidth=.8)
    ax.set_ylabel('Alternative cost minus selected cost')
    ax.set_title('(a) Run 16: selection of LR-CUSUM',loc='left')
    ax.legend(fontsize=8,ncol=2,loc='upper left')
    ax = axes[0,1]
    q = c15['query_components']
    vals = [q['information_gain'],-q['token_opportunity'],-q['charge'],q['advantage']]
    bottoms = [0,vals[0],vals[0]+vals[1],0]
    ax.bar(range(4),vals,bottom=bottoms,color=['#009E73','#E69F00','#D55E00','#0072B2'],width=.6)
    for i,(v,base) in enumerate(zip(vals,bottoms)):
        ax.annotate(f'{v:+.6f}',(i,base+v),xytext=(0,7 if v>=0 else -14),
                    textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(range(4),['Information\ncomponent','Token\nopportunity','Review\ncharge','Net\nadvantage'])
    ax.set_ylim(-.002,max(vals)*1.22)
    ax.axhline(0,color='gray',linewidth=.8)
    ax.set_ylabel('Campaign cost units')
    ax.set_title('(b) Run 15: positive review value',loc='left')
    for ax,run,kind in [(axes[1,0],16,'chart'),(axes[1,1],15,'query')]:
        rec = next(r for r in regions if r['state']['law']=='original_case'
                   and r['state']['task_id']=='multinomial_multivariate_000'
                   and r['state']['run']==run)
        rr = rec[kind+'_regions']
        names = ['Deviance','MEWMA','LR-CUSUM'] if kind=='chart' else ['No review','Request review']
        palette = ['#56B4E9','#E69F00','#009E73'] if kind=='chart' else ['#999999','#0072B2']
        for r in rr:
            left,right = r['left']['value'],r['right']['value']
            if right>left:
                ax.axvspan(left,right,color=palette[r['decision']],alpha=.72,ymin=.1,ymax=.9)
                if right-left>.12:
                    ax.text((left+right)/2,.5,names[r['decision']],ha='center',va='center',fontsize=9)
        b=rec['state']['belief']
        ax.axvline(b,color='black',linestyle='--',linewidth=1.4)
        ax.text(b,.98,f'b = {b:.6f}',ha='center',va='bottom',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_yticks([])
        ax.set_xlabel('Belief in regime 1; other decision inputs fixed')
        ax.set_title('(c) Run 16: exact chart-choice regions' if kind=='chart'
                     else '(d) Run 15: exact adapter query regions',loc='left',pad=30)
    for ext in ['pdf','png']:
        fig.savefig(target/f'decision_case_components.{ext}',dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11.5,4.35),constrained_layout=True)
    region_frame = pd.read_csv(OUT/'region_summary.csv')
    for key,color,label in [('chart_radius','#0072B2','Chart choice'),('query_radius','#D55E00','Review choice')]:
        values=np.sort(region_frame[key].to_numpy())
        axes[0].step(values,np.arange(1,len(values)+1)/len(values),where='post',color=color,label=label)
    axes[0].set_xlabel('Domain-capped belief stability radius')
    axes[0].set_ylabel('Fraction of 528 prescribed states')
    axes[0].set_xlim(0,1);axes[0].set_ylim(0,1.01);axes[0].legend(loc='lower right')
    axes[0].set_title('(a) Exact stored-table sensitivity regions',loc='left')
    active=states[states.query_active]
    for requested,color,label in [(False,'#777777','No review'),(True,'#0072B2','Review requested')]:
        subset=active[active['query']==requested]
        axes[1].scatter(subset.query_token_cost+subset.query_charge,subset.query_information,
                        s=3,alpha=.08,color=color,rasterized=True,label=label)
    hi=max(float(active.query_information.max()),float((active.query_token_cost+active.query_charge).max()))*1.03
    axes[1].plot([0,hi],[0,hi],color='black',linestyle='--',linewidth=1)
    axes[1].set_xlim(0,hi);axes[1].set_ylim(-.0001,hi)
    axes[1].set_xlabel('Token opportunity component + review charge')
    axes[1].set_ylabel('Information component')
    axes[1].set_title('(b) All active fresh-state query explanations',loc='left')
    leg=axes[1].legend(loc='lower right',markerscale=3)
    for lh in leg.legend_handles:lh.set_alpha(1)
    for ext in ['pdf','png']:
        fig.savefig(target/f'decision_audit.{ext}',dpi=200)
    plt.close(fig)


def summarize(states, margins, regions):
    active = states[states.query_active]
    cells=[]
    for (tid,law),f in states.groupby(['task_id','law'],sort=False):
        a=f[f.query_active]
        cells.append(dict(task_id=tid,law=law,states=len(f),queries=int(f['query'].sum()),
            active_queries=len(a),structural_no_query=int((~f.query_active).sum()),
            chart_mismatches=int((f.chart!=f.explained_chart).sum()),
            python_chart_mismatches=int((f.chart!=f.python_chart).sum()),
            query_mismatches=int((f['query']!=f.explained_query).sum()),
            backend_query_decision_mismatches=int((f['query']!=f.python_query).sum()),
            max_chart_identity_error=float(f.chart_identity_error.max()),
            max_query_identity_error=float(a.query_identity_error.max()),
            min_chart_margin=float(f.min_chart_margin.min()),
            median_chart_margin=float(f.min_chart_margin.median())))
    pd.DataFrame(cells).to_csv(OUT/'task_law_summary.csv',index=False)
    summary = dict(fresh_states=len(states),campaigns=len(TASKS)*len(LAWS)*CAMPAIGNS,
        alternative_margins=len(margins),active_query_states=len(active),
        requested_queries=int(states['query'].sum()),
        inactive_query_states=int((~states.query_active).sum()),
        active_positive_advantage=int((active.query_advantage>QUERY_TOLERANCE).sum()),
        active_nonpositive_advantage=int((active.query_advantage<=0).sum()),
        active_positive_within_tolerance=int(((active.query_advantage>0)&(active.query_advantage<=QUERY_TOLERANCE)).sum()),
        chart_action_mismatches=int((states.chart!=states.explained_chart).sum()),
        python_chart_action_mismatches=int((states.chart!=states.python_chart).sum()),
        query_action_mismatches=int((states['query']!=states.explained_query).sum()),
        backend_query_action_mismatches=int((states['query']!=states.python_query).sum()),
        max_chart_identity_error=float(states.chart_identity_error.max()),
        max_query_identity_error=float(active.query_identity_error.max()),
        max_cpp_query_value_error=float(states.cpp_query_value_error.max()),
        max_python_query_value_error=float(states.python_query_value_error.max()),
        max_backend_query_value_difference=float(states.backend_query_value_difference.max()),
        max_normalizer_defect=float(active.kernel_normalizer_defect.abs().max()),
        min_information_component=float(active.query_information.min()),
        negative_information_components=int((active.query_information<0).sum()),
        min_token_opportunity_component=float(active.query_token_cost.min()),
        negative_token_opportunity_components=int((active.query_token_cost<0).sum()),
        chart_exact_zero_margins=int((margins.total_margin==0).sum()),
        chart_margins_at_most_tolerance=int((margins.total_margin<=NUMERICAL_TOLERANCE).sum()),
        selected_loses_on_immediate_detection=int((margins.detection_margin<0).sum()),
        min_chart_margin=float(margins.total_margin.min()),
        median_runnerup_margin=float(states.min_chart_margin.median()),
        exact_region_states=len(regions),
        exact_chart_state_mismatches=int(regions.chart_state_mismatch.sum()),
        exact_query_state_mismatches=int(regions.query_state_mismatch.sum()),
        exact_chart_probes=int(regions.chart_probe_count.sum()),
        exact_query_probes=int(regions.query_probe_count.sum()),
        chart_away_boundary_probe_mismatches=int(regions.chart_away_boundary_mismatches.sum()),
        query_away_boundary_probe_mismatches=int(regions.query_away_boundary_mismatches.sum()),
        chart_near_boundary_probes=int(regions.chart_near_boundary_probes.sum()),
        query_near_boundary_probes=int(regions.query_near_boundary_probes.sum()),
        total_chart_probe_mismatches=int(regions.chart_probe_mismatches.sum()),
        total_query_probe_mismatches=int(regions.query_probe_mismatches.sum()),
        chart_radius_median=float(regions.chart_radius.median()),
        query_radius_median=float(regions.query_radius.median()),
        chart_radius_min=float(regions.chart_radius.min()),
        query_radius_min=float(regions.query_radius.min()),
        chart_full_domain_states=int(regions.chart_full_domain.sum()),
        query_full_domain_states=int(regions.query_full_domain.sum()),
        fixed_bank_scope=True,exact_regions_are_real_arithmetic_not_machine_roundoff_guarantees=True)
    checks = {'actions_match_cpp':summary['chart_action_mismatches']==summary['query_action_mismatches']==0,
              'python_actions_match':summary['python_chart_action_mismatches']==summary['backend_query_action_mismatches']==0,
              'identities_within_tolerance':max(summary[k] for k in
               ['max_chart_identity_error','max_query_identity_error','max_cpp_query_value_error',
                'max_python_query_value_error']) <= NUMERICAL_TOLERANCE,
              'exact_regions_match_recorded_states':summary['exact_chart_state_mismatches']==summary['exact_query_state_mismatches']==0,
              'exact_regions_match_away_boundary_probes':summary['chart_away_boundary_probe_mismatches']==summary['query_away_boundary_probe_mismatches']==0}
    summary['checks']=checks
    summary['status']='passed' if all(checks.values()) else 'reported_failures'
    write_json(OUT/'summary.json',summary)
    return summary


def preflight():
    model, plans, cfg=load_model(model_path('multinomial_multivariate_000'))
    plan=plans['selective']
    sample=[s for s in original_cases() if s['task_id']=='multinomial_multivariate_000' and s['run'] in (1,15,16,24)]
    for s in sample:
        cc=chart_certificate(model,plan,cfg,s['n'],s['m'],s['previous'],s['belief'])
        qq=query_certificate(model,plan,cfg,s['n'],s['m'],s['chart'],s['outcome'],s['belief'],'joint',0.)
        assert cc['selected'][0]==s['chart']
        assert qq['request'][0]==s['query']
        cr=chart_regions(model,plan,s['n'],s['m'],s['previous'])
        qr=query_regions(model,plan,cfg,s['n'],s['m'],s['chart'],s['outcome'],QUERY_TOLERANCE)
        assert region_label(cr,s['belief'])==s['chart']
        assert region_label(qr,s['belief'])==s['query']
        print(json.dumps({'run':s['run'],'chart_regions':len(cr),'query_regions':len(qr),
                          'max_identity_error':float(np.abs(cc['residual']).max())}),flush=True)
    # An exact tie and a forbidden chart exercise policy semantics not represented
    # by sampled cases: eligible lowest-index action wins, even if rejected Q is lower.
    mm={'feasible':np.array([True,False,True])}
    qp=np.zeros((2,1,4,3,3));qp[:,:,:,1]=-5
    pp={'Q':qp}
    rr=chart_regions(mm,pp,1,0,3)
    assert len(rr)==1 and rr[0]['decision']==0
    assert region_label(rr,.5)==0
    assert len(query_regions(model,plan,cfg,1,1,0,0))==1
    print(json.dumps({'preflight':'passed','checks':'original case states; exact ties; eligibility; structural no-query'}),flush=True)


def run():
    registry=freeze()
    state_frames,margin_frames,exact_states=[],[],[]
    for tid in TASKS:
        for law,environment in LAWS:
            states,margins,cases=fresh_cell(tid,law,environment)
            state_frames.append(states);margin_frames.append(margins);exact_states.extend(cases)
            print(json.dumps({'phase':'fresh_replay','task_id':tid,'law':law,'states':len(states)}),flush=True)
    states=pd.concat(state_frames,ignore_index=True)
    margins=pd.concat(margin_frames,ignore_index=True)
    states.to_csv(OUT/'state_audit.csv.gz',index=False,compression='gzip')
    margins.to_csv(OUT/'margin_audit.csv.gz',index=False,compression='gzip')
    exact_states.extend(original_cases())
    records,region_frame=region_audit(exact_states)
    region_frame.to_csv(OUT/'region_summary.csv',index=False)
    write_json(OUT/'exact_region_certificates.json',records)
    cases=worked_case(exact_states)
    write_json(OUT/'worked_case.json',cases)
    summary=summarize(states,margins,region_frame)
    figures(states,records,cases)
    manifest={'created_utc':utc(),'protocol_sha256':registry['protocol_sha256'],
        'summary':summary,'artifacts':{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
        'figures':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'figures').glob('decision_*'))}}
    write_json(OUT/'manifest.json',manifest)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight()
    elif args.run:run()
    else:parser.error('Choose --preflight or --run')
