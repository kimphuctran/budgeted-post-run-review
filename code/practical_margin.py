"""Deterministic minimum-gain sensitivity of the completed policy certificate.

This is a post-experiment analysis of existing simultaneous bounds, not a new
pre-registered experiment. No policy is refitted and no campaign is generated.
The same coverage event supports all nonnegative improvement margins.
"""
from pathlib import Path
import hashlib, io, json, os
from datetime import datetime, timezone
os.environ.setdefault('MPLCONFIGDIR', '/tmp/qrei-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/practical_margin'
MARGINS = [0., .005, .01, .02, .05]
SCOPES = ['nominal', 'mild', 'broad']
CANDIDATES = ['selective_nominal', 'selective_persistence_0p8', 'selective_cautious_review']
ENVIRONMENTS = ['nominal', 'persistence_0p9', 'error_0p2', 'missing_0p3',
                'persistence_0p8', 'persistence_0p5', 'error_0p4', 'scenario_missing']
SETS = {'nominal': ENVIRONMENTS[:1], 'mild': ENVIRONMENTS[:4], 'broad': ENVIRONMENTS}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')

def save(fig, name):
    for ext in ['pdf', 'png']:
        b = io.BytesIO()
        fig.savefig(b, format=ext, dpi=200, bbox_inches='tight', pad_inches=.08)
        payload = b.getvalue()
        assert len(payload) > 1000
        p = ROOT / 'figures' / f'{name}.{ext}'
        tmp = p.with_suffix(p.suffix + '.tmp')
        with tmp.open('wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bounds_path = ROOT / 'results/gate/bounds.csv'
    original = pd.read_csv(ROOT / 'results/gate/decisions.csv')
    b = pd.read_csv(bounds_path)
    b = b[(b.n == 200000) & (b.method == 'empirical_bernstein_iut')]
    tasks = sorted(b.task.unique())
    assert len(tasks) == 10
    scores = b.groupby(['task', 'set', 'candidate'], sort=False).upper.max()
    best = {}
    for tid in tasks:
        for scope in SCOPES:
            v = np.array([scores.loc[tid, scope, c] for c in CANDIDATES])
            k = int(v.argmin())
            best[tid, scope] = (k, float(v[k]))
    assessment = {}
    for tid in tasks:
        for e in ENVIRONMENTS:
            p = ROOT / 'results/gate' / tid / f'assessment_{e}.npz'
            with np.load(p, allow_pickle=False) as z:
                costs = z['costs']
                reviews = z['reviews']
                assert costs.shape == reviews.shape == (4, 20000)
                assessment[tid, e] = (costs, reviews)
    source_hashes = {'bounds.csv': sha(bounds_path), 'protocol_gate.json': sha(ROOT/'protocol_gate.json')}
    for tid in tasks:
        for e in ENVIRONMENTS:
            source_hashes[f'{tid}/assessment_{e}.npz'] = sha(ROOT/'results/gate'/tid/f'assessment_{e}.npz')
    specification = {
        'analysis_type': 'Post-experiment deterministic threshold sensitivity of existing simultaneous bounds',
        'new_simulated_campaigns': 0,
        'margins': MARGINS,
        'method': 'empirical_bernstein_iut',
        'validation_campaigns_per_task_law': 200000,
        'policy_error_budget_inherited': .05,
        'selection': 'Minimum maximum upper bound; accept only if bound <= -eta; else baseline',
        'multiplicity': 'No additional allocation: all eta >= 0 are implications of the same bound-coverage event',
        'assessment_intervals': 'Ordinary conditional Monte Carlo normal intervals, not simultaneous intervals over margins',
        'worst_assessment_mean': 'Descriptive maximum over declared environment means; not a confidence bound',
        'source_sha256': source_hashes,
    }
    specpath = ROOT/'protocol_practical_margin.json'
    if specpath.exists():
        assert json.loads(specpath.read_text())['specification'] == specification
    else:
        write_json(specpath, {'specification': specification, 'created_utc': datetime.now(timezone.utc).isoformat()})

    task_rows, aggregate_rows = [], []
    def evaluate(scope, eta, record=False):
        means = {}
        ses = {}
        review_means = {}
        accepted = sum(u <= -eta for (tid, sc), (_, u) in best.items() if sc == scope)
        for e in ENVIRONMENTS:
            deltas, qs = [], []
            for tid in tasks:
                k, u = best[tid, scope]
                selected = k+1 if u <= -eta else 0
                costs, reviews = assessment[tid, e]
                diff = costs[selected] - costs[0]
                deltas.append(diff)
                qs.append(reviews[selected].mean())
                if record:
                    task_rows.append({'task': tid, 'scope': scope, 'eta': eta,
                        'candidate': CANDIDATES[k], 'bound': u, 'accepted': selected > 0,
                        'chosen': 'baseline' if selected == 0 else CANDIDATES[k],
                        'environment': e, 'within_set': e in SETS[scope],
                        'difference': float(diff.mean()), 'variance': float(diff.var(ddof=1)),
                        'n': len(diff), 'mean_reviews': float(reviews[selected].mean())})
            means[e] = float(np.mean([d.mean() for d in deltas]))
            ses[e] = float(np.sqrt(sum(d.var(ddof=1)/len(d) for d in deltas))/len(tasks))
            review_means[e] = float(np.mean(qs))
        worst_e = max(SETS[scope], key=lambda e: means[e])
        if record:
            for e in ENVIRONMENTS:
                aggregate_rows.append({'scope': scope, 'eta': eta, 'accepted_tasks': accepted,
                    'environment': e, 'within_set': e in SETS[scope],
                    'difference': means[e], 'mc_se': ses[e],
                    'mc_low': means[e]-1.95996398454*ses[e],
                    'mc_high': means[e]+1.95996398454*ses[e],
                    'mean_reviews': review_means[e], 'worst_in_set_environment': worst_e,
                    'worst_in_set_mean': means[worst_e]})
        return accepted, means['nominal'], means[worst_e]

    for eta in MARGINS:
        for scope in SCOPES:
            evaluate(scope, eta, True)
    df = pd.DataFrame(task_rows)
    agg = pd.DataFrame(aggregate_rows)
    # At eta=0 this is exactly the previously certified deployment rule.
    orig = original[(original.n == 200000) & (original.method == 'empirical_bernstein_iut')]
    zero = df[df.eta == 0].merge(orig, left_on=['task','scope','environment'],
                             right_on=['task','set','assessment_environment'], suffixes=('', '_orig'))
    assert len(zero) == 240
    assert (zero.chosen == zero.chosen_orig).all()
    assert np.allclose(zero.difference, zero.assessment_mean_difference, atol=2e-14)
    # Increasing a fixed margin can only remove accepted candidates.
    for scope in SCOPES:
        counts = agg[(agg.scope == scope) & (agg.environment == 'nominal')].sort_values('eta').accepted_tasks.to_numpy()
        assert np.all(np.diff(counts) <= 0)
    df.to_csv(OUT/'task_decisions.csv', index=False)
    agg.to_csv(OUT/'summary.csv', index=False)
    best_rows = [{'task': tid, 'scope': scope, 'candidate': CANDIDATES[k],
                  'upper': u, 'passes_zero_margin': u <= 0,
                  'max_certifiable_margin': -u if u <= 0 else None}
                 for (tid, scope), (k,u) in best.items()]
    pd.DataFrame(best_rows).to_csv(OUT/'margin_thresholds.csv', index=False)
    report = {'analysis': specification['analysis_type'], 'n_tasks': len(tasks),
              'zero_margin_reproduces_original_decisions': True, 'monotone_acceptance': True,
              'new_campaigns': 0, 'protocol_sha256': sha(specpath),
              'nominal_rows': agg[agg.environment=='nominal'].to_dict(orient='records')}
    write_json(OUT/'report.json', report)

    plt.rcParams.update({'font.size':11.5, 'axes.labelsize':11.5, 'legend.fontsize':10.5,
                        'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for scope, label, color, marker in zip(SCOPES, ['Nominal law','Four mild laws','Eight broad laws'],
                                         ['#225b91','#1b887a','#b87822'], ['o','s','^']):
        knots = sorted({0., .08, *[max(0.,-u) for (tid, sc), (_,u) in best.items() if sc==scope and 0 < -u < .08]})
        # Include just-after-boundary points so the displayed step has the correct direction.
        x = np.array(sorted(set(knots + [np.nextafter(x, np.inf) for x in knots[:-1] if x > 0])))
        vals = np.array([evaluate(scope,float(xi))[:2] for xi in x])
        axes[0].plot(x, vals[:,0], color=color, lw=1.7, label=label)
        a = agg[(agg.scope==scope)&(agg.environment=='nominal')].sort_values('eta')
        axes[1].errorbar(a.eta, -a.difference, yerr=1.95996398454*a.mc_se,
                         color=color, fmt=marker+'-', ms=4, lw=1.4, capsize=2, label=label)
    axes[0].set(xlabel='Required campaign gain, $\\eta$', ylabel='Accepted tasks / 10',
                xlim=(-.001,.081), ylim=(-.2,10.2), yticks=[0,2,4,6,8,10],
                title='Certificate sensitivity')
    axes[1].set(xlabel='Required campaign gain, $\\eta$', ylabel='Nominal mean cost reduction',
                title='Independent assessment')
    for ax in axes:
        ax.grid(axis='y', alpha=.16)
        ax.axhline(0, color='#596570', lw=.7)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,1.02),ncol=3,frameon=False)
    fig.subplots_adjust(left=.09,right=.99,bottom=.20,top=.77,wspace=.32)
    save(fig, 'practical_margin')

    table = [r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Minimum certified campaign gain at the largest validation size. Counts apply to ten tasks; cost differences are equal-task nominal assessment means, including baseline fallback. Increasing the required gain changes the deployment decision without refitting a policy or recalculating its bound.}',
        r'\label{tab:practicalmargin}', r'\begin{tabular}{@{}crrrrrr@{}}\toprule',
        r' & \multicolumn{3}{c}{Accepted tasks} & \multicolumn{3}{c}{Nominal cost difference}\\',
        r'$\eta$ & Nominal & Mild & Broad & Nominal & Mild & Broad\\\midrule']
    for eta in MARGINS:
        d = agg[(agg.eta==eta)&(agg.environment=='nominal')].set_index('scope')
        table.append(f'{eta:.3f} & '+ ' & '.join(str(int(d.loc[s,'accepted_tasks'])) for s in SCOPES) + ' & ' +
                     ' & '.join(f"{d.loc[s,'difference']:+.5f}" for s in SCOPES)+r' \\')
    table += [r'\bottomrule\end{tabular}', r'\end{table}']
    (ROOT/'paper/table_practical_margin.tex').write_text('\n'.join(table)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
