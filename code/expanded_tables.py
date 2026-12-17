"""Generate revision tables and numerical macros from executed results."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];PAPER=ROOT/'paper'

def put(name,text): (PAPER/name).write_text(text+'\n')
def interval(row,lo,hi):return f'[{row[lo]:.6f}, {row[hi]:.6f}]'

def main():
 c=pd.read_csv(ROOT/'results/expanded/contrasts.csv')
 s=pd.read_csv(ROOT/'results/expanded/summary.csv')
 labels={
 'nominal':'Nominal campaign law',
 'persistence_0p5':r'Persistence $p=0.50$',
 'persistence_0p8':r'Persistence $p=0.80$',
 'persistence_0p99':r'Persistence $p=0.99$',
 'response_error_0p4':r'Conditional response error $e=0.40$',
 'response_error_0p75':r'Conditional response error $e=0.75$',
 'missing_0p5':r'Response missingness $u=0.50$',
 'all_missing':r'All requested responses missing',
 'biased_errors':r'Error $e=0.40$; incorrect labels follow a cyclic shift',
 'scenario_missing':r'Scenario-specific missingness $(0,0.2,0.6,0.9)$',
 'persistence_break':r'$p=0.95$ in runs 1--12, then $p=0.50$',
 'response_degradation':r'$e=0.10$ in runs 1--12, then $e=0.75$'}
 rows=[]
 for _,r in c[(c.group=='stress')&(c.comparator=='planning_no_review')].iterrows():
  rows.append(labels[r.setting]+f' & {r.estimate:+.6f} & '+interval(r,'family95_low','family95_high')+r' \\')
 put('table_expanded_stress.tex',r'''\begin{table}[htbp]
\centering\small
\caption{Complete twelve-law stress experiment on forty tasks. Entries compare selective joint planning with no-review planning; negative values favour selective review. Intervals use the 117-contrast Bonferroni normal family. The planner remains nominal in every row; unspecified actual parameters also remain nominal.}
\label{tab:expandedlaws}
\begin{tabularx}{\linewidth}{@{}Xrr@{}}\toprule
Actual campaign law & Mean difference & Family 95\% interval\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabularx}
\end{table}''')
 rows=[]
 for _,r in c[(c.group=='matched')&(c.comparator=='planning_no_review')].iterrows():
  rev=s[(s.setting==r.setting)&(s.policy=='selective_joint')].iloc[0].reviews
  rows.append(f'{r.persistence:.2f} & {r.error:.2f} & {r.charge:.2f} & {r.estimate:+.6f} & '+interval(r,'family95_low','family95_high')+f' & {rev:.3f}'+r' \\')
 put('table_factorial.tex',r'''\begin{table}[htbp]
\centering\small
\caption{All 27 matched-model factorial settings on ten tasks. The cost difference is selective joint planning minus no-review planning. Available response error 0.75 is uninformative for four labels. Review counts are per campaign.}
\label{tab:factorial}
\begin{tabular}{@{}rrrrrr@{}}\toprule
$p$ & $e$ & $c_q$ & Difference & Family 95\% interval & Reviews\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table}''')
 g=pd.read_csv(ROOT/'results/gate/summary.csv');g=g[(g.n==200000)&(g.method=='empirical_bernstein_iut')]
 rows=[]
 for scope,label in [('nominal','Nominal'),('mild','Mild (four laws)'),('broad','Broad (eight laws)')]:
  a=g[(g['set']==scope)&(g.environment=='nominal')].iloc[0]
  b=g[(g['set']==scope)&(g.environment=='persistence_0p5')].iloc[0]
  rows.append(f'{label} & {int(a.accepted_tasks)}/10 & '+r'\shortstack{'+f'{a.difference:+.6f}'+r'\\$'+interval(a,'mc_low','mc_high')+'$} & '+r'\shortstack{'+f'{b.difference:+.6f}'+r'\\$'+interval(b,'mc_low','mc_high')+r'$} \\[4pt]')
 put('table_gate.tex',r'''\begin{table}[htbp]
\centering\small
\caption{Policies deployed by the empirical Bernstein maximum gate at 200,000 validation campaigns per task and law. Costs are assessed on separate campaigns and compared with the frozen no-review baseline. Parenthesized scope is part of the certificate: the $p=0.5$ column is extrapolation for the nominal and mild gates. Assessment intervals are ordinary conditional Monte Carlo 95\% intervals.}
\label{tab:gate}
\begin{tabular}{@{}lcrr@{}}\toprule
Validation scope & Accepted & Nominal cost difference & $p=0.5$ cost difference\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table}''')
 r=pd.read_csv(ROOT/'results/refresh/contrasts.csv');rows=[]
 for _,v in r.iterrows():
  setting='Nominal' if v.setting=='nominal' else r'Actual $p=0.5$'
  comp={'planning_no_review':'No review','periodic_joint':'Periodic review','selective_factorized':'Factorized selective'}[v.comparator]
  rows.append(f'{setting} & {comp} & {v.estimate:+.6f} & '+interval(v,'outer95_low','outer95_high')+f' & {v.outer_standard_error:.6f} & {v.conditional_mc_se:.6f}'+r' \\')
 put('table_refresh.tex',r'''\begin{table}[htbp]
\centering\small
\caption{Independent regeneration of selection and assessment banks: eight replications for each of five schemas. Differences subtract the named comparator from selective joint planning. Outer intervals use a Welch--Satterthwaite $t$ approximation and are unadjusted secondary intervals. The last two columns distinguish outer standard error from conditional campaign Monte Carlo standard error.}
\label{tab:refresh}
\begin{tabular}{@{}llrrrr@{}}\toprule
Law & Comparator & Difference & Outer 95\% interval & Outer SE & MC SE\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table}''')
 d=pd.read_csv(ROOT/'results/gate/decisions.csv');d=d[(d.task=='multinomial_multivariate_000')&(d.n==200000)&(d.method=='empirical_bernstein_iut')&(d.assessment_environment=='nominal')]
 rows=[]
 for scope in ['nominal','mild','broad']:
  v=d[d['set']==scope].iloc[0];choice='Nominal selective' if v.chosen=='selective_nominal' else 'No-review baseline'
  rows.append(f'{scope.capitalize()} & {v.gate_score:+.6f} & {choice} & {v.assessment_mean_difference:+.6f}'+r' \\')
 put('table_gate_case.tex',r'''\begin{table}[htbp]
\centering\small
\caption{Deployment decision for the previously specified multinomial task 000. The score is the smallest maximum upper bound among the three candidates. The assessment difference is measured under the nominal law; a broad-set rejection deliberately forgoes that nominal gain.}
\label{tab:gatecase}
\begin{tabular}{@{}lrlr@{}}\toprule
Scope & Best candidate score & Deployed policy & Nominal difference\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table}''')
 a=c[(c.group=='stress')&(c.setting=='nominal')&(c.comparator=='planning_no_review')].iloc[0]
 b=r[(r.setting=='nominal')&(r.comparator=='planning_no_review')].iloc[0]
 put('expanded_numbers.tex',f'\\newcommand{{\\ExpandedDelta}}{{{a.estimate:.6f}}}\n'+f'\\newcommand{{\\RefreshedDelta}}{{{b.estimate:.6f}}}')

if __name__=='__main__':main()
