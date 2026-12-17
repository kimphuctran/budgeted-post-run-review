"""Export manuscript and supplementary tables from the completed run-length study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
DEST=HERE/'latex';DEST.mkdir(exist_ok=True)
null=pd.read_csv(OUT/'null_fixed.csv')
fixed=pd.read_csv(OUT/'fixed_shift_metrics.csv')
allrows=pd.concat([null.assign(delta=0.),fixed],ignore_index=True)
names={'Shewhart':'Shewhart','EWMA':'EWMA','CUSUM':'CUSUM','Sequential-rank EWMA':'Rank EWMA'}

main=[r'\begin{table}[tb]',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',
r'\caption{Zero-state run-length performance after matching the in-control means. Each entry is ARL (SDRL; MRL), in observations. The zero-shift row reports ARL$_0$; other rows report ARL$_1$. The EWMA column also gives the results for every evaluated chart-selection policy in this benchmark. All entries use 200,000 completed paths; the rank column uses the same in-control sample for every shift because its law is invariant.}',
r'\label{tab:r2-spc-main}',r'\begin{tabular}{rrcccc}',r'\toprule',
r'$\gamma$ & $\delta$ & Shewhart & EWMA & CUSUM & Rank EWMA \\',r'\midrule']
for g in [100,300]:
    for d in [0.,.25,1.,3.]:
        vals=[]
        for chart in names:
            r=allrows.query('gamma==@g and delta==@d and chart==@chart').iloc[0]
            vals.append(f"{r.ARL:.1f} ({r.SDRL:.1f}; {int(r.MRL)})")
        main.append(f'{g} & {d:g} & '+' & '.join(vals)+r' \\')
    if g==100:main.append(r'\addlinespace')
main += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(DEST/'spc_main_table.tex').write_text('\n'.join(main)+'\n')

limit=[r'\begin{table}[tb]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
r'\caption{Independent in-control validation. The 95\% intervals are pointwise Monte Carlo intervals for the uncensored means. $L_0$ is a simultaneous one-sided Hoeffding lower bound, obtained from $\min(T,4\gamma)$ with family error 0.05 over eight chart-requirement combinations.}',
r'\label{tab:r2-spc-null}',r'\begin{rlongtable}' if False else r'\begin{tabular}{rlrrrrr}',r'\toprule',
r'$\gamma$ & Chart & Limit & ARL$_0$ & 95\% interval & SDRL$_0$ & $L_0$ \\',r'\midrule']
for _,r in null.iterrows():
    limit.append(f"{int(r.gamma)} & {names[r.chart]} & {r.limit:.5f} & {r.ARL:.3f} & [{r.lower95:.3f}, {r.upper95:.3f}] & {r.SDRL:.3f} & {r.ARL_lower_Hoeffding:.3f}"+r' \\')
limit += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(DEST/'spc_null_table.tex').write_text('\n'.join(limit)+'\n')

for g in [100,300]:
    lines=[r'\begingroup\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{longtable}{rlrrrrr}',
      f'\\caption{{Complete uncensored fixed-chart results for $\\gamma={g}$ and target $A_0={1.6*g:g}$. All entries use 200,000 paths. MCSE is the Monte Carlo standard error of ARL. The rank sample is reused across shifts by distributional invariance.}}\\label{{tab:r2-spc-full-{g}}}'+r'\\',
      r'\toprule',r'$\delta$ & Chart & ARL & MCSE & SDRL & MRL & MRL 95\% interval \\',r'\midrule',r'\endfirsthead',
      r'\toprule',r'$\delta$ & Chart & ARL & MCSE & SDRL & MRL & MRL 95\% interval \\',r'\midrule',r'\endhead',
      r'\midrule\multicolumn{7}{r}{Continued on next page}\\\endfoot',r'\bottomrule\endlastfoot']
    for d in [0.,.25,.5,1.,1.5,2.,3.]:
        for chart in names:
            r=allrows.query('gamma==@g and delta==@d and chart==@chart').iloc[0]
            lines.append(f'{d:g} & {names[chart]} & {r.ARL:.3f} & {r.MCSE:.3f} & {r.SDRL:.3f} & {int(r.MRL)} & [{int(r.MRL_lower95)}, {int(r.MRL_upper95)}]'+r' \\')
        lines.append(r'\addlinespace')
    lines += [r'\end{longtable}',r'\endgroup']
    (DEST/f'spc_full_table_{g}.tex').write_text('\n'.join(lines)+'\n')

labels={'fixed':'Fixed choice (EWMA)','myopic_none':'Myopic, no review',
        'planning_none':'Planning, no review','planning_periodic':'Planning, periodic review',
        'planning_selective':'Planning, selective review'}
for alg in ['RF','XGB','ANN']:
    for kind,text in [('stage_none','stage, no review'),('stage_periodic','stage, periodic review'),('distilled_selective','distilled selective')]:
        labels[f'{alg}_{kind}']=f'{alg}, {text}'
policies=list(labels)
policy_lines=[r'\begin{table}[tb]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
r'\caption{Selection and review decisions in the permanent-shift benchmark. Every row has empirical chart-choice weights $(0,1,0,0)$ in the order Shewhart, EWMA, CUSUM, rank EWMA, at both requirements and both regime concentrations. Consequently, the estimated mixture distributions coincide with the complete EWMA results in Tables~\ref{tab:r2-spc-full-100} and~\ref{tab:r2-spc-full-300}. Costs are averages over 20,000 campaigns of 24 runs.}',
r'\label{tab:r2-spc-policies}',r'\begin{tabular}{lrrrrr}',r'\toprule',
r'& Reviews & \multicolumn{2}{c}{Concentration 0.80} & \multicolumn{2}{c}{Concentration 0.95} \\',
r'Policy & per campaign & $\gamma=100$ & $\gamma=300$ & $\gamma=100$ & $\gamma=300$ \\',r'\midrule']
summaries={}
for tag,folder in [('80','results'),('95','results_c095')]:
    for g in [100,300]:
        f=pd.read_csv(HERE/folder/f'campaign_summary_{g}.csv')
        summaries[(tag,g)]=f.groupby('policy')[['cost','requests']].mean()
for p in policies:
    cost=[summaries[(tag,g)].loc[p,'cost'] for tag in ['80','95'] for g in [100,300]]
    q=summaries[('80',100)].loc[p,'requests']
    policy_lines.append(labels[p]+f' & {q:.0f} & '+' & '.join(f'{v:.5f}' for v in cost)+r' \\')
policy_lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(DEST/'spc_policy_table.tex').write_text('\n'.join(policy_lines)+'\n')

# Compact data for a fully LaTeX-rendered optional plot.
for g in [100,300]:
    f=fixed.query('gamma==@g').pivot(index='delta',columns='chart',values='ARL')
    f=f.rename(columns={'Sequential-rank EWMA':'Rank'})
    f[['Shewhart','EWMA','CUSUM','Rank']].to_csv(DEST/f'spc_plot_{g}.dat',sep=' ',float_format='%.8f')
print('LaTeX tables generated from final CSV files.')

