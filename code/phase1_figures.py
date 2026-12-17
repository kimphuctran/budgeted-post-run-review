"""Deterministic Phase-I tables/figures; retain frozen experiment outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1];D=ROOT/"results/phase1";F=ROOT/"figures";P=ROOT/"paper"
SCHEMAS=["continuous_univariate","binomial_univariate","poisson_univariate","continuous_multivariate","multinomial_multivariate"]
LABELS=["Continuous, univariate","Binomial counts","Poisson counts","Continuous, 4 variables","Multinomial counts"]


def main():
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"ps.fonttype":42})
    df=pd.read_csv(D/"summary.csv")
    # Clarify the original common envelope check; do not rewrite the frozen source or results.
    df=df.rename(columns={"covered_reference_violations":"envelope_covered_region_violations"})
    method_counts=[]
    for _,row in df.iterrows():
        with np.load(D/(row["cell"]+".npz")) as z:
            i=0 if row["method"]=="plugin" else 1
            method_counts.append(int(np.sum(z["confidence_region_covers_truth"] &
                                            (z["null_alarm_probability"][i]>1/row["gamma"]+5e-13))))
    df["method_covered_region_violations"]=method_counts
    df.to_csv(D/"clarified_summary.csv",index=False)
    clarification={"source":"summary.csv","change":"The original covered_reference_violations column is a shared check of the confidence-envelope implication, repeated in both method rows. Clarified summary renames it and adds method-specific covered-region counts from the retained probability arrays.",
                   "scientific_results_changed":False,"original_source_protocol_and_outputs_unchanged":True}
    (D/"column_clarification.json").write_text(json.dumps(clarification,indent=2)+"\n")
    fig,axs=plt.subplots(2,1,figsize=(7.4,5.6),constrained_layout=True)
    for ax,method,title in zip(axs,["plugin","confidence_envelope"],["(a) Point-estimate limit","(b) Confidence-envelope limit"]):
        mat=np.array([[100*df[(df.schema==s)&(df.gamma==g)&(df.reference_size==n)&(df.method==method)].iloc[0].violation_rate
                       for g in [100,300] for n in [50,200,1000]] for s in SCHEMAS])
        im=ax.imshow(mat,cmap="YlOrBr",vmin=0,vmax=100,aspect="auto")
        ax.set_yticks(range(5),LABELS);ax.set_xticks(range(6),["100 / 50","100 / 200","100 / 1000","300 / 50","300 / 200","300 / 1000"],fontsize=9)
        ax.set_xlabel(r"ARL requirement $\gamma$ / Phase-I size $n_0$")
        ax.set_title(title,loc="left",fontsize=11)
        ax.axvline(2.5,color="white",lw=2)
        for (i,j),x in np.ndenumerate(mat):
            ax.text(j,i,f"{x:.2f}",ha="center",va="center",fontsize=9,color="white" if x>60 else "#192c3d")
    cb=fig.colorbar(im,ax=axs,shrink=.8,pad=.025);cb.set_label("Reference samples with conditional ARL below requirement (%)")
    fig.savefig(F/"phase1_uncertainty.pdf",bbox_inches="tight");fig.savefig(F/"phase1_uncertainty.png",dpi=160,bbox_inches="tight");plt.close(fig)

    r=json.loads((D/"cover_summary.json").read_text())
    with np.load(D/"gaussian_cover.npz") as z:
        x=z["anchor_offsets"];means=z["rmst"];low=z["anchor_lcb"]-r["rmst_transport_penalty"]
    fig,ax=plt.subplots(figsize=(7.4,4.1),constrained_layout=True)
    colors=["#17687b","#cf6a32","#7564a3"]
    ax.axvspan(x.min(),x.max(),color="#dae4ea",alpha=.35,zorder=0)
    for c,name in enumerate(["Shewhart","EWMA","CUSUM"]):
        ax.plot(x,means[:,c],color=colors[c],lw=1.8,label=name+" anchor RMST")
        ax.plot(x,low[:,c],color=colors[c],lw=1.,ls="--")
    ax.axhline(100,color="#222222",ls=":",lw=1.3,label=r"Requirement $\gamma=100$")
    ax.axvline(-r["reference_mean"],color="#8b293b",lw=1.2,ls="-.",label="Realized true mean (outside region)")
    ax.set_xlabel("Null mean relative to the fitted reference mean")
    ax.set_ylabel("Restricted mean / corrected lower bound")
    ax.set_xlim(-.22,.175);ax.set_ylim(45,180)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=2,frameon=False,fontsize=9)
    fig.savefig(F/"phase1_cover.pdf",bbox_inches="tight");fig.savefig(F/"phase1_cover.png",dpi=160,bbox_inches="tight");plt.close(fig)

    chosen=df[(df.gamma==100)&df.reference_size.isin([50,1000])]
    lines=[r"\begin{table}[htbp]",r"\centering\small",r"\caption{Reference uncertainty at $\gamma=100$. Violation is the percentage of independent reference samples whose exact conditional ARL is below 100. Detection entries are median exact ARLs under the first declared alternative. P: point-estimate limit; E: confidence envelope.}",r"\label{tab:phase1}",r"\begin{tabularx}{\linewidth}{@{}Xrrrr@{}}",r"\toprule",r"Schema & $n_0$ & Violation P/E (\%) & Median ARL$_0$/100 E & Detection P/E\\",r"\midrule"]
    short=["Normal (unknown mean/variance)","Binomial","Poisson","Normal vector (known covariance)","Multinomial"]
    for s,name in zip(SCHEMAS,short):
        for n in [50,1000]:
            a=chosen[(chosen.schema==s)&(chosen.reference_size==n)&(chosen.method=="plugin")].iloc[0]
            b=chosen[(chosen.schema==s)&(chosen.reference_size==n)&(chosen.method=="confidence_envelope")].iloc[0]
            lines.append(f"{name if n==50 else ''} & {n} & {100*a.violation_rate:.2f}/{100*b.violation_rate:.2f} & {b.arl_ratio_median:.2f} & {a.alternative1_arl_median:.2f}/{b.alternative1_arl_median:.2f}\\\\")
    lines += [r"\bottomrule",r"\end{tabularx}",r"\end{table}"]
    (P/"table_phase1.tex").write_text("\n".join(lines)+"\n")
    print(json.dumps({"clarified_rows":len(df),"figures":["phase1_uncertainty","phase1_cover"],"all_envelope_covered_region_violations":int(df.envelope_covered_region_violations.sum())}))


if __name__=="__main__":main()
