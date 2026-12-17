"""Presentation-only timing diagram for the SPM manuscript rewrite."""
from pathlib import Path
import os
import tempfile
import shutil
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'qrei_spm_mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]


def make_timing():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(10.0, 4.0))
    ax.set_xlim(-.12, 10.15)
    ax.set_ylim(-.15, 4.0)
    ax.axis('off')
    blue, green, ink = '#275f8d', '#187d72', '#243745'
    def box(x, y, heading, body, edge=blue):
        ax.add_patch(FancyBboxPatch((x, y), 2.8, 1.03,
                     boxstyle='round,pad=0.025,rounding_size=.065',
                     linewidth=1.3, edgecolor=edge, facecolor='#f5f8fb'))
        ax.text(x+1.4, y+.80, heading, ha='center', va='center',
                fontsize=10.5, fontweight='bold', color=ink)
        ax.text(x+1.4, y+.36, body, ha='center', va='center',
                fontsize=10.3, linespacing=1.32, color=ink)
    def arrow(points):
        for a,b in zip(points[:-2], points[1:-1]):
            ax.plot([a[0],b[0]],[a[1],b[1]], color='#536372', lw=1.2)
        a,b=points[-2:]
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,
                                    linewidth=1.2,color='#536372'))
    box(.10,2.55,'Before run $k$','Choose one chart $c$\nfrom the eligible portfolio')
    box(3.60,2.55,'During run $k$','Keep the chart and limit fixed\nRecord alarm or censoring')
    box(7.10,2.55,'After run $k$','Observe outcome bin $O$\nCompare review and no review')
    box(7.10,.65,'Request review','Observe response $Y$\nJoint update; spend one token',green)
    box(3.60,.65,'No review','Use the automatic posterior\nRetain the review budget',green)
    box(.10,.65,'Prepare run $k+1$','Predict the next regime belief\nUpdate chart, budget and horizon')
    arrow([(2.94,3.06),(3.54,3.06)])
    arrow([(6.44,3.06),(7.04,3.06)])
    arrow([(8.5,2.51),(8.5,1.73)])
    ax.text(8.65,2.11,'request',ha='left',va='center',fontsize=9.2,color=green)
    arrow([(8.1,2.51),(8.1,2.15),(5.0,2.15),(5.0,1.73)])
    ax.text(5.35,2.20,'no request',ha='left',va='bottom',fontsize=9.2,color=green)
    arrow([(3.55,1.16),(2.96,1.16)])
    arrow([(8.5,.60),(8.5,.12),(1.5,.12),(1.5,.60)])
    arrow([(1.50,1.73),(1.50,2.49)])
    ax.text(.16,2.10,'next run',ha='left',va='center',fontsize=9.2,color=blue)
    fig.subplots_adjust(left=.01,right=.995,bottom=.01,top=.99)
    (ROOT/'figures').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='qrei_spm_figure_') as tmp:
        for ext in ['pdf','png']:
            p=Path(tmp)/('spm_timing.'+ext)
            fig.savefig(p,dpi=240,bbox_inches='tight',pad_inches=.05)
            target=ROOT/'figures'/p.name
            staged=target.with_name(target.stem+'.tmp.'+ext)
            shutil.copyfile(p,staged)
            os.replace(staged,target)
    plt.close(fig)


if __name__ == '__main__':
    make_timing()
