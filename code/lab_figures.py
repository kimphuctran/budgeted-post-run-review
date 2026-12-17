"""Vector diagram for the laboratory integration contract."""
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/qrei_mplconfig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(9.3, 5.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
navy, teal, pale = "#16324F", "#167D8D", "#F1F7FA"

def box(x, y, w, h, title, text, fill=pale):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                               boxstyle="round,pad=0.012,rounding_size=0.012",
                               facecolor=fill, edgecolor=navy, linewidth=1.3))
    ax.text(x, y+h*.23, title, ha="center", va="center", fontsize=12.2,
            fontweight="bold", color=navy)
    ax.text(x, y-h*.16, text, ha="center", va="center", fontsize=10.5,
            linespacing=1.5, color=navy)

def arrow(a, b, style="-|>", color=teal, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13,
                               linewidth=1.5, color=color, **kw))

box(.5, .88, .86, .14, "Versioned monitoring contract",
    "Schema, reference fit, thresholds, ARL certificate and frozen policy")
box(.17, .60, .27, .20, "Input validation", "One raw observation\nDimension, support, sequence")
box(.50, .60, .27, .20, "Frozen detector", "Selected chart held fixed\nRecompute persisted prefix")
box(.83, .60, .27, .20, "Run completion", "First alarm or horizon\nPreserve issued alarm record")
box(.17, .29, .27, .20, "Boundary selection", "Belief, budget, previous chart\nOne eligible configuration")
box(.50, .29, .27, .20, "Durable state", "Atomic commit and reload\nPrefix, belief, budget, log")
box(.83, .29, .27, .20, "Review resolution", "Requested label or missing\nUnrequested review skipped")
arrow((.50, .80), (.50, .715))
arrow((.312, .60), (.355, .60))
arrow((.645, .60), (.688, .60))
arrow((.17, .405), (.17, .485))
arrow((.83, .485), (.83, .405))
arrow((.50, .485), (.50, .405), style="<->")
ax.text(.505, .445, "commit / reload", ha="left", va="center", fontsize=8.6, color=teal,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
ax.plot([.83, .83, .17, .17], [.175, .095, .095, .155], color=teal, linewidth=1.5)
arrow((.17, .145), (.17, .175))
ax.text(.5, .040, "Next selection follows completion of the run and any requested review",
        ha="center", va="center", fontsize=10.3, color=navy)
fig.subplots_adjust(left=.025, right=.975, top=.975, bottom=.035)
for suffix in ("pdf", "png"):
    target = ROOT / "figures" / f"lab_integration.{suffix}"
    fig.savefig(target, dpi=180 if suffix == "png" else None, bbox_inches="tight", pad_inches=.08)
plt.close(fig)
