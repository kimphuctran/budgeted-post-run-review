"""Belief-grid stability figure from saved prespecified experiment outputs."""
from pathlib import Path
import io
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE = '#176A9A'
ORANGE = '#AD4B1A'
GREEN = '#25705B'
GRAY = '#6A7480'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.labelsize': 11, 'axes.titlesize': 12,
                     'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
                     'legend.fontsize': 10.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'savefig.facecolor': 'white'})


def save(fig, name):
    out = ROOT / 'figures'
    out.mkdir(exist_ok=True)
    for suffix in ['pdf', 'png']:
        buffer = io.BytesIO()
        fig.savefig(buffer, format=suffix, dpi=220, bbox_inches=None)
        target = out / f'{name}.{suffix}'
        temporary = target.with_suffix(target.suffix + '.tmp')
        with temporary.open('wb') as stream:
            stream.write(buffer.getvalue())
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    plt.close(fig)


def main():
    contrasts = pd.read_csv(ROOT / 'results/grid/contrasts.csv')
    probes = pd.read_csv(ROOT / 'results/grid/common_state_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.5))
    fig.subplots_adjust(left=.13, right=.975, bottom=.21, top=.78, wspace=.43)
    left, right = axes
    styles = [('nominal', 'selective', BLUE, 'o', -.24),
              ('nominal', 'none', BLUE, '^', -.08),
              ('persistence_0p5', 'selective', ORANGE, 'o', .08),
              ('persistence_0p5', 'none', ORANGE, '^', .24)]
    for setting, mode, color, marker, offset in styles:
        rows = contrasts[(contrasts.setting == setting) & (contrasts['mode'] == mode)].set_index('grid').loc[[41, 81, 161]]
        x = rows.estimate.to_numpy() * 1000
        low = rows.family95_low.to_numpy() * 1000
        high = rows.family95_high.to_numpy() * 1000
        left.errorbar(x, np.arange(3) + offset, xerr=np.stack([x-low, high-x]),
                      fmt=marker, color=color, ms=5.2, capsize=2.2, elinewidth=1.0,
                      markerfacecolor='white' if mode == 'none' else color)
    left.axvline(0, color=GRAY, linestyle='--', linewidth=.9)
    left.set_yticks(range(3), ['41 points', '81 points', '161 points'])
    left.invert_yaxis()
    left.set_ylim(2.5, -.5)
    left.set_xlim(-.64, .64)
    left.set_xticks([-.6, -.3, 0, .3, .6])
    left.set_xlabel('Cost difference from 321 points\n(units of 0.001)', labelpad=8)
    left.set_title('(a) Paired campaign cost', pad=12)
    left.grid(axis='x', color='#E8EDF0', linewidth=.7)
    left.set_axisbelow(True)
    for mode, decision, color, marker, label in [
        ('none', 'chart', GRAY, '^', 'No-review chart'),
        ('selective', 'chart', BLUE, 'o', 'Selective chart'),
        ('selective', 'query', GREEN, 's', 'Review request')]:
        rows = probes[(probes['mode'] == mode) & (probes.decision == decision)].set_index('grid').loc[[41, 81, 161]]
        right.plot(range(3), rows.pooled_disagreement_rate.to_numpy() * 100,
                   color=color, marker=marker, linewidth=1.4, markersize=5.0, label=label)
    right.set_xticks(range(3), ['41', '81', '161'])
    right.set_ylim(-.003, .135)
    right.set_yticks([0, .04, .08, .12], ['0', '0.04', '0.08', '0.12'])
    right.set_xlabel('Belief-grid points', labelpad=8)
    right.set_ylabel('Common-state disagreement (%)', labelpad=7)
    right.set_title('(b) Decisions at identical states', pad=12)
    right.grid(axis='y', color='#E8EDF0', linewidth=.7)
    right.set_axisbelow(True)
    right.legend(loc='upper right', bbox_to_anchor=(1.015, .985), frameon=False,
                 fontsize=9.5, handlelength=1.5, borderpad=.25, labelspacing=.6)
    handles = [Line2D([0], [0], color=BLUE, linewidth=2, label='Nominal law'),
               Line2D([0], [0], color=ORANGE, linewidth=2, label='Actual persistence 0.50'),
               Line2D([0], [0], color=GRAY, marker='o', linestyle='None', label='Selective review'),
               Line2D([0], [0], color=GRAY, marker='^', markerfacecolor='white', linestyle='None', label='No review')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .995),
               ncol=2, frameon=False, columnspacing=2.0, handlelength=2,
               labelspacing=.65)
    save(fig, 'grid_refinement')


if __name__ == '__main__':
    main()
