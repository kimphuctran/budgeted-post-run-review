"""Draw publication figures from saved attribute-case outputs only."""
from pathlib import Path
import hashlib
import io
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 9, 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_figure(fig, base):
    """Serialize completely in memory and atomically publish verified bytes."""
    records = []
    for extension in ('pdf', 'png'):
        target = base.with_suffix('.'+extension)
        stream = io.BytesIO()
        fig.savefig(stream, format=extension, dpi=180)
        payload = stream.getvalue()
        if len(payload) < 1000:
            raise RuntimeError(f'Unexpectedly small {extension} figure')
        if extension == 'pdf':
            if len(PdfReader(io.BytesIO(payload)).pages) != 1:
                raise RuntimeError('Figure PDF must have exactly one page')
        elif not payload.startswith(b'\x89PNG\r\n\x1a\n'):
            raise RuntimeError('PNG signature missing')
        temporary = target.with_name(target.name+f'.{os.getpid()}.tmp')
        with temporary.open('wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        if target.read_bytes() != payload:
            raise RuntimeError(f'Figure bytes changed after publication: {target.name}')
        if extension == 'pdf' and len(PdfReader(target).pages) != 1:
            raise RuntimeError(f'Published PDF is unreadable: {target.name}')
        records.append({'name': target.name, 'bytes': len(payload),
                        'sha256': hashlib.sha256(payload).hexdigest()})
    return records


def main():
    output = ROOT/'figures'; output.mkdir(exist_ok=True)
    hp = ROOT/'results/attribute_case/worked_history.csv'
    sp = ROOT/'results/attribute_case/summary.json'
    input_hashes = {'history': digest(hp), 'summary': digest(sp)}
    published = []
    frame = pd.read_csv(hp)
    summary = json.loads(sp.read_text())
    t = frame.time.to_numpy()
    h = float(summary['threshold'])
    transfer = (frame.original_category1-frame.edited_category1).to_numpy()
    assert np.array_equal(transfer, (frame.edited_category0-frame.original_category0).to_numpy())
    assert np.all(transfer >= 0)
    original_terminal = [int(frame.iloc[-1][f'original_category{j}']) for j in range(4)]
    edited_terminal = [int(frame.iloc[-1][f'edited_category{j}']) for j in range(4)]
    assert original_terminal == edited_terminal

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True,
                            gridspec_kw={'height_ratios': [2.2, 1.]})
    a, b = axs
    a.plot(t, frame.original_mewma, color='#245A91', lw=1.8,
           marker='o', ms=3.2, label='Observed history')
    a.plot(t, frame.edited_mewma, color='#27846B', lw=1.7,
           marker='s', ms=2.8, label='Edited history replay')
    a.axhline(h, color='#AD6B16', lw=1.5, ls='--', label=f'Limit = {h:.4f}')
    a.scatter([t[-1]], [frame.original_mewma.iloc[-1]], marker='o', s=48,
              color='#B03940', zorder=6)
    a.annotate('Issued alarm at 15', xy=(t[-1], frame.original_mewma.iloc[-1]),
               xytext=(9.7, 12.65), ha='left', va='center', fontsize=9,
               arrowprops={'arrowstyle': '->', 'color': '#B03940', 'lw': 1.},
               color='#832D32')
    a.set_ylim(0, 13.35)
    a.set_ylabel('MEWMA statistic')
    a.set_title('(a) The statistic changes through its accumulated state', loc='left', pad=8)
    a.legend(loc='upper left', bbox_to_anchor=(0, .77), frameon=False, handlelength=2.6)
    a.grid(axis='y', alpha=.16, lw=.6)

    b.bar(t, transfer, width=.62, color='#27846B', edgecolor='#1A5C49', lw=.6)
    for when in t[transfer > 0]:
        b.text(when, 1.05, '1', ha='center', va='bottom', fontsize=9)
    b.set_ylim(0, 1.62)
    b.set_yticks([0, 1])
    b.set_xticks(t)
    b.set_xlim(.5, 16.0)
    b.set_ylabel('Items transferred')
    b.set_xlabel('Observation index')
    b.set_title('(b) Integer transfers from category 1 to category 0', loc='left', pad=7)
    b.text(10.0, 1.25, 'Terminal counts unchanged\n(18, 12, 7, 13)',
           ha='left', va='top', fontsize=9, linespacing=1.4)
    # The two labelled levels are sufficient here; a gridline crossed the note.
    b.grid(False)
    fig.subplots_adjust(left=.105, right=.98, top=.94, bottom=.11, hspace=.36)
    published.extend(save_figure(fig, output/'attribute_replay'))
    plt.close(fig)

    # Two frozen classifiers share precisely the same assessment paths.
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.85))
    labels = ['C1 shift', 'C2 shift', 'C1 drift', 'Dispersion']
    vmax = 384
    for ax, rec, title in zip(axs, summary['classifier_results'],
                              ['(a) Random forest', '(b) Logistic classifier']):
        cm = np.asarray(rec['confusion_matrix'])
        assert cm.shape == (4, 4) and np.all(cm.sum(axis=1) == 384)
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=vmax, interpolation='nearest')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                         color='white' if cm[i,j] > .58*vmax else '#17324D', fontsize=9)
        ax.set_xticks(range(4), labels, rotation=35, ha='right', rotation_mode='anchor')
        ax.set_yticks(range(4), labels)
        ax.tick_params(length=0)
        ax.set_xlabel('Predicted pattern')
        ax.set_title(f"{title}\nAccuracy = {rec['alarm_conditional_accuracy']:.3f}", pad=8)
        ax.spines['bottom'].set_visible(False); ax.spines['left'].set_visible(False)
    axs[0].set_ylabel('Generated pattern')
    fig.subplots_adjust(left=.135, right=.98, top=.80, bottom=.27, wspace=.46)
    published.extend(save_figure(fig, output/'attribute_confusion'))
    plt.close(fig)
    assert input_hashes == {'history': digest(hp), 'summary': digest(sp)}
    audit = {'source_history_sha256': digest(hp), 'source_summary_sha256': digest(sp),
             'source_arrays_unchanged': True, 'history_transfer_indices': t[transfer > 0].tolist(),
             'total_integer_transfers': int(transfer.sum()),
             'terminal_counts_unchanged': original_terminal == edited_terminal,
             'figures': ['attribute_replay.pdf', 'attribute_confusion.pdf'],
             'atomic_publication': True, 'published_files': published}
    (ROOT/'audit/attribute_figures.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__': main()
