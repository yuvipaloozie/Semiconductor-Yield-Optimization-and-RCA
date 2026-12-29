"""Notebook and README figures built from out-of-time scores."""
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)


def periods(scores):
    for start, rows in scores.groupby('period'):
        label = pd.Timestamp(start).strftime('%b %d') + '–' + rows.time.max().strftime('%d')
        yield label, rows


def confusion_figure(scores):
    fig = Figure(figsize=(10, 3.6), layout='constrained')
    fig.suptitle('Adaptive alarms by observed outcome', fontsize=15, weight='bold')
    for ax, (label, rows) in zip(fig.subplots(1, 3), periods(scores)):
        counts = confusion_matrix(rows.actual, rows.alarm, labels=[0, 1])
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap='Blues', vmin=0, vmax=1)
        ax.set(xticks=[0, 1], xticklabels=['No alarm', 'Alarm'],
               yticks=[0, 1], yticklabels=['Pass', 'Fail'])
        ax.set_title(f'{label}   ·   n = {len(rows)}', pad=10)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{counts[i,j]}\n{rates[i,j]:.1%}', ha='center',
                        va='center', fontsize=13, color='white' if rates[i,j] > .55 else '#152637')
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig


def ranking_figure(scores):
    fig = Figure(figsize=(10, 4.3), layout='constrained')
    roc, pr = fig.subplots(1, 2)
    roc.plot([0, 1], [0, 1], '--', color='#8895a0', lw=1)
    for color, (label, rows) in zip(['#1c69d4', '#b94322', '#008073'], periods(scores)):
        y, s = rows.actual, rows.score
        fp, tp, _ = roc_curve(y, s)
        precision, recall, _ = precision_recall_curve(y, s)
        roc.step(fp, tp, where='post', color=color, lw=2,
                 label=f'{label}    AUC {roc_auc_score(y,s):.3f}')
        pr.step(recall, precision, where='post', color=color, lw=2,
                label=f'{label}    AP {average_precision_score(y,s):.3f}')
    for ax, title, x, y, loc in [
            (roc, 'ROC', 'False positive rate', 'True positive rate', 'lower right'),
            (pr, 'Precision vs. recall', 'Recall', 'Precision', 'upper right')]:
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xlabel=x, ylabel=y)
        ax.set_title(title, weight='bold', loc='left')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc=loc, framealpha=.95)
    return fig
