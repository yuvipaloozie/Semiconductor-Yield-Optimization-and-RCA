"""Generate the README result tables and all figures from the same run."""
import pandas as pd
from .diagnostics import confusion_figure, ranking_figure
from .trends import plot_historian_trend

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .evaluation import POLICIES, ROOT

NAVY, BLUE, COPPER, PAPER = '#1a2129', '#1c69d4', '#ad412a', '#ffffff'


def plots(report):
    folder = ROOT / 'assets'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'text.color': NAVY, 'axes.labelcolor': NAVY,
                         'xtick.color': NAVY, 'ytick.color': NAVY, 'font.size': 11})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=PAPER)
    for ax, (key, name) in zip(axes, POLICIES.items()):
        a = report[key]
        ax.set_facecolor(PAPER)
        ax.barh([1, 0], [a['tp'], a['fn']], color=BLUE, height=.42)
        ax.barh([1, 0], [a['fp'], a['tn']], left=[a['tp'], a['fn']], color='#ccd9de', height=.42)
        for pos, (f, p) in enumerate([(a['fn'], a['tn']), (a['tp'], a['fp'])]):
            ax.text(0, pos+.29, f'{f} failures   /   {p} passes', fontsize=10)
        ax.set_title(name, loc='left', fontsize=15, weight='bold', pad=10)
        ax.set_ylim(-.45, 1.62)
        ax.set_xlim(0, report['alarm']['records'])
        ax.set_yticks([1, 0], ['Review', 'Skip'])
        ax.set_xlabel('Records')
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle('Which records would go to inspection?', x=.08, ha='left', fontsize=19, weight='bold')
    fig.subplots_adjust(left=.09, right=.98, top=.75, bottom=.18, wspace=.3)
    fig.savefig(folder/'review_outcomes.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    x = np.arange(1., 41.)
    for (key, label), color in zip(POLICIES.items(), [BLUE, COPPER]):
        d = report[key]
        ax.plot(x, (d['fp']+x*d['fn'])*report['fp_cost']/1000, color=color, lw=3, label=label)
    ax.axvline(report['fn_cost']/report['fp_cost'], color=NAVY, ls=':', label='Assumed ratio')
    ax.set(xlabel='Cost of one miss relative to one false flag', ylabel='Scenario loss ($ thousands)')
    ax.legend(frameon=False)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', alpha=.22)
    ax.set_title('When is the extra inspection workload worth it?', fontsize=17, loc='left', weight='bold', pad=18)
    fig.tight_layout(pad=2)
    fig.savefig(folder/'business_impact.png', dpi=160)
    plt.close(fig)


    fig, axes = plt.subplots(1, len(report['folds']), figsize=(12,4), facecolor=PAPER)
    for ax, fold in zip(axes, report['folds']):
        pairs = list(fold['drivers'].items())[::-1]
        ax.set_facecolor(PAPER)
        ax.barh([p[0] for p in pairs], [p[1] for p in pairs], color=BLUE, height=.6)
        ax.set_title(fold['period'], loc='left', color=NAVY)
        ax.set_xlabel('Mean absolute contribution')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    high = max(max(f['drivers'].values()) for f in report['folds'])
    for ax in axes:
        ax.set_xlim(0,high*1.1)
    fig.suptitle('Top channels by test period  /  TreeSHAP in log-odds units', fontsize=16, color=NAVY, weight='bold')
    fig.tight_layout(pad=2)
    fig.savefig(folder/'shap_summary.png', dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,4),facecolor=PAPER)
    ax.set_facecolor(PAPER)
    for fold, color in zip(report['folds'], [BLUE,COPPER,NAVY]):
        if fold['pdp']:
            ax.plot(fold['grid'], fold['pdp'], label=fold['period'], color=color, lw=2.5)
    ax.legend(frameon=False)
    ax.spines[:].set_visible(False)
    ax.set_title('Channel 103  /  Partial dependence by test period', loc='left', weight='bold', fontsize=16)
    ax.set(xlabel='Channel 103 value', ylabel='Mean model score')
    fig.tight_layout(pad=2)
    fig.savefig(folder/'operating_103.png', dpi=155)
    plt.close(fig)

def tables(m):
    lines = [
        '| Policy | Alarms | Caught | False alarms | Accuracy | Precision | Recall | Modeled cost |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'
    ]
    def row(label, d):
        return (f"| {label} | {d['reviews']}/{d['records']} | {d['tp']}/{d['failures']} | "
                f"{d['fp']} | {d['accuracy']:.2%} | {d['precision']:.2%} | {d['recall']:.2%} | "
                f"${d['loss']:,} |")
    lines.extend(row(label, m[key]) for key, label in POLICIES.items())
    lines.extend(['', '![Review decisions by outcome](assets/review_outcomes.png)', '',
                  '### Adaptive alarms by test period', '',
                  '| Start | Alarms | Caught | False alarms | Accuracy | Precision | Recall | Modeled cost |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    lines.extend(row(f['period'], f['alarm']) for f in m['folds'])
    return '\n'.join(lines)


def publish(m):
    plots(m)
    fold = m['folds'][-1]
    tags = list(fold['drivers'])[:3]
    scores = pd.read_csv(ROOT/'reports/predictions.csv', parse_dates=['time'])
    confusion_figure(scores).savefig(ROOT/'assets/confusion.png', dpi=145)
    ranking_figure(scores).savefig(ROOT/'assets/ranking.png', dpi=145)
    raw = pd.read_csv(ROOT/'data/uci-secom.csv', usecols=tags)
    window = scores[scores.period == fold['period']].head(15).join(raw, on='row')
    plot_historian_trend(window, tags).savefig(ROOT/'assets/replay.png', dpi=150)
    readme = ROOT / 'README.md'
    before, rest = readme.read_text(encoding='utf8').split('<!-- results -->')
    _, after = rest.split('<!-- end results -->')
    readme.write_text(before+'<!-- results -->\n\n'+tables(m)+'\n\n<!-- end results -->'+after,
                      encoding='utf8', newline='\n')
