"""Shared Matplotlib view for the notebook and Streamlit replay."""
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def plot_historian_trend(history_df, sensors):
    fig = Figure(figsize=(8.6, 6.4))
    axes = fig.subplots(3, 1, sharex=True)
    x = range(len(history_df))
    score = history_df['score']
    for ax, sensor in zip(axes, sensors):
        risk = ax.twinx()
        pv, = ax.plot(x, history_df[sensor], 'o-', color='#1a2129', lw=2, ms=4)
        line, = risk.plot(x, score, color='#1c69d4', lw=1.8, marker='.', ms=4)
        limit, = risk.plot(x, history_df.cutoff, color='#536377', ls='--', lw=1.4)
        alarms, = risk.plot(x, score.where(history_df.alarm), 'o', color='#c53224', ms=6)
        risk.set_ylim(-.01, max(.2, score.max() + .04, history_df.cutoff.max() + .04))
        ax.set_title(f'Sensor {sensor}', loc='left', color='#262626', weight='bold', fontsize=13)
        ax.set_xlim(-.2, max(1, len(history_df)-1) + .2)
        ax.grid(color='#e6e6e6', lw=.8)
        for axis, color in [(ax, '#3c3c3c'), (risk, '#0653b6')]:
            axis.spines[:].set_visible(False)
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.tick_params(length=0, pad=5, colors=color, labelsize=12)
    axes[0].legend([pv, line, limit, alarms], ['Reading', 'Score', 'Threshold', 'Alarm'],
                   loc='lower right', bbox_to_anchor=(1, 1), ncol=4, frameon=False,
                   fontsize=11, columnspacing=1, handlelength=1.5, borderaxespad=0)
    ticks = list(x)[::3]
    axes[-1].set_xticks(ticks, history_df.time.iloc[ticks].dt.strftime('%d %b  %H:%M'))
    fig.subplots_adjust(left=.085, right=.925, top=.925, bottom=.065, hspace=.46)
    return fig
