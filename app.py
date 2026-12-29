import json
from base64 import b64encode
from pathlib import Path

import streamlit as st
import pandas as pd
from src.trends import plot_historian_trend

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Fab Yield Dashboard", page_icon=(ROOT/"assets/wafer.svg").read_text(), layout="wide", initial_sidebar_state="expanded")
font = b64encode((ROOT/'assets/fonts/GoogleSans.woff').read_bytes()).decode()
st.html("""<style>
@font-face{font-family:'Google Sans';src:url(data:font/woff;base64,FONT_DATA) format('woff');font-weight:400 700}
.stApp :is(h1,h2,h3,p,button,label,[data-testid=stMetricValue],[data-baseweb=select] div){font-family:'Google Sans',Arial,sans-serif}
.block-container{padding-top:3.6rem;max-width:1200px}
.stApp h1{font-size:1.9rem;letter-spacing:-.025em;padding:0}
.stApp h2,.stApp h3{font-size:1.25rem}
[data-testid=stSidebar]{background:#1a2129}
[data-testid=stSidebar] :is(h2,p,label,button,[data-testid=stSlider] div){color:white!important}
[data-testid=stSidebar] button[kind=secondary]{border-radius:3px;background:#262e38;border:1px solid #6b7885}
[data-testid=stSidebar] button[kind=secondary]:hover{background:#3c4856}
[data-testid=stSidebar] [data-testid=stSlider] [role=slider]>div{color:#aad3ff!important}
[data-testid=stSidebar] button[kind=primary]{background:#1c69d4;border:0;border-radius:3px}
[data-testid=stSidebar] button[kind=primary]:hover{background:#0653b6}
[data-testid=stSidebar] [data-baseweb=select]>div{background:white;border-radius:3px}
[data-testid=stMetricValue]{font-size:1.6rem;font-variant-numeric:tabular-nums}
</style>""".replace('FONT_DATA', font))


@st.cache_data
def load_and_prep_data(filepath):
    report = json.loads((ROOT/'reports/metrics.json').read_text())
    scores = pd.read_csv(ROOT/'reports/predictions.csv', parse_dates=['time'])
    sensors = {f['period']: list(f['drivers'])[:3] for f in report['folds']}
    raw = pd.read_csv(filepath, usecols=sorted(set().union(*sensors.values())))
    return scores.join(raw, on='row'), sensors


def reset():
    st.session_state.pos = 1
    st.session_state.playing = False


def toggle():
    if st.session_state.pos >= len(live_feed):
        st.session_state.pos = 0
    st.session_state.playing = not st.session_state.playing


data, channels = load_and_prep_data(ROOT/"data/uci-secom.csv")
state = st.session_state
state.setdefault('pos', 15)
state.setdefault('playing', False)

st.title("Plant Operations Dashboard")
st.sidebar.header("System Controls")
period = st.sidebar.selectbox("Test period", list(channels)[::-1], on_change=reset,
                              format_func=lambda k: pd.Timestamp(k).strftime('From %d %b %Y'))
live_feed = data[data.period == period].reset_index(drop=True)
TOP_3 = channels[period]
sim_speed = st.sidebar.slider("Seconds per record", 0.1, 2.0, 0.5)
st.sidebar.button("Pause" if state.playing else ("Replay" if state.pos == len(live_feed) else "Start"),
                  type="primary", width="stretch", on_click=toggle)
st.sidebar.button("Reset", width="stretch", on_click=reset)


@st.fragment(run_every=sim_speed if state.playing else None)
def monitor():
    if state.playing:
        state.pos += 1
        if state.pos == len(live_feed):
            state.playing = False
            st.rerun()
    history_df = live_feed.iloc[:state.pos]
    row = history_df.iloc[-1]
    status = "Running" if state.playing else ("Complete" if state.pos == len(live_feed) else "Paused")
    st.caption(f"SECOM replay  /  {status}  /  {row.time:%d %b %Y, %H:%M}  /  Record {state.pos} of {len(live_feed)}  /  Alarms {history_df.alarm.sum()}")
    met_col1, met_col2, met_col3 = st.columns(3)
    met_col1.metric("Risk score" + (" | ALARM" if row.alarm else ""), f"{row.score:.4f}")
    accuracy = history_df.alarm.eq(history_df.actual).mean()
    met_col2.metric("Accuracy", f"{accuracy:.1%}")
    failures = int(history_df.actual.sum())
    caught = int((history_df.alarm & history_df.actual.eq(1)).sum())
    met_col3.metric(f"Recall ({caught}/{failures})" if failures else "Recall",
                    f"{caught / failures:.1%}" if failures else "—")
    st.pyplot(plot_historian_trend(history_df.tail(15), TOP_3), width="stretch")

    st.markdown("### Sensor Log")
    log = history_df.tail(50).iloc[::-1]
    records = log[['time', *TOP_3, 'score']].copy()
    records.columns = ['Time', *[f'Sensor {s}' for s in TOP_3], 'Risk score']
    records['System output'] = log.alarm.map({True: 'Alarm', False: 'No alarm'})
    records.loc[(log.score > log.cutoff) & ~log.available, 'System output'] = 'Budget held'
    records['Actual result'] = log.actual.map({1: 'Fail', 0: 'Pass'})
    records['Validation'] = (log.alarm == log.actual).map({True: 'Correct', False: 'Miss'})
    st.dataframe(records, width="stretch", hide_index=True,
                 column_config={'Risk score': st.column_config.NumberColumn(format='%.4f')})


monitor()
