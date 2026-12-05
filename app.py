"""CausalTwin dashboard.  Run:  python -m streamlit run app.py   (design: DESIGN.md)"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from causaltwin.live import LiveFeed
from causaltwin.pipeline import run_all
from causaltwin.recommender import LEVERS, pick_plan
from causaltwin.simulator import REGIME_EDGE, TRUE_EDGES_AFTER, true_risk
from theme import (COOLANT, CSS, FAULT, INK, LINE, MUTED, QUIET, SHIFT, SIGNAL, SURFACE, esc, legend, note,
                   stats, tip)

st.set_page_config(page_title="CausalTwin", page_icon="●", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

UNITS = {"ambient_temp": "°C", "feed_rate": "mm/min", "coolant_flow": "L/min", "spindle_load": "%",
         "bearing_temp": "°C", "vibration": "mm/s", "acoustic_emission": "dB", "power_draw": "kW"}
NICE = {"ambient_temp": "Ambient temp", "feed_rate": "Feed rate", "coolant_flow": "Coolant flow",
        "spindle_load": "Spindle load", "bearing_temp": "Bearing temp", "vibration": "Vibration",
        "acoustic_emission": "Acoustic noise", "power_draw": "Power draw", "failure": "FAILURE",
        "H": "Material hardness\n(hidden)"}


def pct(x):
    return f"{x * 100:.0f}%"


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def pts(d):
    return None if abs(d) < 0.005 else f"{d * 100:+.0f} pts"


@st.cache_resource(show_spinner="Reading the machine, finding causes, running experiments (about 25 s)…")
def load():
    return run_all(seed=7)


R = load()
df, edges, twin, naive, start = R["df"], R["edges"], R["twin"], R["naive"], R["start"]
rec, cr = R["rec"], R["causal_risk"]
base = twin.risk(start, {})
T = len(df)
lever = rec["top"]["lever"]
lever_pct = R["causal_iv"][lever]
last, prev = df.iloc[-1], df.iloc[-61]
vib_z = (df.vibration.iloc[-15:].mean() - df.vibration.mean()) / df.vibration.std()

# =================================================================== HERO (live)
html(f"""
<div class="ct-top"><div class="ct-mark"><span></span>CausalTwin</div>
<div class="ct-where">Spindle 7, a simulated CNC machine</div></div>
<div class="ct-demo">
 <div><span class="pill">Demo data</span>
  <q>This is a simulated machine with a known ground truth, so we can prove our answers are correct.
  On a real factory, you'd plug in live sensor data instead.</q></div>
 <div><h6>Could it use real data?</h6><ul>
  <li><b>Yes:</b> swap the simulator for a feed or CSV of real sensor readings.</li>
  <li><b>Needs care:</b> step 3 (experiments) means small, safe nudges on the real machine.</li>
  <li><b>Demo only:</b> "reveal the real machine". Nobody knows a real machine's true rules.</li>
 </ul></div>
</div>
""")

TICK_MIN, TICK_S = 5, 2.0
FIX = dict(R["causal_iv"])
TARGET = rec["target"]


def live_feed() -> LiveFeed:
    if "live" not in st.session_state:
        st.session_state.live = LiveFeed(R["snapshot"], df, twin)
        st.session_state.running = False
        st.session_state.last_tick = 0.0
    return st.session_state.live


def set_running(on: bool):
    st.session_state.running = on
    st.session_state.last_tick = time.time()


def reset_live():
    for k in ("live", "running", "last_tick"):
        st.session_state.pop(k, None)


live_feed()
st.session_state.ticking = st.session_state.running  # what run_every below was built with


@st.fragment(run_every=TICK_S if st.session_state.running else None)
def hero():
    L = live_feed()
    if st.session_state.running != st.session_state.ticking:
        st.rerun()  # start/stop the clock: run_every only changes on a full rerun
    trips = []
    if st.session_state.running and time.time() - st.session_state.last_tick >= TICK_S * 0.8:
        trips = L.advance(TICK_MIN)
        st.session_state.last_tick = time.time()
    at_start = L.t == L.t0 and not L.fix
    risk = base if at_start else L.risk
    hist = L.hist
    now, hour_ago = hist.iloc[-1], hist.iloc[-61] if len(hist) > 60 else hist.iloc[0]
    vz = (hist.vibration.tail(15).mean() - df.vibration.mean()) / df.vibration.std()
    danger = risk["mean"] > TARGET

    # ---- live controls
    c1, c2, c3 = st.columns([1.3, 1, 5], vertical_alignment="center")
    if st.session_state.running:
        c1.button("Pause live feed", on_click=set_running, args=(False,), use_container_width=True)
    else:
        c1.button("Start live feed", on_click=set_running, args=(True,), type="primary", use_container_width=True)
    c2.button("Reset", on_click=reset_live, use_container_width=True, disabled=at_start and not st.session_state.running)
    state = "on" if st.session_state.running else ""
    label = "Live" if st.session_state.running else ("Paused" if not at_start else "Snapshot")
    c3.markdown(f'<div class="ct-live {state}"><span class="dot"></span><span><b>{label}: minute {L.t:,}</b>. '
                f'Every {TICK_S:.0f} s the machine runs {TICK_MIN} more minutes. The tabs below show the analysis '
                f'at minute {L.t0:,}.</span></div>', unsafe_allow_html=True)

    # ---- hero
    left, right = st.columns([7, 5], gap="large", vertical_alignment="bottom")
    kick_col, kick = (FAULT, f"Alarm: {pct(risk['mean'])} chance this machine fails in the next hour") if danger else \
        (COOLANT, f"Under the {pct(TARGET)} target: {pct(risk['mean'])} chance of a failure in the next hour")
    if trips:
        aside = f'<b style="color:{FAULT}">Fault trip at minute {trips[-1]:,}.</b> The real machine just failed.'
    else:
        aside = (f"Vibration is {vz:+.1f}σ above normal, but damping it changes the risk by "
                 f'<b style="color:{SIGNAL}">0 points</b>. It\'s a symptom.')
    left.markdown(f"""
<div class="ct-kicker" style="color:{kick_col}">{kick}</div>
<h1 class="ct-h1">The cause is {esc(LEVERS[lever]['label'])}, not the bearing.</h1>
<p class="ct-lede">Vibration is spiking, so the usual move is to replace the bearing. But vibration is only a
symptom. The coolant line is clogging, the bearing overheats, and the heat is what trips the machine.</p>
<div class="ct-chain">
 <div class="ct-node cause"><b>Coolant flow</b><i>{now.coolant_flow:.1f} {UNITS['coolant_flow']}</i></div>
 <div class="ct-arrow"></div>
 <div class="ct-node"><b>Bearing temp</b><i>{now.bearing_temp:.1f} °C</i></div>
 <div class="ct-arrow"></div>
 <div class="ct-node {'fail' if danger else 'cause'}"><b>Failure risk, next hour</b><i>{pct(risk['mean'])}</i></div>
</div>
<div class="ct-aside">{aside}</div>""", unsafe_allow_html=True)

    what = f"{'Raise' if lever_pct > 0 else 'Cut'} {esc(LEVERS[lever]['label'])} by {abs(lever_pct) * 100:.0f}%"
    if not L.fix:
        after = cr if at_start else L.what_if(FIX)
        right.markdown(f"""<div class="ct-act">
 <div class="lbl">Do this now</div><div class="what">{what}</div>
 <div class="risk"><span class="from">{pct(risk['mean'])}</span><span class="to">{pct(after['mean'])}</span></div>
 <div class="lbl">chance of failure in the next hour</div>
 <div class="note">Likely range {pct(after['lo'])} to {pct(after['hi'])}. Tested on the digital twin first,
 so nobody has to experiment on the real machine.</div></div>""", unsafe_allow_html=True)
        right.button("Apply this fix to the machine", type="primary", use_container_width=True,
                     on_click=L.apply_fix, args=(FIX,))
    else:
        since = L.t - L.fix_since
        new_trips = sum(t >= L.fix_since for t in L.failures)
        right.markdown(f"""<div class="ct-act running">
 <div class="lbl">Fix running for {since} minutes</div><div class="what">{what}</div>
 <div class="risk"><span class="from">{pct(L.risk_before_fix)}</span><span class="to">{pct(risk['mean'])}</span></div>
 <div class="lbl">chance of failure in the next hour, now</div>
 <div class="note">The real machine has had {new_trips} fault trip{'s' if new_trips != 1 else ''} since the fix.
 {'Start the live feed to watch the bearing cool down.' if not st.session_state.running else ''}</div></div>""",
                         unsafe_allow_html=True)
        right.button("Stop the fix", use_container_width=True, on_click=L.stop_fix)

    # ---- what happened since minute 12 000
    if L.t > L.t0:
        lg = pd.DataFrame(L.risk_log)
        h = hist[hist.index >= L.t0 - 60]
        f = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                          subplot_titles=["Failure chance, next hour (%)", "Bearing temp (°C) and coolant flow (L/min)"])
        f.add_trace(go.Scatter(x=lg.t, y=lg["mean"] * 100, mode="lines", line=dict(color=INK, width=2.5),
                               name="failure chance"), 1, 1)
        f.add_hline(y=TARGET * 100, line=dict(color=MUTED, dash="dot"), row=1, col=1)
        trips_all = [t for t in L.failures]
        if trips_all:
            f.add_trace(go.Scatter(x=trips_all, y=[100] * len(trips_all), mode="markers", name="fault trip",
                                   marker=dict(symbol="x", color=FAULT, size=9)), 1, 1)
        f.add_trace(go.Scatter(x=h.index, y=h.bearing_temp, mode="lines", line=dict(color=FAULT, width=1.6),
                               name="bearing temp"), 1, 2)
        f.add_trace(go.Scatter(x=h.index, y=h.coolant_flow, mode="lines", line=dict(color=COOLANT, width=1.6),
                               name="coolant flow"), 1, 2)
        if L.fix_since is not None:
            for c in (1, 2):
                f.add_vline(x=L.fix_since, line=dict(color=COOLANT, dash="dash"), row=1, col=c)
        f.update_yaxes(range=[0, 105], row=1, col=1)
        f.update_annotations(font=dict(size=12, color=MUTED))
        f.update_layout(height=250, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(f, use_container_width=True, key="live_chart")


hero()

with st.expander("New here? How this page works (1-minute read)"):
    html(f"""<div class="ct-guide"><div>
<h5>What happens, step by step</h5>
<ol class="ct-steps">
<li><b>The machine reports in every minute.</b> Eight sensors: coolant flow, bearing temperature, vibration,
acoustic noise, feed rate, spindle load, power and room temperature. Failures (fault trips) are logged too.</li>
<li><b>CausalTwin finds what really causes failures.</b> Many sensors rise and fall together by coincidence.
Three checks throw out the coincidences and keep only proven causes (tab 2).</li>
<li><b>It builds a digital twin.</b> That's a software copy of the machine, built only from the proven causes.</li>
<li><b>The twin predicts the next hour.</b> It replays the next 60 minutes many times and counts how often the
machine fails. That's the risk number at the top ({pct(base['mean'])} right now).</li>
<li><b>You try fixes on the twin, not the machine.</b> Move a slider and see the new risk instantly (tab 3).</li>
<li><b>It recommends the smallest fix that makes the machine safe enough</b>, explains why it works, and shows
why the obvious fixes don't (tab 4).</li>
</ol></div><div>
<h5>Words used on this page</h5>
<dl>
<dt>Failure risk</dt><dd>The chance the machine trips at least once in the next hour.</dd>
<dt>Cause vs symptom</dt><dd>Fixing a cause lowers the risk. A symptom only moves along with the problem;
fixing it changes nothing. Vibration here is a symptom.</dd>
<dt>Digital twin</dt><dd>The software copy of the machine you can safely experiment on.</dd>
<dt>Likely range</dt><dd>The twin is never 100% sure; 90% of its runs land inside this range.</dd>
<dt>Real machine (hidden)</dt><dd>This demo runs on a simulated machine, so we secretly know the true answer
and can check the twin against it (tab 5). On a real factory floor this would be live sensor data.</dd>
</dl></div></div>""")

tabs = st.tabs(["1  The alarm", "2  Find the cause", "3  Try a fix", "4  What to do", "5  Proof it works"])

# =================================================================== 1 ALARM
with tabs[0]:
    html(note("What the sensors say right now",
              "Each reading is compared with one hour ago. Teal marks the root cause, amber the symptom."))
    html(tip("Switch the time window to <i>Last 6 hours</i>. Bearing temp climbs while coolant flow sinks, and the red failure ticks pile up at the end."))
    cells = []
    for v, role in [("coolant_flow", "is-cause"), ("bearing_temp", ""), ("vibration", "is-symptom"),
                    ("acoustic_emission", ""), ("feed_rate", "")]:
        d = last[v] - prev[v]
        bad = d < 0 if v == "coolant_flow" else d > 0
        col = FAULT if bad and abs(d) > 0.05 else MUTED
        cells.append(f'<div class="{role}"><b>{NICE[v]}</b><i>{last[v]:.1f}<small>{UNITS[v]}</small></i>'
                     f'<em style="color:{col}">{d:+.1f} in the last hour</em></div>')
    cells.append(f'<div><b>Failures, last 24 h</b><i>{int(df.failure.iloc[-1440:].sum())}</i>'
                 f'<em style="color:{MUTED}">fault trips</em></div>')
    html('<div class="ct-strip">' + "".join(cells) + "</div>")

    c1, c2 = st.columns([3, 1])
    span = c2.radio("Time window", ["Last 6 hours", "Last 24 hours", "Everything"], index=2)
    all_sensors = c2.toggle("Show every sensor", False)
    c2.markdown(legend([("Failure", FAULT, ""), ("Coolant line flushed", COOLANT, "dash"),
                        ("Enclosure panel removed", SHIFT, "dash")]), unsafe_allow_html=True)
    n = {"Last 6 hours": 360, "Last 24 hours": 1440, "Everything": T}[span]
    view = df.iloc[-n:].iloc[::max(1, n // 1500)]
    show = ["bearing_temp", "coolant_flow", "vibration"] + (["acoustic_emission", "ambient_temp"] if all_sensors else [])
    color = {"coolant_flow": COOLANT, "vibration": SIGNAL, "bearing_temp": INK}
    fig = make_subplots(rows=len(show), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[f"{NICE[v]} ({UNITS[v]})" for v in show])
    for i, v in enumerate(show, 1):
        fig.add_trace(go.Scattergl(x=view.index, y=view[v], mode="lines", name=NICE[v],
                                   line=dict(width=1.3, color=color.get(v, MUTED))), i, 1)
    fails = df.index[(df.failure > 0) & (df.index >= T - n)]
    fig.add_trace(go.Scatter(x=fails, y=[df.bearing_temp.max() + 2] * len(fails), mode="markers",
                             marker=dict(symbol="line-ns-open", color=FAULT, size=9), name="failure"), 1, 1)
    for ev in R["events"]:
        if ev["type"] in ("maintenance", "regime") and ev["t"] >= T - n:
            fig.add_vline(x=ev["t"], line=dict(color=COOLANT if ev["type"] == "maintenance" else SHIFT,
                                               dash="dash", width=1.5))
    fig.update_annotations(font=dict(size=12, color=MUTED), x=0, xanchor="left")
    fig.update_layout(height=190 * len(show) + 30, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(title_text="minute", row=len(show), col=1)
    c1.plotly_chart(fig, use_container_width=True)
    with st.expander("Maintenance log"):
        st.dataframe(pd.DataFrame([e for e in R["events"] if e["type"] != "failure"])
                     .rename(columns={"t": "minute", "type": "kind", "label": "what happened"}), hide_index=True)

# =================================================================== 2 CAUSE
POS = {"feed_rate": (0, 2.0), "ambient_temp": (0, 0.5), "coolant_flow": (0, -1.0),
       "spindle_load": (1.1, 2.0), "bearing_temp": (2.1, 0.0), "H": (2.1, 3.1),
       "power_draw": (3.2, 2.9), "acoustic_emission": (3.2, 1.6), "vibration": (3.2, -1.2),
       "failure": (4.3, 0.4)}


def draw_graph(elist, reveal=False, height=500):
    fig = go.Figure()
    for e in elist:
        (x0, y0), (x1, y1) = POS[e["source"]], POS[e["target"]]
        dx, dy = x1 - x0, y1 - y0
        L = np.hypot(dx, dy)
        sx, sy = x0 + dx * 0.22 / L, y0 + dy * 0.22 / L
        ex, ey = x1 - dx * 0.34 / L, y1 - dy * 0.34 / L
        fig.add_trace(go.Scatter(x=[sx, ex], y=[sy, ey], mode="lines", hoverinfo="text", text=e.get("hover", ""),
                                 line=dict(color=e["color"], width=e.get("width", 3), dash=e.get("dash", "solid")),
                                 opacity=e.get("opacity", 1.0), showlegend=False))
        fig.add_annotation(x=x1 - dx * 0.31 / L, y=y1 - dy * 0.31 / L, ax=ex - dx * 0.05 / L, ay=ey - dy * 0.05 / L,
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.2,
                           arrowwidth=2, arrowcolor=e["color"], opacity=e.get("opacity", 1.0))
        if e.get("label"):
            fig.add_annotation(x=(sx + ex) / 2, y=(sy + ey) / 2, text=e["label"], showarrow=False,
                               font=dict(size=10, color=e["color"]), bgcolor="rgba(255,255,255,0.9)")
    nodes = [k for k in POS if k != "H" or reveal]
    fill = [FAULT if k == "failure" else SURFACE for k in nodes]
    edge = [FAULT if k == "failure" else (QUIET if k == "H" else INK) for k in nodes]
    txt = ["white" if k == "failure" else (MUTED if k == "H" else INK) for k in nodes]
    fig.add_trace(go.Scatter(
        x=[POS[k][0] for k in nodes], y=[POS[k][1] for k in nodes], mode="markers+text",
        marker=dict(size=[60 if k == "failure" else 50 for k in nodes], color=fill, line=dict(color=edge, width=2)),
        text=[NICE[k].replace("\n", "<br>").replace(" ", "<br>", 1) if k != "H" else "Hardness<br>(hidden)"
              for k in nodes],
        textposition="middle center", textfont=dict(size=10, color=txt), hoverinfo="skip", showlegend=False))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(visible=False, range=[-0.5, 4.8]), yaxis=dict(visible=False, range=[-1.7, 3.6]))
    return fig


STYLE = {"verified": dict(color=COOLANT), "observational": dict(color=SIGNAL, dash="dash"),
         "refuted": dict(color=FAULT, dash="dot", opacity=0.5),
         "correlation only": dict(color=QUIET, width=1, opacity=0.45)}

with tabs[1]:
    lad = R["ladder"]
    html(note("How CausalTwin separates causes from coincidences",
              "Lots of sensors rise and fall together. Only some of those links are real causes. "
              "It filters them in three steps:"))
    html(tip("Pick <i>Proven causes + every coincidence</i> to see the messy raw picture, then go back. Turn on <i>Reveal the hidden factor</i> to see why acoustic noise fooled step 2."))
    html(f"""<ol class="ct-steps">
<li><b>Which sensors move together?</b> {lad.edges.iloc[0]} links, but only {pct(lad.precision.iloc[0])} of them are real.
Vibration looks guilty here.</li>
<li><b>Which links still hold once the other sensors are accounted for?</b> Down to {lad.edges.iloc[1]} links,
{pct(lad.precision.iloc[1])} real. Vibration drops out: it only rose because the bearing got hot.</li>
<li><b>Which links survive a real experiment?</b> Small random nudges on 200 copies of the machine.
{lad.edges.iloc[2]} links left, {pct(lad.precision.iloc[2])} real. Acoustic noise drops out: it only looked linked
because a hidden factor (material hardness) drives both.</li></ol>""")
    left, right = st.columns([3, 2])
    with right:
        mode = st.radio("Show", ["Proven causes", "Proven causes + every coincidence", "How the links changed over time"])
        reveal = st.toggle("Reveal the hidden factor", False)
        html(legend([("Proven by experiment", COOLANT, ""), ("Can't be tested (e.g. weather)", SIGNAL, "dash"),
                     ("Failed the experiment", FAULT, "dot"), ("New after panel removed", SHIFT, ""),
                     ("Coincidence only", QUIET, "")]))
    e = edges[~edges.self]
    if mode.startswith("Proven"):
        elist = []
        show_status = ["verified", "observational", "refuted"] + (["correlation only"] if "coincidence" in mode else [])
        for r in e[e.status.isin(show_status)].itertuples():
            st_ = dict(STYLE[r.status])
            if r.new_edge and r.status != "refuted":
                st_["color"] = SHIFT
            hover = (f"{NICE[r.source]} → {NICE[r.target]}<br>{r.status}<br>moves together: r={r.marginal_r:.2f}"
                     f"<br>after accounting for others: r={r.partial_r:.2f}<br>stable in {r.confidence:.0%} of resamples")
            elist.append(dict(source=r.source, target=r.target, hover=hover, **st_))
        if reveal:
            elist += [dict(source="H", target="acoustic_emission", color=QUIET, dash="dot", width=2),
                      dict(source="H", target="failure", color=QUIET, dash="dot", width=2)]
        left.plotly_chart(draw_graph(elist, reveal), use_container_width=True)
    else:
        roll = R["roll"]
        wins = sorted(roll.win_start.unique())
        w = right.select_slider("Window starting at minute", wins, value=wins[0])
        g = roll[(roll.win_start == w) & ~roll.self & roll.rung2]
        elist = [dict(source=r.source, target=r.target,
                      color=SHIFT if (r.source, r.target) == REGIME_EDGE else MUTED,
                      width=1 + 6 * abs(r.partial_r)) for r in g.itertuples()]
        left.plotly_chart(draw_graph(elist), use_container_width=True)
        for c in R["changes"]:
            right.markdown(note(f"New link found at minute {c['t_change']:,}",
                                f"{NICE[c['source']]} started driving {NICE[c['target']].lower()} right when the "
                                f"maintenance log says the enclosure panel came off. The twin only learns from "
                                f"data after this point.", "shift"), unsafe_allow_html=True)
    with st.expander("Show every link, with the numbers"):
        t = e[e.rung1 | e.rung2].copy()
        t["link"] = t.source.map(NICE) + " → " + t.target.map(NICE)
        t["step 1: moves together (r)"] = t.marginal_r.round(2)
        t["step 2: still holds (partial r)"] = np.where(t.rung2, t.partial_r.round(2).astype(str), "no, explained away")
        t["step 3: experiment"] = t.status.replace({"correlation only": "not tested"})
        t["stable in resamples"] = (t.confidence * 100).round(0).astype(int).astype(str) + "%"
        t = t.sort_values(["rung2", "status"], ascending=[False, False])
        st.dataframe(t[["link", "step 1: moves together (r)", "step 2: still holds (partial r)",
                        "step 3: experiment", "stable in resamples"]], hide_index=True)

# =================================================================== 3 TRY A FIX
with tabs[2]:
    html(note("Try a change before touching the machine",
              "Move a slider. The twin replays the next hour of this machine thousands of times with your change. "
              "Try damping vibration first, then raise coolant flow."))
    html(tip("Drag <i>Vibration damping</i> to −50%: nothing changes, because it's a symptom. Reset it, then drag <i>Coolant flow</i> to +75%: the risk drops. Turn on <i>Reveal what the real machine would do</i> to check."))
    c1, c2 = st.columns([2, 3])
    with c1:
        cool = st.slider("Coolant flow (%)", -20, 100, 0, 5)
        feed = st.slider("Feed rate (%)", -30, 20, 0, 5)
        vib = st.slider("Vibration damping (%)", -50, 0, 0, 5)
        ae = st.slider("Acoustic damping (%)", -50, 0, 0, 5)
        reveal_truth = st.toggle("Reveal what the real machine would do", False)
    iv = {k: v / 100 for k, v in {"coolant_flow": cool, "feed_rate": feed, "vibration": vib,
                                   "acoustic_emission": ae}.items() if v != 0}
    tw = twin.risk(start, iv)
    nv, nv0 = naive.risk(start, iv), naive.risk(start, {})
    with c2:
        items = [(pct(tw["mean"]), f"CausalTwin ({pts(tw['mean'] - base['mean']) or 'no change'})", COOLANT),
                 (pct(nv), f"Typical ML model ({pts(nv - nv0) or 'no change'})", MUTED)]
        if reveal_truth:
            tr, tr0 = true_risk(R["snapshot"], {k: ("pct", v) for k, v in iv.items()}), true_risk(R["snapshot"], {})
            items.append((pct(tr), f"Real machine ({pts(tr - tr0) or 'no change'})", INK))
        else:
            items.append(("?", "Real machine (hidden)", QUIET))
        html(stats(items))
        st.caption(f"Chance of failure in the next hour. CausalTwin's likely range: {pct(tw['lo'])} to {pct(tw['hi'])}.")
        traj0, traj1 = base["traj"], tw["traj"]
        f = make_subplots(rows=1, cols=2, subplot_titles=["Bearing temp, next 60 min (°C)", "Failure chance per minute"])
        f.add_trace(go.Scatter(y=traj0.bearing_temp, name="do nothing", line=dict(color=QUIET)), 1, 1)
        f.add_trace(go.Scatter(y=traj1.bearing_temp, name="with your change", line=dict(color=COOLANT, width=3)), 1, 1)
        f.add_trace(go.Scatter(y=traj0.hazard, showlegend=False, line=dict(color=QUIET)), 1, 2)
        f.add_trace(go.Scatter(y=traj1.hazard, showlegend=False, line=dict(color=COOLANT, width=3)), 1, 2)
        f.update_annotations(font=dict(size=12, color=MUTED))
        f.update_layout(height=320, legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(f, use_container_width=True)

# =================================================================== 4 WHAT TO DO
with tabs[3]:
    html(note(f"{'Raise' if lever_pct > 0 else 'Cut'} {LEVERS[lever]['label']} by {abs(lever_pct) * 100:.0f}%",
              f"Failure chance in the next hour drops from {pct(rec['base'])} to {pct(cr['mean'])} "
              f"(likely {pct(cr['lo'])} to {pct(cr['hi'])}). This is the smallest change that gets under the "
              f"{pct(rec['target'])} safety target.", "good"))
    html(tip("Scroll to <i>Need it safer?</i> and drag the target to 30%. One fix can't reach it, so the twin combines two."))
    G = nx.DiGraph()
    G.add_edges_from(zip(*edges[~edges.self & edges.status.isin(["verified", "observational"])][["source", "target"]].values.T))
    path = nx.shortest_path(G, lever, "failure")
    steps = []
    for a, b in zip(path[:-1], path[1:]):
        r = edges[(edges.source == a) & (edges.target == b)].iloc[0]
        if b == "failure":
            steps.append(f"<b>Hotter bearing, more failures.</b> Each extra 1 °C raises the odds of a trip by "
                         f"{(np.exp(r.coef) - 1) * 100:.0f}% (confirmed by experiment).")
        else:
            steps.append(f"<b>More {NICE[a].lower()}, cooler {NICE[b].lower().replace(' temp', '')}.</b> Each extra "
                         f"1 {UNITS[a]} changes {NICE[b].lower()} by {r.exp_effect:+.2f} {UNITS[b]} a minute later "
                         f"(randomized test on 200 machines).")
    st.markdown("### Why this works")
    html('<ol class="ct-steps">' + "".join(f"<li>{s}</li>" for s in steps) + "</ol>")
    st.markdown("### Why not the obvious fixes")
    ar = edges[(edges.source == "acoustic_emission") & (edges.target == "failure")].iloc[0]
    html(f"""<div class="ct-why">
<div style="--c:{SIGNAL}"><h5>Replacing the bearing / damping vibration</h5><p>Vibration rises <i>because</i> the
bearing is hot. Calm the vibration and the bearing is still overheating. Real effect on risk: 0 points.</p></div>
<div style="--c:{FAULT}"><h5>Damping acoustic noise</h5><p>Noise looked linked to failure even after step 2. But in the
experiment, changing it did nothing (p = {ar.exp_p:.2f}). A hidden factor, material hardness, drives both.</p></div>
</div>""")

    combo = R["combo"]
    if combo["best"] is not None:
        a, b = combo["levers"]
        st.markdown("### Need it safer? Combine two fixes")
        c1, c2 = st.columns([2, 3])
        with c1:
            tgt = st.slider("Target failure chance (%)", 20, 60, int(R["strict_target"] * 100), 1) / 100
            plan = pick_plan(combo["grid"], combo["levers"], tgt)
            pr = twin.risk(start, plan["iv"])
            parts = [f"{'raise' if v > 0 else 'cut'} {LEVERS[k]['label']} {abs(v) * 100:.0f}%" for k, v in plan["iv"].items()]
            what = " and ".join(parts).capitalize() or "Do nothing"
            if not plan["meets_target"]:
                html(note(f"{pct(tgt)} isn't reachable", f"Best possible: {what}, giving {pct(pr['mean'])}.", "bad"))
            elif plan["single_lever"]:
                html(note(what, f"One change is enough: {pct(rec['base'])} → {pct(pr['mean'])}.", "good"))
            else:
                html(note(what, f"{pct(rec['base'])} → {pct(pr['mean'])}. Neither change can reach "
                                f"{pct(tgt)} on its own.", "good"))
            if st.toggle("Check it on the real machine", False):
                real = true_risk(R["snapshot"], {k: ("pct", v) for k, v in plan["iv"].items()})
                st.markdown(f"Real machine: **{pct(real)}**, which {'meets' if real <= tgt else 'misses'} the target.")
            st.caption(f"The twin tried all {len(combo['grid'])} combinations of {LEVERS[a]['label']} and "
                       f"{LEVERS[b]['label']} and picked the cheapest. Cutting feed rate costs double "
                       f"because it slows production.")
        with c2:
            hm = combo["grid"].pivot(index=b, columns=a, values="risk")
            f = go.Figure(go.Heatmap(z=hm.values * 100, x=hm.columns * 100, y=hm.index * 100, zmin=20, zmax=90,
                                     colorscale=[[0, COOLANT], [0.45, "#E9EEE9"], [1, FAULT]],
                                     colorbar=dict(title=dict(text="risk %", font=dict(color=MUTED)), thickness=10),
                                     hovertemplate="coolant %{x:+.0f}%<br>feed %{y:+.0f}%<br>risk %{z:.0f}%<extra></extra>"))
            f.add_contour(z=hm.values * 100, x=hm.columns * 100, y=hm.index * 100, showscale=False,
                          contours=dict(start=tgt * 100, end=tgt * 100, coloring="none"),
                          line=dict(color=INK, width=2, dash="dash"), hoverinfo="skip")
            f.add_trace(go.Scatter(x=[plan[a] * 100], y=[plan[b] * 100], mode="markers", hoverinfo="skip",
                                   marker=dict(symbol="circle", size=16, color=SURFACE, line=dict(color=INK, width=3))))
            f.update_layout(height=340, showlegend=False, xaxis_title=f"{LEVERS[a]['label']} change (%)",
                            yaxis_title=f"{LEVERS[b]['label']} change (%)",
                            title="Failure chance for every combination (dashed line = your target)")
            st.plotly_chart(f, use_container_width=True)

    with st.expander("Every option, ranked"):
        t = rec["table"].copy()
        t["option"] = t.label
        t["change needed"] = t.needed_pct.map(lambda x: "can't reach target" if np.isnan(x) else f"{x * 100:+.0f}%")
        t["best possible"] = (t.best_risk * 100).round(0).astype(int).astype(str) + "%"
        t["biggest drop"] = (t.max_reduction * 100).round(1).astype(str) + " pts"
        st.dataframe(t[["option", "change needed", "best possible", "biggest drop", "cost"]], hide_index=True)
        f = go.Figure()
        colors = {"coolant_flow": COOLANT, "feed_rate": SHIFT, "vibration": SIGNAL, "acoustic_emission": FAULT}
        for var, sw in rec["sweeps"].items():
            f.add_trace(go.Scatter(x=sw.pct * 100, y=sw.risk * 100, name=LEVERS[var]["label"],
                                   line=dict(color=colors[var], width=3)))
        f.add_hline(y=rec["target"] * 100, line=dict(dash="dash", color=INK), annotation_text="target")
        f.update_layout(height=320, xaxis_title="change (%)", yaxis_title="failure chance (%)",
                        legend=dict(orientation="h", y=1.12))
        st.plotly_chart(f, use_container_width=True)

# =================================================================== 5 PROOF
with tabs[4]:
    html(note("We built the test machine, so we know the right answers",
              "Every claim on this site is checked against the hidden truth of the simulated machine."))
    html(tip("Compare the teal numbers (CausalTwin) with the grey or red ones (a typical ML model). Open <i>Every strategy, run on the real machine</i> to see what each fix really did."))
    lad, w, h, rb, d = R["ladder"], R["whatif"], R["heldout"], R["robustness"], R["decisions"]
    te = (w.twin_effect - w.truth_effect).abs().mean() * 100
    ne = (w.naive_effect - w.truth_effect).abs().mean() * 100
    auc = h["table"].set_index("model")["ROC-AUC"]
    dd = d.set_index("strategy")
    sym = [s for s in dd.index if s.startswith("Chase")][0]
    xl = w.intervention.replace({"acoustic_emission": "acoustic"}, regex=True).str.replace("_flow", "").str.replace("_rate", "")

    st.markdown("### 1. Does it find the real causes?")
    items = [(pct(lad.precision.iloc[i]), f"real links after step {i + 1}", c)
             for i, c in enumerate([QUIET, SIGNAL, COOLANT])]
    if rb is not None:
        items.append((pct(rb.f1.mean()), f"score on {len(rb)} machines it never saw (F1)", INK))
    html(stats(items))
    st.caption("All real links are found every time. On new machines one extra link usually slips through "
               "(ambient temp → acoustic noise): nobody can run an experiment on the weather.")

    st.markdown("### 2. Does it predict what a fix will do?")
    html(stats([(f"{te:.0f} pts", "CausalTwin's average error", COOLANT),
                (f"{ne:.0f} pts", "typical ML model's average error", FAULT)]))
    f = go.Figure()
    f.add_trace(go.Bar(x=xl, y=w.truth_effect * 100, name="real machine", marker_color=INK))
    f.add_trace(go.Bar(x=xl, y=w.twin_effect * 100, name="CausalTwin", marker_color=COOLANT))
    f.add_trace(go.Bar(x=xl, y=w.naive_effect * 100, name="typical ML model", marker_color=QUIET))
    f.update_layout(barmode="group", height=360, yaxis_title="change in failure chance (pts)",
                    legend=dict(orientation="h", y=1.12))
    st.plotly_chart(f, use_container_width=True)

    st.markdown("### 3. Does it predict failures on data it never saw?")
    html(stats([(f"{auc.iloc[0]:.2f}", "CausalTwin (ROC-AUC, 1.0 = perfect)", COOLANT),
                (f"{auc.iloc[1]:.2f}", "typical ML model", MUTED),
                (f"{h['test_rows']}", "unseen minutes tested", INK)]))
    st.caption(f"Trained only on minutes 0 to {h['train_rows']:,}, then tested on the minutes after. "
               f"Nothing from the test period was seen in training.")
    with st.expander("Full test results and confusion matrices"):
        show = h["table"][["model", "ROC-AUC", "PR-AUC", "Brier", "accuracy", "precision", "recall", "F1",
                           "TP", "FP", "FN", "TN"]].round(3)
        st.dataframe(show, hide_index=True)
        st.caption(f"{pct(h['base_rate'])} of test minutes are followed by a failure (the machine is mid heat-spike), "
                   f"so PR-AUC is high for everyone. Threshold 0.5. A time split is used because a random one "
                   f"would leak: neighbouring minutes are near-copies.")

    st.markdown("### 4. Does following it actually help?")
    html(stats([(f"{-dd.loc['CausalTwin', 'real_reduction'] * 100:.0f} pts", "real risk drop, CausalTwin's fix", COOLANT),
                (f"{abs(dd.loc[sym, 'real_reduction']) * 100:.0f} pts", "real risk drop, damping vibration", SIGNAL)]))
    with st.expander("Every strategy, run on the real machine"):
        t = d.copy()
        t["predicted"] = (t.predicted_risk * 100).round(0).astype(int).astype(str) + "%"
        t["real outcome"] = (t.real_risk * 100).round(0).astype(int).astype(str) + "%"
        t["real drop"] = (t.real_reduction * 100).round(0).astype(int).astype(str) + " pts"
        st.dataframe(t[["strategy", "action", "predicted", "real outcome", "real drop"]], hide_index=True)
    if rb is not None:
        with st.expander(f"Results on all {len(rb)} unseen machines"):
            rs = rb.assign(**{c: (rb[c] * 100).round(0).astype(int).astype(str) + "%"
                              for c in ["rung2_precision", "precision", "recall", "f1"]})
            st.dataframe(rs[["seed", "regime_found_at", "precision", "recall", "f1", "fake_edges"]], hide_index=True)
    st.caption(f"Full analysis took {R['runtime_s']:.0f} s. The machine has {len(TRUE_EDGES_AFTER)} real cause links.")
