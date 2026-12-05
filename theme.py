"""Visual system for the dashboard (see DESIGN.md). Colour = causal status."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio

PAPER, SURFACE, INK, MUTED, LINE = "#F2F4F1", "#FFFFFF", "#17231F", "#5F6B66", "#DCE1DC"
COOLANT, SIGNAL, FAULT, SHIFT, QUIET = "#0E6F66", "#B87D0A", "#C4352B", "#3454C4", "#A7AFAA"
DISPLAY = "'Archivo', 'Arial Narrow', sans-serif"
BODY = "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,500..800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, [data-testid="stAppViewContainer"], .stMarkdown, p, li, label, input, button, textarea {{
  font-family: {BODY};
}}
[data-testid="stAppViewContainer"] {{ background: {PAPER}; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
.block-container {{ max-width: 1240px; padding: 2.2rem 2.5rem 4rem; }}
p, li {{ line-height: 1.55; }}
h1, h2, h3, h4 {{ font-family: {DISPLAY}; font-stretch: 112%; color: {INK}; letter-spacing: -0.01em; }}
h3 {{ font-size: 1.35rem; font-weight: 700; margin: 1.6rem 0 .4rem; }}
h4 {{ font-size: 1.05rem; font-weight: 700; margin: 1.2rem 0 .3rem; }}
.stCaption, [data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
[data-testid="stMarkdownContainer"] h3 {{ font-family:{DISPLAY}; font-stretch:112%; font-size:1.4rem; font-weight:700;
  padding:1.4rem 0 .3rem; }}
[data-testid="stCaptionContainer"] p {{ color:{MUTED}; font-size:.88rem; max-width:62rem; }}
*:focus-visible {{ outline: 2px solid {COOLANT} !important; outline-offset: 2px; }}

/* ---------- top bar + hero */
.ct-top {{ display:flex; justify-content:space-between; align-items:baseline; padding-bottom:.9rem;
          border-bottom:1px solid {LINE}; margin-bottom:2rem; }}
.ct-mark {{ font-family:{DISPLAY}; font-stretch:125%; font-weight:800; font-size:1.15rem; color:{INK}; }}
.ct-mark span {{ display:inline-block; width:.62em; height:.62em; border-radius:50%; background:{COOLANT};
                margin-right:.45em; transform: translateY(-.05em); }}
.ct-where {{ color:{MUTED}; font-size:.9rem; font-variant-numeric: tabular-nums; }}
.ct-hero {{ display:grid; grid-template-columns: 7fr 5fr; gap:3rem; align-items:end; margin-bottom:2.2rem; }}
.ct-kicker {{ color:{FAULT}; font-weight:600; font-size:.95rem; margin-bottom:.6rem; }}
.ct-h1 {{ font-family:{DISPLAY}; font-stretch:118%; font-weight:800; font-size:clamp(2.2rem, 4.6vw, 3.6rem);
          line-height:1.02; letter-spacing:-0.025em; color:{INK}; margin:0 0 1rem; }}
.ct-lede {{ color:{MUTED}; font-size:1.02rem; max-width:34rem; margin:0 0 1.5rem; }}
.ct-chain {{ display:flex; align-items:stretch; gap:0; flex-wrap:nowrap; max-width:36rem; }}
.ct-node {{ border:1.5px solid {INK}; border-radius:10px; padding:.55rem .75rem; background:{SURFACE}; flex:1 1 0; min-width:0; }}
.ct-node b {{ display:block; font-size:.78rem; font-weight:500; color:{MUTED}; }}
.ct-node i {{ font-style:normal; font-family:{DISPLAY}; font-stretch:112%; font-weight:700; font-size:1.25rem;
             font-variant-numeric: tabular-nums; }}
.ct-node.cause {{ border-color:{COOLANT}; }} .ct-node.cause i {{ color:{COOLANT}; }}
.ct-node.fail {{ background:{FAULT}; border-color:{FAULT}; }} .ct-node.fail b, .ct-node.fail i {{ color:#fff; }}
.ct-arrow {{ flex:0 0 auto; align-self:center; width:1.8rem; height:2px; background:{INK}; position:relative; margin:0 .15rem; }}
.ct-arrow::after {{ content:""; position:absolute; right:-1px; top:-4px; border-left:8px solid {INK};
                   border-top:5px solid transparent; border-bottom:5px solid transparent; }}
.ct-aside {{ margin-top:.8rem; font-size:.9rem; color:{MUTED}; }}
.ct-aside s {{ color:{SIGNAL}; text-decoration-thickness:1.5px; }}
.ct-act {{ background:{COOLANT}; color:#fff; border-radius:18px; padding:1.5rem 1.6rem 1.3rem; }}
.ct-act .lbl {{ font-size:.85rem; opacity:.85; }}
.ct-act .what {{ font-family:{DISPLAY}; font-stretch:115%; font-weight:800; font-size:1.7rem; line-height:1.1; margin:.25rem 0 1rem; }}
.ct-act .risk {{ display:flex; align-items:baseline; gap:.6rem; font-family:{DISPLAY}; font-stretch:112%;
                font-weight:700; font-variant-numeric: tabular-nums; }}
.ct-act .risk .from {{ font-size:1.5rem; opacity:.7; text-decoration: line-through; text-decoration-thickness:2px; }}
.ct-act .risk .to {{ font-size:3rem; line-height:1; }}
.ct-act .note {{ font-size:.85rem; opacity:.85; margin-top:.6rem; border-top:1px solid rgba(255,255,255,.25); padding-top:.6rem; }}

/* ---------- tabs as a numbered walk-through */
[data-baseweb="tab-list"] {{ gap: .35rem; border-bottom: 1px solid {LINE}; }}
button[data-baseweb="tab"] {{ background:transparent; padding:.65rem .95rem .7rem; border-radius:8px 8px 0 0; }}
button[data-baseweb="tab"] p {{ font-size:.95rem; font-weight:500; color:{MUTED}; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color:{INK}; font-weight:600; }}
button[data-baseweb="tab"]:hover p {{ color:{INK}; }}
[data-baseweb="tab-highlight"] {{ background:{INK}; height:2px; }}
[data-baseweb="tab-border"] {{ display:none; }}
[data-baseweb="tab-panel"] {{ padding-top: 1.4rem; }}

/* ---------- sensor strip */
.ct-strip {{ display:grid; grid-template-columns: repeat(6, 1fr); border-top:1px solid {LINE};
            border-bottom:1px solid {LINE}; margin: .4rem 0 1.4rem; }}
.ct-strip > div {{ padding:.8rem .9rem; border-left:1px solid {LINE}; }}
.ct-strip > div:first-child {{ border-left:0; padding-left:0; }}
.ct-strip b {{ display:block; font-size:.8rem; font-weight:500; color:{MUTED}; }}
.ct-strip i {{ font-style:normal; font-family:{DISPLAY}; font-stretch:112%; font-weight:700; font-size:1.55rem;
              font-variant-numeric: tabular-nums; color:{INK}; }}
.ct-strip i small {{ font-family:{BODY}; font-size:.8rem; font-weight:500; color:{MUTED}; margin-left:.2rem; }}
.ct-strip em {{ display:block; font-style:normal; font-size:.8rem; font-variant-numeric: tabular-nums; }}
.ct-strip .is-cause {{ box-shadow: inset 0 3px 0 {COOLANT}; }}
.ct-strip .is-symptom {{ box-shadow: inset 0 3px 0 {SIGNAL}; }}

/* ---------- callouts (replace st.error / st.success) */
.ct-note {{ border-left:3px solid {INK}; padding:.15rem 0 .15rem 1rem; margin:.6rem 0 1.2rem; max-width:62rem; }}
.ct-note .t {{ font-family:{DISPLAY}; font-stretch:112%; font-weight:700; font-size:1.15rem; color:{INK}; }}
.ct-note .b {{ color:{MUTED}; margin-top:.15rem; }}
.ct-note.good {{ border-color:{COOLANT}; }} .ct-note.good .t {{ color:{COOLANT}; }}
.ct-note.warn {{ border-color:{SIGNAL}; }} .ct-note.bad {{ border-color:{FAULT}; }}
.ct-note.shift {{ border-color:{SHIFT}; }}

/* ---------- legend chips, numbered steps, big stats */
.ct-legend {{ display:flex; flex-wrap:wrap; gap:.4rem 1.1rem; font-size:.85rem; color:{MUTED}; margin:.3rem 0 1rem; }}
.ct-legend span::before {{ content:""; display:inline-block; width:1.4rem; height:0; border-top:3px solid var(--c);
                          margin-right:.45rem; vertical-align:middle; }}
.ct-legend span.dash::before {{ border-top-style:dashed; }} .ct-legend span.dot::before {{ border-top-style:dotted; }}
.ct-steps {{ list-style:none; padding:0; margin:.4rem 0 1rem; counter-reset:s; }}
.ct-steps li {{ counter-increment:s; position:relative; padding:.2rem 0 .9rem 2.6rem; max-width:44rem; }}
.ct-steps li::before {{ content:counter(s); position:absolute; left:0; top:.1rem; width:1.75rem; height:1.75rem;
                       border-radius:50%; background:{COOLANT}; color:#fff; font-weight:600; font-size:.85rem;
                       display:flex; align-items:center; justify-content:center; }}
.ct-steps li:not(:last-child)::after {{ content:""; position:absolute; left:.85rem; top:2.05rem; bottom:.1rem;
                                        width:1.5px; background:{LINE}; }}
.ct-steps b {{ color:{INK}; }}
.ct-why {{ display:grid; grid-template-columns:1fr 1fr; gap:2rem; margin:.4rem 0 1rem; }}
.ct-why > div {{ border-top:3px solid var(--c); padding-top:.7rem; }}
.ct-why h5 {{ font-family:{DISPLAY}; font-stretch:112%; font-size:1.05rem; margin:0 0 .3rem; color:{INK}; }}
.ct-why p {{ color:{MUTED}; font-size:.93rem; margin:0; }}
.ct-stats {{ display:flex; flex-wrap:wrap; gap:0; margin:.3rem 0 1rem; border-top:1px solid {LINE}; }}
.ct-stats > div {{ padding:.8rem 1.6rem .4rem 0; margin-right:1.6rem; }}
.ct-stats i {{ display:block; font-style:normal; font-family:{DISPLAY}; font-stretch:112%; font-weight:800;
              font-size:2rem; font-variant-numeric: tabular-nums; color:var(--c, {INK}); line-height:1.1; }}
.ct-stats b {{ font-size:.85rem; font-weight:500; color:{MUTED}; }}

/* ---------- simulated-data banner */
.ct-demo {{ display:grid; grid-template-columns: 1.2fr 1fr; gap:2rem; background:{INK}; color:#E8EDE9;
           border-radius:14px; padding:1.1rem 1.4rem; margin:-1rem 0 2rem; }}
.ct-demo .pill {{ display:inline-block; background:#E8EDE9; color:{INK}; font-weight:600; font-size:.78rem;
                 border-radius:99px; padding:.12rem .6rem; margin-bottom:.45rem; }}
.ct-demo q {{ display:block; font-family:{DISPLAY}; font-stretch:110%; font-weight:600; font-size:1.08rem;
             line-height:1.35; color:#fff; quotes:none; }}
.ct-demo h6 {{ font-family:{DISPLAY}; font-stretch:110%; font-size:.98rem; color:#fff; margin:0 0 .35rem; padding:0; }}
.ct-demo ul {{ margin:0; padding-left:1.1rem; font-size:.88rem; }}
.ct-demo li {{ margin:.1rem 0; color:#C9D2CC; }}
.ct-demo li b {{ color:#fff; font-weight:600; }}
@media (max-width: 900px) {{ .ct-demo {{ grid-template-columns:1fr; gap:1rem; }} }}

/* ---------- live bar */
.ct-live {{ display:flex; align-items:center; gap:.6rem; font-size:.9rem; color:{MUTED}; padding-top:.45rem; }}
.ct-live .dot {{ width:.6rem; height:.6rem; border-radius:50%; background:{QUIET}; flex:0 0 auto; }}
.ct-live.on .dot {{ background:{FAULT}; box-shadow:0 0 0 0 rgba(196,53,43,.6); animation: ct-pulse 1.6s infinite; }}
.ct-live b {{ color:{INK}; font-variant-numeric: tabular-nums; }}
@keyframes ct-pulse {{ 0% {{ box-shadow:0 0 0 0 rgba(196,53,43,.55); }} 100% {{ box-shadow:0 0 0 .6rem rgba(196,53,43,0); }} }}
@media (prefers-reduced-motion: reduce) {{ .ct-live.on .dot {{ animation:none; }} }}
.ct-act.running {{ background: linear-gradient(140deg, rgba(23,35,31,.9), rgba(14,111,102,.88)); }}

/* ---------- guide + tips */
.ct-try {{ display:flex; gap:.6rem; align-items:baseline; background:{SURFACE}; border:1px solid {LINE};
          border-radius:10px; padding:.55rem .9rem; margin:0 0 1.2rem; font-size:.92rem; color:{INK}; max-width:62rem; }}
.ct-try b {{ color:{COOLANT}; white-space:nowrap; }}
.ct-guide {{ display:grid; grid-template-columns: 3fr 2fr; gap:2.5rem; padding:.4rem .2rem .2rem; }}
.ct-guide h5 {{ font-family:{DISPLAY}; font-stretch:112%; font-size:1.05rem; margin:0 0 .5rem; color:{INK}; }}
.ct-guide dl {{ margin:0; }}
.ct-guide dt {{ font-weight:600; color:{INK}; margin-top:.6rem; }}
.ct-guide dd {{ margin:0; color:{MUTED}; font-size:.92rem; }}
@media (max-width: 900px) {{ .ct-guide {{ grid-template-columns:1fr; gap:1rem; }} }}

/* ---------- streamlit widgets */
[data-testid="stMetric"] {{ background:transparent; }}
[data-testid="stMetricValue"] {{ font-family:{DISPLAY}; font-stretch:112%; font-weight:700; color:{INK}; }}
[data-testid="stMetricLabel"] p {{ color:{MUTED}; font-size:.85rem; }}
[data-testid="stExpander"] details {{ border:1px solid {LINE}; border-radius:10px; background:{SURFACE}; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:10px; overflow:hidden; }}
[data-testid="stPlotlyChart"] {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:14px; padding:.4rem .6rem; }}

@media (max-width: 900px) {{
  .block-container {{ padding: 1.2rem 1rem 3rem; }}
  .ct-hero {{ grid-template-columns: 1fr; gap:1.5rem; }}
  .ct-strip {{ grid-template-columns: repeat(2, 1fr); }}
  .ct-strip > div {{ border-left:0; padding-left:0; border-top:1px solid {LINE}; }}
  .ct-why {{ grid-template-columns:1fr; }}
  .ct-arrow {{ width:1.2rem; }}
}}

/* ================= glass layer + hover pop ================= */
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(38rem 28rem at 8% 6%, rgba(14,111,102,.20), transparent 70%),
    radial-gradient(34rem 26rem at 92% 18%, rgba(52,84,196,.16), transparent 70%),
    radial-gradient(30rem 24rem at 70% 78%, rgba(184,125,10,.14), transparent 70%),
    radial-gradient(36rem 30rem at 12% 88%, rgba(196,53,43,.10), transparent 70%),
    {PAPER};
  background-attachment: fixed;
}}
.ct-node, .ct-strip > div, .ct-try, .ct-why > div, .ct-stats > div, .ct-guide > div,
[data-testid="stPlotlyChart"], [data-testid="stExpander"] details, [data-testid="stDataFrame"] {{
  background: rgba(255,255,255,.55) !important;
  backdrop-filter: blur(14px) saturate(150%); -webkit-backdrop-filter: blur(14px) saturate(150%);
  border: 1px solid rgba(255,255,255,.75) !important;
  box-shadow: 0 1px 0 rgba(255,255,255,.6) inset, 0 6px 24px -12px rgba(23,35,31,.22);
  border-radius: 14px;
  transition: transform .22s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease, background .22s ease;
}}
.ct-strip {{ gap:.7rem; border:0; }}
.ct-strip > div, .ct-strip > div:first-child {{ padding:.8rem .95rem; }}
.ct-strip .is-cause {{ box-shadow: inset 0 3px 0 {COOLANT}, 0 6px 24px -12px rgba(23,35,31,.22); }}
.ct-strip .is-symptom {{ box-shadow: inset 0 3px 0 {SIGNAL}, 0 6px 24px -12px rgba(23,35,31,.22); }}
.ct-stats {{ gap:.7rem; border:0; }}
.ct-stats > div {{ margin:0; padding:.8rem 1.2rem .7rem; }}
.ct-why > div {{ padding:.9rem 1.1rem 1rem; border-top:3px solid var(--c) !important; }}
.ct-guide > div {{ padding:1rem 1.2rem; }}
.ct-guide {{ gap:1rem; }}
.ct-node {{ border:1.5px solid rgba(23,35,31,.6) !important; }}
.ct-node.cause {{ border:1.5px solid {COOLANT} !important; }}
.ct-node.fail {{ background: rgba(196,53,43,.88) !important; border-color: rgba(255,255,255,.5) !important; }}
.ct-act {{ background: linear-gradient(140deg, rgba(14,111,102,.92), rgba(9,84,78,.86));
          backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
          border:1px solid rgba(255,255,255,.28); box-shadow: 0 18px 40px -18px rgba(14,111,102,.65);
          transition: transform .22s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease; }}
.ct-demo {{ background: rgba(23,35,31,.80); backdrop-filter: blur(16px) saturate(140%);
           -webkit-backdrop-filter: blur(16px) saturate(140%); border:1px solid rgba(255,255,255,.14);
           box-shadow: 0 18px 40px -20px rgba(23,35,31,.6);
           transition: transform .3s cubic-bezier(.2,.8,.2,1), box-shadow .22s ease; }}
[data-baseweb="tab-list"] {{ background: rgba(255,255,255,.45); backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px); border:1px solid rgba(255,255,255,.7); border-radius:12px; padding:.25rem; }}
button[data-baseweb="tab"] {{ border-radius:9px; }}
button[data-baseweb="tab"][aria-selected="true"] {{ background: rgba(255,255,255,.85); }}
[data-baseweb="tab-highlight"] {{ display:none; }}

/* hover: the box under the pointer pops forward */
.ct-node:hover, .ct-strip > div:hover, .ct-try:hover, .ct-why > div:hover, .ct-stats > div:hover {{
  transform: translateY(-3px) scale(1.04); background: rgba(255,255,255,.78) !important;
  box-shadow: 0 14px 34px -14px rgba(23,35,31,.35); z-index:2; position:relative;
}}
.ct-node.fail:hover {{ background: rgba(196,53,43,.95) !important; }}
.ct-guide > div:hover, [data-testid="stExpander"] details:hover, [data-testid="stDataFrame"]:hover {{
  transform: translateY(-2px); box-shadow: 0 14px 34px -16px rgba(23,35,31,.32);
}}
[data-testid="stPlotlyChart"]:hover {{ transform: translateY(-3px) scale(1.012);
  box-shadow: 0 18px 40px -18px rgba(23,35,31,.35); }}
.ct-act:hover {{ transform: translateY(-4px) scale(1.025); box-shadow: 0 26px 50px -20px rgba(14,111,102,.75); }}
.ct-demo:hover {{ transform: translateY(-8px) scale(1.045); z-index:3; position:relative;
  box-shadow: 0 34px 70px -24px rgba(23,35,31,.7), 0 0 0 1px rgba(255,255,255,.22) inset; }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ transition:none !important; }}
  .ct-node:hover, .ct-strip > div:hover, .ct-try:hover, .ct-why > div:hover, .ct-stats > div:hover,
  .ct-act:hover, .ct-demo:hover, [data-testid="stPlotlyChart"]:hover, .ct-guide > div:hover,
  [data-testid="stExpander"] details:hover, [data-testid="stDataFrame"]:hover {{ transform:none; }}
}}
</style>
"""


def _template():
    t = go.layout.Template()
    axis = dict(gridcolor="#E7EBE6", linecolor=LINE, zeroline=False, tickcolor=LINE,
                tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=MUTED, size=12)))
    t.layout = go.Layout(
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", color=INK, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[COOLANT, FAULT, SIGNAL, SHIFT, INK, QUIET],
        xaxis=axis, yaxis=axis,
        title=dict(font=dict(family="Archivo, sans-serif", size=14, color=INK), x=0, xanchor="left"),
        legend=dict(font=dict(color=MUTED, size=12), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(color=INK, family="IBM Plex Sans")),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    t.data.scatter = [go.Scatter(line=dict(width=2))]
    return t


pio.templates["causaltwin"] = _template()
pio.templates.default = "causaltwin"


def esc(s) -> str:
    return html.escape(str(s))


def note(title: str, body: str = "", kind: str = "") -> str:
    """kind: good | warn | bad | shift. title/body may contain trusted inline HTML."""
    b = f'<div class="b">{body}</div>' if body else ""
    return f'<div class="ct-note {kind}"><div class="t">{title}</div>{b}</div>'


def legend(items) -> str:
    """items: (label, colour, style) with style in '', 'dash', 'dot'."""
    return '<div class="ct-legend">' + "".join(
        f'<span class="{s}" style="--c:{c}">{esc(l)}</span>' for l, c, s in items) + "</div>"


def stats(items) -> str:
    """items: (value, label, colour or None)."""
    return '<div class="ct-stats">' + "".join(
        f'<div style="--c:{c or INK}"><i>{esc(v)}</i><b>{esc(l)}</b></div>' for v, l, c in items) + "</div>"


def tip(text: str) -> str:
    """A 'Try this' hint at the top of a tab. text may contain trusted inline HTML."""
    return f'<div class="ct-try"><b>Try this</b><span>{text}</span></div>'
