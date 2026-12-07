"""SignalMind visual system.

Palette (named):  ink #0a1220 (page) · slate #111a2c (panels) · steel #1c2943 (borders/raised) ·
                  signal cyan #3dd6f5 (primary accent) · ultramarine #5b8def · violet #9d8cff (quiet secondaries) ·
                  amber #f2b84b (caution) · coral #ff6b6b (critical) · mint #4ade9f (healthy)
Type: native system stack (SF Pro on macOS) - no web fonts, so the UI works fully offline. Tabular figures for numbers.
Meaning over decoration: left rules encode evidence kind (cyan = supporting, amber = contradicting/caution); status dots encode
whether a real or fallback backend is in use; the faint 'signal trace' in the header echoes the product (flat noise → anomaly)."""
from __future__ import annotations

from string import Template
from urllib.parse import quote

NAVY, PANEL, RAISED, BORDER = "#0a1220", "#111a2c", "#16223a", "#1f2d49"
CYAN, BLUE, PURPLE = "#3dd6f5", "#5b8def", "#9d8cff"
AMBER, RED, GREEN = "#f2b84b", "#ff6b6b", "#4ade9f"
TEXT, MUTED, FAINT = "#e7edf7", "#8fa0bd", "#5d6f8f"
CLASS_COLOR = {"emerging_signal": RED, "statistical_anomaly": AMBER, "observed_trend": BLUE}
STRENGTH_COLOR = {"strong": GREEN, "moderate": AMBER, "weak": RED}
COLORWAY = [CYAN, BLUE, PURPLE, AMBER, GREEN, RED, "#f0a6ff", "#ff9f6b"]

_TRACE = ("<svg xmlns='http://www.w3.org/2000/svg' width='520' height='90' viewBox='0 0 520 90' fill='none'>"
          "<defs><linearGradient id='g' x1='0' x2='1'><stop offset='0' stop-color='#5b8def' stop-opacity='0'/>"
          "<stop offset='.55' stop-color='#5b8def' stop-opacity='.7'/><stop offset='1' stop-color='#3dd6f5'/></linearGradient></defs>"
          "<path d='M0 58 L24 54 L48 60 L72 52 L96 57 L120 55 L144 61 L168 53 L192 56 L216 52 L240 58 L264 50 L288 47 L312 40 "
          "L336 42 L360 30 L384 33 L408 18 L432 22 L456 9 L480 12 L504 5' stroke='url(#g)' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'/>"
          "<circle cx='504' cy='5' r='3.4' fill='#3dd6f5'/></svg>")

CSS_TEMPLATE = Template("""
<style>
:root { --ink:$ink; --panel:$panel; --raised:$raised; --border:$border; --cyan:$cyan; --blue:$blue; --violet:$violet;
        --amber:$amber; --coral:$coral; --mint:$mint; --text:$text; --muted:$muted; --faint:$faint; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--ink); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
  font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1280px; }
h1, h2, h3, h4 { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Inter, sans-serif; letter-spacing: -0.015em; color: var(--text); }
h2 { font-size: 1.55rem; font-weight: 650; margin-top: .4rem; }
h3 { font-size: 1.15rem; font-weight: 620; }
h4, h5 { font-weight: 600; color: var(--text); }
p, li, label, .stMarkdown { line-height: 1.55; }
a { color: var(--cyan); }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--muted); }
hr { border-color: var(--border); }

/* ---------- header ---------- */
.sm-hero { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; flex-wrap:wrap; padding: 4px 0 18px 0; margin-bottom: 18px;
  border-bottom: 1px solid var(--border);
  background: url("data:image/svg+xml,$trace") no-repeat right bottom / 520px 90px; }
.sm-hero .t { font-size: 1.7rem; font-weight: 800; letter-spacing: .07em; color: var(--text); line-height: 1.1; }
.sm-hero .t b { color: var(--cyan); font-weight: 800; }
.sm-hero .s { color: var(--muted); font-size: .95rem; margin-top: 4px; }
.sm-pills { display:flex; gap:8px; flex-wrap:wrap; margin-top: 12px; }
.sm-pill { display:inline-flex; align-items:center; gap:7px; padding: 3px 11px 3px 9px; border-radius: 999px; font-size:.78rem; color: var(--muted);
  background: var(--panel); border: 1px solid var(--border); }
.sm-dot { width:7px; height:7px; border-radius:50%; background: var(--faint); display:inline-block; }
.sm-dot.ok { background: var(--mint); box-shadow: 0 0 0 3px rgba(74,222,159,.14); }
.sm-dot.warn { background: var(--amber); box-shadow: 0 0 0 3px rgba(242,184,75,.14); }
.sm-dot.off { background: var(--faint); }

/* ---------- metric strip (one panel, not many identical cards) ---------- */
.sm-strip { display:flex; flex-wrap:wrap; background: var(--panel); border: 1px solid var(--border); border-radius: 14px; overflow:hidden; margin: 6px 0 18px 0; }
.sm-k { flex: 1 1 130px; padding: 14px 18px; border-right: 1px solid var(--border); border-bottom: 1px solid var(--border); margin: 0 -1px -1px 0; min-width: 120px; }
.sm-k .v { font-size: 1.65rem; font-weight: 650; letter-spacing: -0.02em; color: var(--text); line-height: 1.15; }
.sm-k .l { font-size: .82rem; color: var(--muted); margin-top: 2px; }
.sm-k.hot .v { color: var(--cyan); }

/* ---------- panels, evidence, notes ---------- */
.sm-card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; line-height: 1.6; }
.sm-ev { border-left: 3px solid var(--cyan); padding: 8px 14px; margin: 8px 0; background: rgba(61,214,245,.045); border-radius: 0 10px 10px 0; font-size: .92rem; }
.sm-ev small { color: var(--muted); }
.sm-warn { border-left: 3px solid var(--amber); padding: 9px 14px; margin: 8px 0; background: rgba(242,184,75,.07); border-radius: 0 10px 10px 0; font-size: .92rem; }
.sm-warn small { color: var(--muted); }
.sm-note { border: 1px dashed var(--border); padding: 10px 14px; border-radius: 10px; color: var(--muted); font-size: .9rem; }
.sm-badge { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .74rem; font-weight: 600; margin: 0 6px 4px 0; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #0d1626; border-right: 1px solid var(--border); }
[data-testid="stSidebarNav"] a { border-radius: 8px; padding: 6px 10px; color: var(--muted); }
[data-testid="stSidebarNav"] a:hover { background: var(--panel); color: var(--text); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(61,214,245,.10); color: var(--cyan); font-weight: 600; }
.sm-side-h { font-size:.8rem; color: var(--muted); margin: 6px 0 8px 0; font-weight: 600; }
.sm-side-row { display:flex; align-items:center; gap:9px; font-size:.82rem; color: var(--muted); margin: 5px 0; }
.sm-side-row b { color: var(--text); font-weight: 500; }

/* ---------- controls ---------- */
.stButton > button, .stDownloadButton > button { border-radius: 8px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-weight: 560; transition: border-color .15s, background .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--cyan); color: var(--cyan); background: var(--raised); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] { background: var(--cyan); color: #04202a; border-color: var(--cyan); font-weight: 650; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover { background: #7be4f9; color: #04202a; }
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible { outline: 2px solid var(--cyan) !important; outline-offset: 2px; }
[data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-baseweb="textarea"] { background: #0c1424 !important; border-color: var(--border) !important; border-radius: 8px !important; }
[data-baseweb="input"] > div:focus-within, [data-baseweb="select"] > div:focus-within { border-color: var(--cyan) !important; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
.stTabs button[data-baseweb="tab"] { color: var(--muted); padding: 8px 14px; border-radius: 8px 8px 0 0; }
.stTabs button[data-baseweb="tab"][aria-selected="true"] { color: var(--cyan); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--cyan); height: 2px; }
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 12px; background: var(--panel); }
[data-testid="stExpander"] summary { font-weight: 560; }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
[data-testid="stProgress"] > div > div > div { background: linear-gradient(90deg, var(--blue), var(--cyan)); }
[data-testid="stAlert"] { border-radius: 10px; }
::selection { background: rgba(61,214,245,.28); }
@media (max-width: 720px) { .sm-hero { background-size: 320px 56px; } .sm-hero .t { font-size: 1.35rem; } .block-container { padding-left: 1rem; padding-right: 1rem; } }
</style>
""")

CSS = CSS_TEMPLATE.safe_substitute(ink=NAVY, panel=PANEL, raised=RAISED, border=BORDER, cyan=CYAN, blue=BLUE, violet=PURPLE,
                                   amber=AMBER, coral=RED, mint=GREEN, text=TEXT, muted=MUTED, faint=FAINT, trace=quote(_TRACE, safe="/:=,;"))


def plotly_layout(fig, height: int = 340, title: str | None = None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      title=dict(text=title, x=0.0, xanchor="left", font=dict(size=14, color=TEXT)) if title else None,
                      margin=dict(l=8, r=8, t=44 if title else 10, b=8), font=dict(color=MUTED, size=12), colorway=COLORWAY,
                      legend=dict(font=dict(color=MUTED), bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=CYAN, font=dict(color=TEXT)))
    fig.update_xaxes(gridcolor="#18243c", linecolor=BORDER, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#18243c", linecolor=BORDER, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def badge(text: str, color: str) -> str:
    return f'<span class="sm-badge" style="background:{color}1f;color:{color};border:1px solid {color}4d">{text}</span>'


def pill(label: str, level: str = "off") -> str:
    return f'<span class="sm-pill"><span class="sm-dot {level}"></span>{label}</span>'


def show_fig(st, fig, key: str | None = None):
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(st, df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpis(st, items: list[tuple[str, object]], highlight: tuple[str, ...] = ()):
    """One continuous metric strip. HTML is emitted on a single line (blank lines/indentation would break Markdown parsing)."""
    cells = "".join(f'<div class="sm-k{" hot" if label in highlight else ""}"><div class="v">{value}</div><div class="l">{label}</div></div>' for label, value in items)
    st.markdown(f'<div class="sm-strip">{cells}</div>', unsafe_allow_html=True)
