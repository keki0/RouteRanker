"""Shared look-and-feel and small helpers for the RouteRanker dashboard."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from routeranker.config import ACTION_COLORS, CLASS_COLORS

INK, PAPER, MUTED, LINE = "#12263A", "#EDF1F5", "#5B6B7C", "#D5DCE4"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=Source+Sans+3:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');
:root{--ink:#12263A;--paper:#EDF1F5;--line:#D5DCE4;--muted:#5B6B7C;--over:#D7263D;--bal:#1B998B;--under:#E8A200;--sig:#1F5FBF;}
.stApp{background:var(--paper);}
html,body,.stApp,.stMarkdown,p,label,li,td,th,input,textarea{font-family:'Source Sans 3',system-ui,sans-serif;}
h1,h2,h3,h4,h5{font-family:'IBM Plex Sans Condensed','Source Sans 3',sans-serif !important;color:var(--ink);letter-spacing:-.01em;}
.block-container{padding-top:1.4rem;padding-bottom:3rem;max-width:1320px;}
#MainMenu,footer{visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}

/* sidebar */
section[data-testid="stSidebar"]{background:var(--ink);border-right:0;}
section[data-testid="stSidebar"] *{color:#DCE6F0;}
section[data-testid="stSidebar"] h1,section[data-testid="stSidebar"] h2,section[data-testid="stSidebar"] h3{color:#fff !important;}
section[data-testid="stSidebar"] div[role="radiogroup"] label{padding:7px 10px;border-radius:4px;margin-bottom:2px;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.07);}
section[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.14);}
.brand{font-family:'IBM Plex Sans Condensed',sans-serif;font-weight:700;font-size:1.5rem;color:#fff;line-height:1;}
.brand small{display:block;font-family:'Source Sans 3',sans-serif;font-weight:400;font-size:.8rem;color:#9FB3C8;margin-top:4px;}

/* route-board hero */
.board{background:var(--ink);border-radius:6px;padding:24px 28px 30px;display:flex;justify-content:space-between;align-items:center;gap:28px;position:relative;overflow:hidden;margin-bottom:18px;}
.board::after{content:"";position:absolute;left:0;right:0;bottom:0;height:6px;background:repeating-linear-gradient(135deg,#E8A200 0 14px,#12263A 14px 28px);}
.board h1{color:#fff !important;font-size:2.3rem;margin:0 0 6px 0;padding:0;}
.board p{color:#B9C8D8;margin:0;max-width:560px;font-size:1.02rem;line-height:1.45;}
.led{font-family:'Share Tech Mono',monospace;background:#070F18;color:#FFB400;border:2px solid #2A3E54;border-radius:4px;padding:14px 18px;min-width:290px;font-size:1.12rem;line-height:1.7;letter-spacing:.04em;text-shadow:0 0 6px rgba(255,180,0,.55);}
.led .dim{color:#8A6A12;text-shadow:none;}
@media (max-width:900px){.board{flex-direction:column;align-items:flex-start;}.led{min-width:0;width:100%;}}

/* KPI panels - the left bar encodes meaning */
.kpi{background:#fff;border:1px solid var(--line);border-left:6px solid var(--accent,#1F5FBF);border-radius:4px;padding:12px 16px 12px;height:100%;}
.kpi .l{color:var(--muted);font-size:.92rem;font-weight:500;}
.kpi .v{font-family:'IBM Plex Sans Condensed',sans-serif;font-size:2.05rem;font-weight:700;color:var(--ink);line-height:1.15;}
.kpi .n{font-size:.84rem;color:var(--muted);margin-top:2px;}
.kpi .up{color:#1B7F5F;font-weight:600}.kpi .down{color:#B42318;font-weight:600}

.ptitle{font-family:'IBM Plex Sans Condensed',sans-serif;font-weight:600;font-size:1.25rem;color:var(--ink);margin:.4rem 0 0;}
.psub{color:var(--muted);font-size:.95rem;margin:0 0 .5rem;max-width:80ch;}
.note{background:#fff;border:1px solid var(--line);border-left:4px solid var(--sig);border-radius:4px;padding:10px 14px;font-size:.93rem;color:#2A3E54;margin:.4rem 0 1rem;}
.note.warn{border-left-color:var(--under);}
.chip{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.8rem;font-weight:600;color:#fff;}
.flow{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;margin:.5rem 0 1rem;}
.flow .st{background:#fff;border:1px solid var(--line);border-top:4px solid var(--sig);border-radius:4px;padding:10px 12px;flex:1 1 150px;min-width:150px;}
.flow .st b{font-family:'IBM Plex Sans Condensed',sans-serif;color:var(--ink);display:block;margin-bottom:3px;}
.flow .st span{font-size:.85rem;color:var(--muted);}
button:focus-visible,a:focus-visible,[role="radio"]:focus-visible{outline:3px solid #1F5FBF !important;outline-offset:2px;}
@media (prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important;}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, text: str, led_lines: list[str]):
    led = "<br>".join(led_lines)
    st.markdown(f'<div class="board"><div><h1>{title}</h1><p>{text}</p></div><div class="led">{led}</div></div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", accent: str = "#1F5FBF"):
    st.markdown(f'<div class="kpi" style="--accent:{accent}"><div class="l">{label}</div>'
                f'<div class="v">{value}</div><div class="n">{note}</div></div>', unsafe_allow_html=True)


def panel(title: str, sub: str = ""):
    st.markdown(f'<div class="ptitle">{title}</div>' + (f'<div class="psub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def note(text: str, warn: bool = False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def chip(label: str, color: str) -> str:
    return f'<span class="chip" style="background:{color}">{label}</span>'


def delta_html(before: float, after: float, fmt="{:,.0f}", good_down=True) -> str:
    d = after - before
    if abs(d) < 1e-9:
        return "no change"
    good = (d < 0) == good_down
    return f'<span class="{"up" if good else "down"}">{"▼" if d < 0 else "▲"} {fmt.format(abs(d))} vs now</span>'


# ---------------------------------------------------------------------------
# Streamlit API compatibility (use_container_width was replaced by width="stretch")
# ---------------------------------------------------------------------------
def _stretch(fn) -> dict:
    params = inspect.signature(fn).parameters
    return {"use_container_width": True} if "use_container_width" in params else {"width": "stretch"}


def show_plotly(fig: go.Figure, key: str | None = None):
    st.plotly_chart(fig, config={"displayModeBar": False}, key=key, **_stretch(st.plotly_chart))


def show_df(df: pd.DataFrame, height: int | None = None, **kw):
    if height is not None:
        kw["height"] = height
    st.dataframe(df, hide_index=True, **_stretch(st.dataframe), **kw)


# ---------------------------------------------------------------------------
# Plotly styling & maps
# ---------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 380, legend_bottom: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, sans-serif", size=13, color=INK),
        title=dict(font=dict(family="IBM Plex Sans Condensed, sans-serif", size=16), x=0.0, xanchor="left"),
        colorway=["#1F5FBF", "#1B998B", "#E8A200", "#D7263D", "#7B2CBF", "#5B6B7C"],
        legend=dict(orientation="h", y=-0.18 if legend_bottom else 1.1, x=0, title=None),
        hoverlabel=dict(font_family="Source Sans 3"),
    )
    fig.update_xaxes(gridcolor="#E1E7ED", zerolinecolor="#C9D1DA", linecolor=LINE)
    fig.update_yaxes(gridcolor="#E1E7ED", zerolinecolor="#C9D1DA", linecolor=LINE)
    return fig


def _zoom_for(lats, lons) -> float:
    span = max((max(lons) - min(lons)), (max(lats) - min(lats)) * 1.4, 1e-3)
    return float(np.clip(np.log2(360 / span) - 0.9, 3, 13))


def _apply_map(fig: go.Figure, lats, lons, height: int):
    key = "map" if hasattr(go, "Scattermap") else "mapbox"
    fig.update_layout(**{key: dict(style="carto-positron", center=dict(lat=float(np.mean(lats)), lon=float(np.mean(lons))),
                                   zoom=_zoom_for(lats, lons))},
                      height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=0.0, x=0.01, bgcolor="rgba(255,255,255,.85)"))
    return fig


def route_map(paths: dict, groups: dict, colors: dict, names: dict, height: int = 520) -> go.Figure:
    """paths: route_id -> [(lat, lon)]; groups: route_id -> group label; colors: group -> hex."""
    Scatter = getattr(go, "Scattermap", None) or go.Scattermapbox
    fig, all_lat, all_lon = go.Figure(), [], []
    for g in dict.fromkeys(groups.values()):
        lat, lon, txt = [], [], []
        for rid, gg in groups.items():
            if gg != g or rid not in paths:
                continue
            pts = paths[rid]
            lat += [p[0] for p in pts] + [None]
            lon += [p[1] for p in pts] + [None]
            txt += [names.get(rid, rid)] * len(pts) + [None]
            all_lat += [p[0] for p in pts]
            all_lon += [p[1] for p in pts]
        if lat:
            fig.add_trace(Scatter(lat=lat, lon=lon, mode="lines", name=g, text=txt, hoverinfo="text",
                                  line=dict(width=3, color=colors.get(g, "#5B6B7C"))))
    if not all_lat:
        all_lat, all_lon = [20.5], [78.9]
    return _apply_map(fig, all_lat, all_lon, height)


def stop_density_map(stops: pd.DataFrame, height: int = 520) -> go.Figure:
    Dens = getattr(go, "Densitymap", None) or go.Densitymapbox
    fig = go.Figure(Dens(lat=stops.stop_lat, lon=stops.stop_lon, z=stops.potential.clip(lower=0.1), radius=14,
                         colorscale=[[0, "rgba(31,95,191,0)"], [0.35, "#7FB7B0"], [0.7, "#E8A200"], [1, "#D7263D"]],
                         showscale=False, hoverinfo="skip"))
    return _apply_map(fig, stops.stop_lat, stops.stop_lon, height)


def class_chip(c: str) -> str:
    return chip(c, CLASS_COLORS.get(c, "#5B6B7C"))
