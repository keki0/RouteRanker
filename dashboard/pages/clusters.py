"""Route clustering (KMeans / DBSCAN) on usage profiles."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from routeranker.config import CLASS_COLORS, CLASS_ORDER
from routeranker.models import cluster_routes

PROFILE_COLS = {"avg_load_factor": "Average load", "peak_load_factor": "Peak load", "est_daily_pax": "Daily riders",
                "pax_per_km": "Riders per bus-km", "avg_headway_min": "Headway (min)", "route_length_km": "Length (km)"}


@st.cache_data(show_spinner=False)
def _cluster(df: pd.DataFrame, method: str, k, eps, min_samples):
    r = cluster_routes(df, method, k=k, eps=eps, min_samples=min_samples)
    r.pop("model", None)
    return r


def render(ctx: dict):
    f = ctx["features"].reset_index(drop=True)
    ui.panel("Route clusters", "Groups routes that behave alike - useful for applying one policy to a whole group.")
    if len(f) < 12:
        ui.note("Clustering needs at least 12 routes. Select more cities or load a larger feed.", warn=True)
        return

    c1, c2, c3 = st.columns([1, 1, 1.2])
    method = c1.radio("Method", ["kmeans", "dbscan"], format_func=lambda m: "KMeans" if m == "kmeans" else "DBSCAN", horizontal=True)
    k = eps = None
    min_samples = 5
    if method == "kmeans":
        auto = c2.checkbox("Pick the number of groups automatically", value=True)
        k = None if auto else c3.slider("Number of groups", 2, 8, 4)
    else:
        min_samples = c2.slider("Minimum routes per group", 3, 15, 5)
        eps = c3.slider("Neighbourhood size (0 = automatic)", 0.0, 4.0, 0.0, 0.1) or None

    res = _cluster(f, method, k, eps, min_samples)
    labels = res["labels"]
    names = res["names"]
    d = f.assign(cluster=labels, group=[names.get(l, str(l)) for l in labels],
                 pc1=res["coords"][:, 0], pc2=res["coords"][:, 1])

    m = st.columns(4)
    m[0].metric("Groups found", res["k"] if method == "kmeans" else res["n_clusters"])
    sil = res["silhouette"]
    m[1].metric("Separation (silhouette)", "n/a" if pd.isna(sil) else f"{sil:.2f}")
    m[2].metric("Variance shown in map", f"{res['explained'].sum():.0%}")
    m[3].metric("Outliers" if method == "dbscan" else "Routes", res["n_noise"] if method == "dbscan" else len(d))

    left, right = st.columns([1.3, 1])
    with left:
        fig = px.scatter(d, x="pc1", y="pc2", color="group", hover_data=["city", "route_short_name", "avg_load_factor"],
                         labels={"pc1": "Usage profile, axis 1", "pc2": "Usage profile, axis 2", "group": ""})
        fig.update_traces(marker=dict(size=9, line=dict(width=.5, color="#fff"), opacity=.85))
        ui.style(fig, 430, legend_bottom=True)
        ui.show_plotly(fig, "cl_scatter")
    with right:
        if method == "kmeans" and len(res["sweep"]):
            sw = res["sweep"]
            fig = go.Figure(go.Scatter(x=sw.k, y=sw.silhouette, mode="lines+markers", line=dict(color="#1F5FBF", width=3)))
            fig.add_vline(x=res["k"], line_dash="dot", line_color="#D7263D")
            fig.update_layout(xaxis_title="Number of groups", yaxis_title="Silhouette (higher is better)")
            ui.style(fig, 430)
            ui.show_plotly(fig, "cl_sweep")
        else:
            ui.note("DBSCAN finds dense groups and flags routes that fit none as outliers - those are worth a manual look.")

    ui.panel("What each group looks like")
    prof = d.groupby("group")[list(PROFILE_COLS)].mean()
    prof.insert(0, "Routes", d.groupby("group").size())
    tbl = prof.rename(columns=PROFILE_COLS).reset_index().rename(columns={"group": "Group"})
    ui.show_df(tbl.round(2))

    a, b = st.columns(2)
    with a:
        norm = (prof[list(PROFILE_COLS)] - prof[list(PROFILE_COLS)].min()) / (prof[list(PROFILE_COLS)].max() - prof[list(PROFILE_COLS)].min() + 1e-9)
        fig = go.Figure()
        for g, row in norm.iterrows():
            vals = row.tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[PROFILE_COLS[c] for c in norm.columns] + [PROFILE_COLS[norm.columns[0]]],
                                          name=g, fill="toself", opacity=.55))
        fig.update_layout(polar=dict(radialaxis=dict(visible=False)))
        ui.style(fig, 400, legend_bottom=True)
        ui.show_plotly(fig, "cl_radar")
    with b:
        ct = pd.crosstab(d.group, d.pred_class).reindex(columns=CLASS_ORDER, fill_value=0)
        fig = px.imshow(ct.values, x=ct.columns, y=ct.index, text_auto=True, aspect="auto",
                        color_continuous_scale=["#FFFFFF", "#1F5FBF"], labels=dict(x="", y="", color="Routes"))
        fig.update_coloraxes(showscale=False)
        ui.style(fig, 400)
        ui.show_plotly(fig, "cl_ct")
        st.caption("How each usage group maps to the classifier's prediction.")
