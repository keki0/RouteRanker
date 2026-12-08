"""Overview: the headline picture for planners."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from routeranker.config import CLASS_COLORS, CLASS_ORDER
from routeranker.optimizer import impact_summary


def render(ctx: dict):
    f, recs, hourly = ctx["features"], ctx["recs"], ctx["hourly"]
    imp = impact_summary(recs) if len(recs) else None
    n_over = int((f.pred_class == "Overcrowded").sum())
    n_under = int((f.pred_class == "Underutilised").sum())

    ui.hero("RouteRanker",
            "Finds the bus routes that are overloaded or running empty, and shows planners what to change first.",
            [f"{len(f):,} routes", f"{f.city.nunique()} cities", f'<span class="dim">{n_over} over capacity</span>',
             f'<span class="dim">{n_under} running light</span>'])

    c = st.columns(5)
    with c[0]:
        ui.kpi("Routes analysed", f"{len(f):,}", f"{f.city.nunique()} cities · {len(ctx['stops']):,} stops", "#1F5FBF")
    with c[1]:
        ui.kpi("Over capacity at peak", f"{n_over}", f"{n_over / max(len(f), 1):.0%} of routes", CLASS_COLORS["Overcrowded"])
    with c[2]:
        ui.kpi("Running light", f"{n_under}", f"{n_under / max(len(f), 1):.0%} of routes", CLASS_COLORS["Underutilised"])
    with c[3]:
        ui.kpi("Average bus load", f"{imp['before']['system_load_factor']:.0%}" if imp else "–",
               (f"{imp['after']['system_load_factor']:.0%} after optimising" if imp else ""), CLASS_COLORS["Balanced"])
    with c[4]:
        ui.kpi("Passenger wait after changes", f"{imp['delta']['wait_pct']:+.0%}" if imp else "–",
               (f"{imp['before']['avg_wait_min']:.1f} → {imp['after']['avg_wait_min']:.1f} min average" if imp else ""),
               "#7B2CBF")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        ui.panel("Where the problem routes are", "Share of each city's routes by predicted performance, most overcrowded first.")
        share = (f.groupby(["city", "pred_class"]).size().unstack(fill_value=0)
                 .reindex(columns=CLASS_ORDER, fill_value=0))
        share = share.div(share.sum(axis=1), axis=0).sort_values("Overcrowded")
        fig = go.Figure()
        for cls in CLASS_ORDER:
            fig.add_bar(y=share.index, x=share[cls], name=cls, orientation="h", marker_color=CLASS_COLORS[cls],
                        hovertemplate="%{y}: %{x:.0%}<extra>" + cls + "</extra>")
        fig.update_layout(barmode="stack", xaxis=dict(tickformat=".0%"))
        ui.style(fig, max(320, 22 * len(share) + 60))
        ui.show_plotly(fig, "ov_city")
    with right:
        ui.panel("When people ride", "Estimated boardings per hour across the selected cities.")
        h = hourly.groupby(["day_type", "hour"], as_index=False)["boardings"].sum()
        fig = px.line(h, x="hour", y="boardings", color="day_type",
                      color_discrete_map={"weekday": "#1F5FBF", "weekend": "#E8A200"},
                      labels={"hour": "Hour of day", "boardings": "Boardings", "day_type": ""})
        fig.update_traces(line=dict(width=3))
        fig.update_xaxes(dtick=3)
        ui.style(fig, 330)
        ui.show_plotly(fig, "ov_hour")
        ui.note("Ridership is <b>estimated</b> from stop location and service levels because GTFS has no passenger counts. "
                "See <i>About</i> for the method.", warn=True)

    ui.panel("Routes to fix first", "Overcrowded routes ranked by how far peak load is over capacity.")
    top = (recs[recs.predicted_class == "Overcrowded"].sort_values("peak_lf_before", ascending=False).head(10))
    show = pd.DataFrame({
        "Route": top.route_short_name, "City": top.city, "Peak load (%)": (top.peak_lf_before * 100).round(0),
        "Trips/day now": top.trips_before.round(0), "Trips/day suggested": top.trips_after.round(0),
        "Suggested action": top.action, "Model confidence (%)": (top.confidence * 100).round(0),
    })
    ui.show_df(show, column_config={
        "Peak load (%)": st.column_config.NumberColumn(format="%.0f%%"),
        "Model confidence (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
    })
