"""Exploratory data analysis: ridership curves, heatmaps, density, overlap."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import ui
from routeranker.config import CLASS_COLORS, CLASS_ORDER


def render(ctx: dict):
    f, hourly, stops = ctx["features"], ctx["hourly"], ctx["stops"]
    ui.panel("Exploratory analysis", "Where and when demand concentrates, and which routes duplicate each other.")
    t1, t2, t3, t4 = st.tabs(["Hourly ridership", "Route × hour heatmap", "Stop density map", "Overlap & underuse"])

    with t1:
        day = st.radio("Day type", ["weekday", "weekend"], horizontal=True)
        h = hourly[hourly.day_type == day]
        city_h = h.groupby(["city", "hour"], as_index=False)["boardings"].sum() if "city" in h else None
        if city_h is None:
            h = h.merge(f[["route_id", "city"]], on="route_id")
            city_h = h.groupby(["city", "hour"], as_index=False)["boardings"].sum()
        top_cities = city_h.groupby("city")["boardings"].sum().nlargest(8).index.tolist()
        pick = st.multiselect("Cities to compare", sorted(city_h.city.unique()), default=top_cities[:4])
        fig = px.line(city_h[city_h.city.isin(pick)], x="hour", y="boardings", color="city",
                      labels={"hour": "Hour of day", "boardings": "Boardings", "city": ""})
        fig.update_traces(line=dict(width=3))
        fig.update_xaxes(dtick=2)
        ui.style(fig, 380)
        ui.show_plotly(fig, "eda_hour")
        peak = city_h.groupby("hour")["boardings"].sum().nlargest(3).index.tolist()
        ui.note(f"Busiest hours across the selection: <b>{', '.join(f'{x}:00' for x in sorted(peak))}</b>. "
                "Routes that run the same headway all day waste buses in the quiet hours between the peaks.")

    with t2:
        n = st.slider("Routes to show (highest daily demand)", 10, 50, 25)
        top = f.nlargest(n, "est_daily_pax")
        hh = hourly[(hourly.day_type == "weekday") & hourly.route_id.isin(top.route_id)]
        piv = hh.pivot_table(index="route_id", columns="hour", values="load_factor", fill_value=0)
        piv = piv.reindex(index=top.route_id, columns=range(24), fill_value=0)
        labels = (top.set_index("route_id").pipe(lambda d: d.route_short_name.astype(str) + " · " + d.city)).to_dict()
        fig = px.imshow(piv.values, x=list(range(24)), y=[labels[r] for r in piv.index], aspect="auto",
                        color_continuous_scale=[[0, "#EAF4F2"], [0.4, "#7FB7B0"], [0.75, "#E8A200"], [1, "#D7263D"]],
                        zmin=0, zmax=1.5, labels=dict(x="Hour of day", y="", color="Bus load"))
        fig.update_coloraxes(colorbar=dict(tickformat=".0%"))
        ui.style(fig, max(380, 20 * n + 80))
        ui.show_plotly(fig, "eda_heat")
        st.caption("Red cells are hours where the average bus is at or beyond its comfortable capacity (100%).")

    with t3:
        city = st.selectbox("City", sorted(stops.city.unique()), key="eda_city")
        s = stops[stops.city == city]
        ui.show_plotly(ui.stop_density_map(s), "eda_map")
        st.caption("Heat shows estimated demand potential per stop: central, well-connected stops glow hottest.")
        try:                                   # optional Folium rendition (static HTML)
            import folium
            from folium.plugins import HeatMap
            import streamlit.components.v1 as components
            with st.expander("Folium version of the same heatmap"):
                m = folium.Map([s.stop_lat.mean(), s.stop_lon.mean()], zoom_start=11, tiles="CartoDB positron")
                HeatMap(s[["stop_lat", "stop_lon", "potential"]].values.tolist(), radius=14, blur=18).add_to(m)
                components.html(m.get_root().render(), height=480)
        except Exception:                      # noqa: BLE001
            pass

    with t4:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            ui.panel("Routes that share most of their stops", "Candidates for merging when both carry few passengers.")
            idx = f.set_index("route_id")
            pairs = f[f.max_overlap_ratio >= 0.6].copy()
            pairs["Partner"] = pairs.overlap_partner.map(idx.route_short_name)
            pairs["Partner class"] = pairs.overlap_partner.map(idx.pred_class)
            show = pairs.sort_values("max_overlap_ratio", ascending=False)[
                ["city", "route_short_name", "Partner", "max_overlap_ratio", "avg_load_factor", "pred_class", "Partner class"]]
            show.columns = ["City", "Route", "Overlaps with", "Shared stops (%)", "Average load (%)", "Class", "Partner class"]
            show[["Shared stops (%)", "Average load (%)"]] = (show[["Shared stops (%)", "Average load (%)"]] * 100).round(0)
            ui.show_df(show, height=420, column_config={
                "Shared stops (%)": st.column_config.NumberColumn(format="%.0f%%"),
                "Average load (%)": st.column_config.NumberColumn(format="%.0f%%")})
        with c2:
            fig = px.scatter(f, x="max_overlap_ratio", y="avg_load_factor", color="pred_class", size="est_daily_pax",
                             color_discrete_map=CLASS_COLORS, category_orders={"pred_class": CLASS_ORDER},
                             hover_data=["city", "route_short_name"],
                             labels={"max_overlap_ratio": "Stop overlap with nearest route", "avg_load_factor": "Average bus load",
                                     "pred_class": ""})
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(tickformat=".0%")
            ui.style(fig, 440)
            ui.show_plotly(fig, "eda_ov")
        ui.note("Top-left of the chart (high overlap, low load) is where duplicate service is concentrated.")
