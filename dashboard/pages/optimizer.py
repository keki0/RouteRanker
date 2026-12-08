"""Optimiser: scenario controls, before/after impact, map, recommendations, what-if lab."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from routeranker.config import ACTION_COLORS, CLASS_COLORS
from routeranker.optimizer import OptimizerParams, impact_summary, recommend, what_if

SCENARIOS = {
    "Balanced (default)": OptimizerParams(),
    "Cut costs": OptimizerParams(target_peak_lf=0.95, target_avg_lf=0.55, merge_overlap=0.5, max_cut=0.45, max_boost=1.5),
    "Comfort first": OptimizerParams(target_peak_lf=0.70, target_avg_lf=0.40, merge_overlap=0.8, max_cut=0.2, max_boost=2.5),
}


@st.cache_data(show_spinner=False)
def _recs(df: pd.DataFrame, params: dict):
    return recommend(df, OptimizerParams(**params))


def render(ctx: dict):
    f = ctx["features"]
    ui.panel("Route optimiser", "Pick a scenario, adjust the targets, and see what changes for riders and for the fleet.")

    sc = st.radio("Scenario", list(SCENARIOS), horizontal=True)
    base = SCENARIOS[sc]
    with st.expander("Fine-tune targets", expanded=False):
        a, b, c = st.columns(3)
        tp = a.slider("Peak load target", 0.5, 1.2, float(base.target_peak_lf), 0.05, format="%.2f",
                      help="Share of bus capacity at the busiest hour. 1.00 means full.")
        ta = a.slider("Average load target for thinned routes", 0.3, 0.8, float(base.target_avg_lf), 0.05, format="%.2f")
        mo = b.slider("Merge when stop overlap is at least", 0.3, 1.0, float(base.merge_overlap), 0.05, format="%.2f")
        sl = b.slider("Split overcrowded routes longer than (km)", 15, 50, int(base.split_length_km))
        mb = c.slider("Largest frequency increase", 1.1, 3.0, float(base.max_boost), 0.1, format="%.1fx")
        mc = c.slider("Largest share of trips to remove", 0.1, 0.6, float(base.max_cut), 0.05, format="%.2f")
    params = OptimizerParams(target_peak_lf=tp, target_avg_lf=ta, merge_overlap=mo, split_length_km=float(sl),
                             max_boost=mb, max_cut=mc)
    recs = _recs(f, params.to_dict())
    imp = impact_summary(recs)
    B, A, D = imp["before"], imp["after"], imp["delta"]

    k = st.columns(4)
    with k[0]:
        ui.kpi("Overcrowded routes", f"{A['overcrowded_routes']}",
               f"was {B['overcrowded_routes']} · " + ui.delta_html(B["overcrowded_routes"], A["overcrowded_routes"]), CLASS_COLORS["Overcrowded"])
    with k[1]:
        ui.kpi("Underutilised routes", f"{A['underutilised_routes']}",
               f"was {B['underutilised_routes']} · " + ui.delta_html(B["underutilised_routes"], A["underutilised_routes"]), CLASS_COLORS["Underutilised"])
    with k[2]:
        ui.kpi("Bus-km per day", f"{A['vehicle_km']:,.0f}", f"{D['vehicle_km_pct']:+.1%} vs now", "#1F5FBF")
    with k[3]:
        ui.kpi("Average wait", f"{A['avg_wait_min']:.1f} min", f"{D['wait_pct']:+.0%} vs {B['avg_wait_min']:.1f} min now", "#7B2CBF")

    st.write("")
    l, r = st.columns([1, 1])
    with l:
        ui.panel("Current vs optimised")
        fig = go.Figure()
        cats = ["Overcrowded routes", "Underutilised routes"]
        fig.add_bar(name="Current", x=cats, y=[B["overcrowded_routes"], B["underutilised_routes"]], marker_color="#9FB0C2")
        fig.add_bar(name="Optimised", x=cats, y=[A["overcrowded_routes"], A["underutilised_routes"]], marker_color="#1F5FBF")
        fig.update_layout(barmode="group")
        ui.style(fig, 330)
        ui.show_plotly(fig, "op_ba")
    with r:
        ui.panel("What the plan asks for")
        mix = recs.action.value_counts().reindex(list(ACTION_COLORS)).dropna().iloc[::-1]
        fig = go.Figure(go.Bar(x=mix.values, y=mix.index, orientation="h",
                               marker_color=[ACTION_COLORS[a] for a in mix.index], text=mix.values, textposition="outside"))
        ui.style(fig, 330)
        ui.show_plotly(fig, "op_mix")

    ui.panel("Map of recommended changes", "Choose a city to see its routes coloured by the suggested action.")
    city = st.selectbox("City", sorted(recs.city.unique()), key="op_city")
    cr = recs[recs.city == city]
    groups = dict(zip(cr.route_id, cr.action))
    names = {rid: f"{n} · {a}" for rid, n, a in zip(cr.route_id, cr.route_short_name, cr.action)}
    ui.show_plotly(ui.route_map(ctx["paths"], groups, ACTION_COLORS, names), "op_map")

    ui.panel("Recommendations", "Filter, sort and download the full plan.")
    c1, c2 = st.columns([2, 1])
    acts = c1.multiselect("Action", list(ACTION_COLORS), default=[a for a in ACTION_COLORS if a not in ("No change",)])
    cities = c2.multiselect("City filter", sorted(recs.city.unique()))
    d = recs[recs.action.isin(acts)]
    if cities:
        d = d[d.city.isin(cities)]
    d = d.sort_values("peak_lf_before", ascending=False)
    out = pd.DataFrame({
        "City": d.city, "Route": d.route_short_name, "Action": d.action, "Why": d.rationale,
        "Trips/day now": d.trips_before.round(0), "Trips/day after": d.trips_after.round(0),
        "Peak load now (%)": (d.peak_lf_before * 100).round(0), "Peak load after (%)": (d.peak_lf_after * 100).round(0),
        "Wait now (min)": d.wait_before_min.round(1), "Wait after (min)": d.wait_after_min.round(1),
        "Confidence (%)": (d.confidence * 100).round(0),
    })
    ui.show_df(out, height=420, column_config={
        "Why": st.column_config.TextColumn(width="large"),
        "Peak load now (%)": st.column_config.NumberColumn(format="%.0f%%"),
        "Peak load after (%)": st.column_config.NumberColumn(format="%.0f%%"),
        "Confidence (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
    st.download_button("Download recommendations (CSV)", recs.to_csv(index=False).encode(), "route_recommendations.csv", "text/csv")

    st.divider()
    ui.panel("What-if lab", "Try a frequency change on one route and see its load and wait time respond.")
    w1, w2 = st.columns([1, 2])
    rc = w1.selectbox("City ", sorted(f.city.unique()), key="wi_city")
    rt = f[f.city == rc].sort_values("peak_load_factor", ascending=False)
    rid = w1.selectbox("Route", rt.route_id, format_func=lambda x: str(rt.set_index("route_id").loc[x, "route_short_name"]), key="wi_route")
    row = rt.set_index("route_id").loc[rid]
    mult = w1.slider("Change in trips per day", 0.4, 2.5, 1.0, 0.05, format="%.2fx")
    res = what_if(row, mult)
    with w2:
        m = st.columns(4)
        m[0].metric("Trips per day", f"{res['trips']:.0f}", f"{res['trips'] - row.trips_weekday:+.0f}")
        m[1].metric("Headway", f"{res['headway_min']:.0f} min", f"{res['headway_min'] - row.avg_headway_min:+.1f} min", delta_color="inverse")
        m[2].metric("Peak load", f"{res['peak_lf']:.0%}", f"{res['peak_lf'] - row.peak_load_factor:+.0%}", delta_color="inverse")
        m[3].metric("Bus-km per day", f"{res['vehicle_km']:,.0f}", f"{res['vehicle_km'] - row.trips_weekday * row.route_length_km:+,.0f}", delta_color="inverse")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=res["peak_lf"] * 100, number={"suffix": "%"},
                                     title={"text": "Peak-hour load"},
                                     gauge={"axis": {"range": [0, 200]}, "bar": {"color": "#12263A"},
                                            "steps": [{"range": [0, 30], "color": "#F6DFA6"}, {"range": [30, 100], "color": "#BFE3DE"},
                                                      {"range": [100, 200], "color": "#F1B6BE"}]}))
        ui.style(fig, 240)
        ui.show_plotly(fig, "wi_gauge")
