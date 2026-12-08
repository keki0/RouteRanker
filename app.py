"""RouteRanker - Streamlit dashboard entry point.  Run:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="RouteRanker", page_icon="🚌", layout="wide", initial_sidebar_state="expanded")

from dashboard import ui  # noqa: E402
from dashboard.pages import about, clusters, data, eda, models, optimizer, overview  # noqa: E402
from routeranker.optimizer import impact_summary  # noqa: E402
from routeranker.pipeline import load_or_build_demo  # noqa: E402

ui.inject_css()

PAGES = {
    "Overview": overview.render,
    "Data & upload": data.render,
    "Explore": eda.render,
    "Route clusters": clusters.render,
    "Model lab": models.render,
    "Optimiser": optimizer.render,
    "About": about.render,
}


@st.cache_resource(show_spinner=False)
def _demo():
    return load_or_build_demo()


with st.spinner("First launch: building the demo dataset and training models (about a minute)..."):
    DEMO, BUNDLE = _demo()

# ---- sidebar --------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">RouteRanker<small>Bus route optimisation for Indian cities</small></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    has_upload = "upload_analysis" in st.session_state
    source = "demo"
    if has_upload:
        choice = st.radio("Data source", ["Demo (23 cities)", "My upload"], key="source_choice")
        source = "upload" if choice == "My upload" else "demo"
    analysis = st.session_state["upload_analysis"] if source == "upload" else DEMO
    cities = st.multiselect("Cities", analysis["cities"], default=analysis["cities"], placeholder="All cities")
    if not cities:
        cities = analysis["cities"]
    st.divider()
    st.caption("Ridership is estimated from GTFS schedules (see About).")

# ---- filtered context -----------------------------------------------------
feats = analysis["features"]
feats = feats[feats.city.isin(cities)].reset_index(drop=True)
recs = analysis["recommendations"]
recs = recs[recs.city.isin(cities)].reset_index(drop=True)
route_city = feats.set_index("route_id")["city"]
hourly = analysis["hourly"]
hourly = hourly[hourly.route_id.isin(route_city.index)].copy()
hourly["city"] = hourly.route_id.map(route_city)
stops = analysis["stops"]
stops = stops[stops.city.isin(cities)]

ctx = dict(analysis=analysis, bundle=BUNDLE, features=feats, recs=recs, hourly=hourly, stops=stops,
           paths=analysis["paths"], source=source)
PAGES[page](ctx)
