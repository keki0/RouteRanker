"""About: architecture, method and honest limitations - handy for the demo."""
import streamlit as st

from dashboard import ui


def render(ctx: dict):
    ui.panel("How RouteRanker works", "From a raw GTFS feed to a ranked list of changes.")
    st.markdown("""
<div class="flow">
<div class="st"><b>Load GTFS</b><span>routes, trips, stop_times, stops, calendar (+ frequencies)</span></div>
<div class="st"><b>Clean</b><span>fix times, drop bad coordinates and duplicates</span></div>
<div class="st"><b>Features</b><span>length, headway, span, speed, overlap, estimated demand</span></div>
<div class="st"><b>Explore</b><span>hourly curves, heatmaps, density, overlap</span></div>
<div class="st"><b>Preprocess</b><span>log-scale, standardise, encode, split</span></div>
<div class="st"><b>Models</b><span>KMeans · DBSCAN · Random Forest · XGBoost</span></div>
<div class="st"><b>Optimise</b><span>increase, split, merge or reduce, then simulate</span></div>
<div class="st"><b>Dashboard</b><span>this app</span></div>
</div>""", unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        ui.panel("Estimating ridership")
        st.markdown("""
GTFS describes *schedules*, not passengers, so RouteRanker estimates demand in a way you can inspect and change:

- Each stop gets a **demand potential** from how central it is and how many routes meet there.
- Potential follows a **time-of-day profile** (weekday double peak, flatter weekends).
- A stop's demand is **shared between its routes** in proportion to the trips each runs that hour.
- **Load factor** = boardings per trip × average ride share ÷ bus capacity (60).

Routes are labelled *overcrowded* when peak load reaches 100%, *underutilised* when average load is below 30%, otherwise *balanced*.
""")
    with b:
        ui.panel("How recommendations are sized")
        st.markdown("""
- **Increase frequency**: add trips until peak load meets the target, up to the cap.
- **Split**: for long overcrowded routes, add service on the busy core only.
- **Merge**: pair an underutilised route with a neighbour that shares most of its stops.
- **Reduce frequency**: trim trips from light routes while keeping peak load in range.

The classifier decides *which* routes are flagged; the demand model decides *how much* to change. Impacts are first-order estimates for ranking options, not a replacement for a detailed scheduling study.
""")
    ui.note("<b>Limitations.</b> The demo data is a synthetic 23-city GTFS stand-in, and ridership is modelled rather than measured. "
            "With real ticketing or APC boardings, replace the demand step in <code>routeranker/features.py</code> and the models retrain on true labels.", warn=True)
    ui.panel("Stack")
    st.markdown("Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · Plotly · Folium · Streamlit")
