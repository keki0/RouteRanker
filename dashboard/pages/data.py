"""Data & upload: load GTFS, see what the cleaner fixed."""
import pandas as pd
import streamlit as st

from dashboard import ui
from routeranker.loader import GTFSError, read_gtfs_files, read_gtfs_zip
from routeranker.pipeline import analyze_tables

LABELS = {
    "routes_duplicates_removed": "Duplicate routes removed",
    "route_names_filled": "Missing route names filled",
    "stops_bad_coordinates_removed": "Stops with invalid coordinates removed",
    "trips_duplicates_removed": "Duplicate trips removed",
    "trips_orphaned_removed": "Trips pointing to unknown routes removed",
    "stop_times_orphaned_removed": "Stop times with unknown trip/stop removed",
    "stop_times_missing_time_interpolated": "Blank arrival times interpolated",
    "stop_times_unrecoverable_removed": "Unrecoverable stop times removed",
    "stop_times_time_travel_fixed": "Out-of-order times corrected",
    "trips_too_short_removed": "Trips with fewer than 2 stops removed",
    "routes_without_trips_removed": "Routes with no trips removed",
}


@st.cache_data(show_spinner=False)
def _analyse_upload(payload: tuple, city: str, _bundle):
    files = dict(payload)
    if len(files) == 1 and next(iter(files)).lower().endswith(".zip"):
        import io
        tables = read_gtfs_zip(io.BytesIO(next(iter(files.values()))), city=city)
    else:
        tables = read_gtfs_files(files, city=city)
    return analyze_tables(tables, _bundle)


def render(ctx: dict):
    A = ctx["analysis"]
    ui.panel("Data", "Use the built-in 23-city demo, or analyse your own GTFS feed. Cleaning, features and predictions run automatically.")

    with st.expander("Analyse your own GTFS feed", expanded=ctx["source"] == "upload" or "upload_analysis" not in st.session_state):
        st.caption("Upload one .zip, or the individual files: routes.txt, trips.txt, stop_times.txt, stops.txt "
                   "(calendar.txt is recommended; frequencies.txt is used if present).")
        up = st.file_uploader("GTFS files", type=["zip", "txt"], accept_multiple_files=True)
        city = st.text_input("City name for this feed", value="My city")
        if st.button("Analyse feed", type="primary", disabled=not up):
            payload = tuple((u.name, u.getvalue()) for u in up)
            try:
                with st.status("Analysing feed", expanded=True) as s:
                    res = _analyse_upload(payload, city, ctx["bundle"])
                    s.update(label="Analysis complete", state="complete")
                st.session_state["upload_analysis"] = res
                st.session_state["source_choice"] = "My upload"
                st.rerun()
            except GTFSError as e:
                st.error(f"This feed can't be used: {e}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Something went wrong while reading the feed ({type(e).__name__}: {e}). "
                         "Check that the files are valid GTFS and try again.")

    c1, c2 = st.columns([1, 1.1])
    with c1:
        ui.panel("Files loaded", "Raw rows before cleaning.")
        inv = A["inventory"].rename(columns={"file": "File", "rows": "Rows", "columns": "Columns", "required": "Required"})
        ui.show_df(inv, column_config={"Rows": st.column_config.NumberColumn(format="localized")})
    with c2:
        ui.panel("What the cleaner fixed", "Only issues that actually occurred are listed.")
        rep = A["cleaning_report"]
        rows = [{"Fix": LABELS[k], "Records": v} for k, v in rep.items() if k in LABELS and v]
        if rows:
            ui.show_df(pd.DataFrame(rows))
        else:
            ui.note("No problems found - this feed is already clean.")
        k = st.columns(4)
        for col, (lbl, key) in zip(k, [("Routes", "final_routes"), ("Trips", "final_trips"),
                                       ("Stops", "final_stops"), ("Stop times", "final_stop_times")]):
            col.metric(lbl, f"{rep[key]:,}")

    ui.panel("Browse the engineered data")
    t1, t2, t3 = st.tabs(["Route profiles", "Stops", "Hourly demand"])
    cols = ["city", "route_short_name", "route_length_km", "n_stops", "trips_weekday", "avg_headway_min", "span_hours",
            "avg_speed_kmh", "est_daily_pax", "avg_load_factor", "peak_load_factor", "max_overlap_ratio",
            "performance_class", "pred_class", "cluster_name"]
    with t1:
        ui.show_df(ctx["features"][cols].round(2), height=380)
    with t2:
        ui.show_df(ctx["stops"].drop(columns=["stop_name"]).round(3).head(2000), height=380)
    with t3:
        ui.show_df(ctx["hourly"].round(3).head(3000), height=380)
