"""GTFS cleaning: fix or drop erroneous records and report what was done."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INDIA_BBOX

DAY_COLS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def gtfs_time_to_seconds(s: pd.Series) -> pd.Series:
    """'HH:MM:SS' (HH may exceed 23) -> seconds; invalid -> NaN."""
    parts = s.astype("string").str.strip().str.split(":", expand=True)
    if parts.shape[1] < 2:
        return pd.Series(np.nan, index=s.index)
    h = pd.to_numeric(parts[0], errors="coerce")
    m = pd.to_numeric(parts[1], errors="coerce")
    sec = pd.to_numeric(parts[2], errors="coerce") if parts.shape[1] > 2 else 0
    return (h * 3600 + m * 60 + sec).astype("float64")


def clean_gtfs(tables: dict, india_only: bool = True) -> tuple[dict, dict]:
    """Return (clean_tables, report). Input tables are not modified."""
    t = {k: v.copy() for k, v in tables.items()}
    rep: dict = {}

    # ---- routes ----------------------------------------------------------
    routes = t["routes"]
    n0 = len(routes)
    routes = routes.drop_duplicates("route_id")
    rep["routes_duplicates_removed"] = n0 - len(routes)
    for c in ("route_short_name", "route_long_name"):
        if c not in routes.columns:
            routes[c] = pd.NA
    short_missing = routes["route_short_name"].isna() | (routes["route_short_name"].astype(str).str.strip() == "")
    rep["route_names_filled"] = int(short_missing.sum())
    routes["route_short_name"] = routes["route_short_name"].where(~short_missing, routes["route_long_name"])
    routes["route_short_name"] = routes["route_short_name"].fillna(routes["route_id"])
    routes["route_long_name"] = routes["route_long_name"].fillna("")
    t["routes"] = routes

    # ---- stops -----------------------------------------------------------
    stops = t["stops"].drop_duplicates("stop_id")
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    bad = stops[["stop_lat", "stop_lon"]].isna().any(axis=1) | ((stops.stop_lat == 0) & (stops.stop_lon == 0))
    outside = ~(stops.stop_lat.between(INDIA_BBOX["lat_min"], INDIA_BBOX["lat_max"])
                & stops.stop_lon.between(INDIA_BBOX["lon_min"], INDIA_BBOX["lon_max"]))
    if india_only and (outside & ~bad).mean() < 0.5:     # only enforce when feed is mostly in India
        bad = bad | outside
    rep["stops_bad_coordinates_removed"] = int(bad.sum())
    stops = stops[~bad]
    if "stop_name" not in stops.columns:
        stops["stop_name"] = stops["stop_id"]
    stops["stop_name"] = stops["stop_name"].fillna(stops["stop_id"])
    t["stops"] = stops

    # ---- trips -----------------------------------------------------------
    trips = t["trips"]
    n0 = len(trips)
    trips = trips.drop_duplicates("trip_id")
    rep["trips_duplicates_removed"] = n0 - len(trips)
    n1 = len(trips)
    trips = trips[trips.route_id.isin(routes.route_id)]
    rep["trips_orphaned_removed"] = n1 - len(trips)
    if "direction_id" not in trips.columns:
        trips["direction_id"] = "0"
    trips["direction_id"] = trips["direction_id"].fillna("0")

    # ---- stop_times ------------------------------------------------------
    st = t["stop_times"]
    n0 = len(st)
    st = st[st.trip_id.isin(trips.trip_id) & st.stop_id.isin(stops.stop_id)].copy()
    rep["stop_times_orphaned_removed"] = n0 - len(st)
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    st = st.dropna(subset=["stop_sequence"])
    st["arr_sec"] = gtfs_time_to_seconds(st["arrival_time"]) if "arrival_time" in st else np.nan
    st["dep_sec"] = gtfs_time_to_seconds(st["departure_time"]) if "departure_time" in st else np.nan
    st["arr_sec"] = st["arr_sec"].fillna(st["dep_sec"])
    st["dep_sec"] = st["dep_sec"].fillna(st["arr_sec"])
    st = st.drop_duplicates(["trip_id", "stop_sequence"]).sort_values(["trip_id", "stop_sequence"])
    st = st.reset_index(drop=True)

    n_missing = int(st["arr_sec"].isna().sum())
    rep["stop_times_missing_time_interpolated"] = n_missing
    if n_missing:
        bad_trips = st.loc[st.arr_sec.isna(), "trip_id"].unique()
        mask = st.trip_id.isin(bad_trips)
        st.loc[mask, "arr_sec"] = (st.loc[mask].groupby("trip_id")["arr_sec"]
                                   .transform(lambda s: s.interpolate(limit_direction="both")))
        st["dep_sec"] = st["dep_sec"].fillna(st["arr_sec"])
    n1 = len(st)
    st = st.dropna(subset=["arr_sec"])
    rep["stop_times_unrecoverable_removed"] = n1 - len(st)

    # make times monotonic within each trip
    mono = st.groupby("trip_id")["arr_sec"].cummax()
    rep["stop_times_time_travel_fixed"] = int((mono != st["arr_sec"]).sum())
    st["arr_sec"] = mono
    st["dep_sec"] = np.maximum(st["dep_sec"], st["arr_sec"])

    # trips need at least 2 stops
    counts = st.groupby("trip_id").size()
    keep = counts[counts >= 2].index
    rep["trips_too_short_removed"] = int((counts < 2).sum())
    st = st[st.trip_id.isin(keep)]
    trips = trips[trips.trip_id.isin(st.trip_id.unique())]

    # routes without any surviving trip are dropped
    n1 = len(routes)
    routes = routes[routes.route_id.isin(trips.route_id.unique())]
    rep["routes_without_trips_removed"] = n1 - len(routes)

    t["routes"], t["trips"] = routes.reset_index(drop=True), trips.reset_index(drop=True)
    t["stop_times"] = st[["trip_id", "stop_id", "stop_sequence", "arr_sec", "dep_sec"]].reset_index(drop=True)
    t["stops"] = stops[stops.stop_id.isin(st.stop_id.unique())].reset_index(drop=True)

    # ---- calendar --------------------------------------------------------
    cal = t.get("calendar")
    svc_in_trips = pd.Series(trips.service_id.unique(), name="service_id")
    if cal is None or cal.empty:
        cal = pd.DataFrame({"service_id": svc_in_trips})
        for d in DAY_COLS:
            cal[d] = 1
        rep["calendar_assumed_daily"] = True
    else:
        for d in DAY_COLS:
            cal[d] = pd.to_numeric(cal.get(d, 0), errors="coerce").fillna(0).astype(int)
        extra = svc_in_trips[~svc_in_trips.isin(cal.service_id)]
        if len(extra):
            add = pd.DataFrame({"service_id": extra})
            for d in DAY_COLS:
                add[d] = 1
            cal = pd.concat([cal, add], ignore_index=True)
        rep["calendar_assumed_daily"] = False
    t["calendar"] = cal.reset_index(drop=True)

    rep["final_routes"] = len(t["routes"])
    rep["final_trips"] = len(t["trips"])
    rep["final_stops"] = len(t["stops"])
    rep["final_stop_times"] = len(t["stop_times"])
    return t, rep
