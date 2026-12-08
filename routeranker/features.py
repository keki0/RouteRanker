"""Feature engineering: trip/route profiles, estimated demand, overlap.

IMPORTANT - about ridership
---------------------------
GTFS is a *schedule* format: it contains no passenger counts. RouteRanker
therefore builds a transparent **demand proxy**:

    stop potential  = STOP_DEMAND_PEAK * (0.55 * centrality + 0.45 * hub-ness)
    hourly demand   = potential * time-of-day profile (weekday / weekend)
    route boardings = stop demand shared between the routes serving the stop,
                      proportionally to how many trips each runs in that hour
    load factor     = boardings per trip * RIDE_FRACTION / BUS_CAPACITY

If you have real ridership (AFC / ETM data) you can replace ``estimate_demand``
with measured boardings - nothing else in the pipeline changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .config import (BUS_CAPACITY, OVERCROWDED_PEAK_LF, PEAK_HOURS, RIDE_FRACTION,
                     STOP_DEMAND_PEAK, UNDERUTILISED_AVG_LF, WEEKDAY_PROFILE, WEEKEND_PROFILE)
from .cleaning import DAY_COLS, gtfs_time_to_seconds


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------
# 1. Trip level
# --------------------------------------------------------------------------
def build_trip_summary(t: dict) -> pd.DataFrame:
    st = t["stop_times"].merge(t["stops"][["stop_id", "stop_lat", "stop_lon"]], on="stop_id")
    st = st.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
    lat, lon, tid = st.stop_lat.to_numpy(), st.stop_lon.to_numpy(), st.trip_id.to_numpy()
    seg = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    seg = np.where(tid[1:] == tid[:-1], seg, 0.0)
    st["seg_km"] = np.r_[0.0, seg]
    ts = st.groupby("trip_id").agg(start_sec=("arr_sec", "min"), end_sec=("arr_sec", "max"),
                                   n_stops=("stop_id", "size"), dist_km=("seg_km", "sum")).reset_index()
    ts = ts.merge(t["trips"][["trip_id", "route_id", "service_id", "direction_id"]], on="trip_id")

    cal = t["calendar"].copy()
    cal["is_weekday"] = cal[DAY_COLS[:5]].sum(axis=1) > 0
    cal["is_weekend"] = cal[DAY_COLS[5:]].sum(axis=1) > 0
    ts = ts.merge(cal[["service_id", "is_weekday", "is_weekend"]], on="service_id", how="left")
    ts[["is_weekday", "is_weekend"]] = ts[["is_weekday", "is_weekend"]].fillna(True).astype(bool)
    if not ts.is_weekday.any():                      # odd calendars: treat everything as weekday
        ts["is_weekday"] = True
    ts["start_hour"] = (ts.start_sec // 3600).astype(int) % 24
    ts["duration_min"] = (ts.end_sec - ts.start_sec) / 60.0
    return ts


def hourly_trip_counts(ts: pd.DataFrame, t: dict) -> pd.DataFrame:
    """route_id x hour x day_type -> trips (frequencies.txt expanded when present)."""
    freq = t.get("frequencies")
    fq_ids = set(freq["trip_id"]) if freq is not None and len(freq) else set()
    base = ts[~ts.trip_id.isin(fq_ids)]
    parts = []
    for day, flag in (("weekday", "is_weekday"), ("weekend", "is_weekend")):
        c = (base[base[flag]].groupby(["route_id", "start_hour"]).size()
             .rename("trips").reset_index().rename(columns={"start_hour": "hour"}))
        c["day_type"] = day
        parts.append(c)
    out = pd.concat(parts, ignore_index=True)

    if fq_ids:
        extra = []
        fts = ts[ts.trip_id.isin(fq_ids)].set_index("trip_id")
        for r in freq.itertuples():
            if r.trip_id not in fts.index:
                continue
            row = fts.loc[r.trip_id]
            s = gtfs_time_to_seconds(pd.Series([r.start_time])).iloc[0]
            e = gtfs_time_to_seconds(pd.Series([r.end_time])).iloc[0]
            hw = float(r.headway_secs)
            if not (hw > 0) or np.isnan(s) or np.isnan(e):
                continue
            for hr in range(int(s // 3600), int(np.ceil(e / 3600))):
                ov = max(0.0, min(e, (hr + 1) * 3600) - max(s, hr * 3600))
                for day, flag in (("weekday", "is_weekday"), ("weekend", "is_weekend")):
                    if row[flag]:
                        extra.append({"route_id": row.route_id, "hour": hr % 24, "day_type": day, "trips": ov / hw})
        if extra:
            out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
            out = out.groupby(["route_id", "hour", "day_type"], as_index=False)["trips"].sum()
    return out


# --------------------------------------------------------------------------
# 2. Stops, overlap and demand
# --------------------------------------------------------------------------
def build_route_stops(t: dict) -> pd.DataFrame:
    rs = (t["stop_times"][["trip_id", "stop_id"]]
          .merge(t["trips"][["trip_id", "route_id"]], on="trip_id")[["route_id", "stop_id"]]
          .drop_duplicates())
    return rs.reset_index(drop=True)


def stop_table(t: dict, route_stops: pd.DataFrame) -> pd.DataFrame:
    stops = t["stops"][["stop_id", "stop_name", "stop_lat", "stop_lon", "city"]].copy()
    n_routes = route_stops.groupby("stop_id").size().rename("n_routes")
    stops = stops.merge(n_routes, on="stop_id", how="left")
    stops["n_routes"] = stops["n_routes"].fillna(0).astype(int)
    g = stops.groupby("city")
    clat = g["stop_lat"].transform("median")
    clon = g["stop_lon"].transform("median")
    stops["dist_centre_km"] = haversine_km(stops.stop_lat, stops.stop_lon, clat, clon)
    scale = stops.groupby("city")["dist_centre_km"].transform("median").clip(lower=1.0)
    stops["centrality"] = np.exp(-stops.dist_centre_km / scale)
    max_n = stops.groupby("city")["n_routes"].transform("max").clip(lower=1)
    stops["hub_score"] = np.log1p(stops.n_routes) / np.log1p(max_n)
    stops["potential"] = STOP_DEMAND_PEAK * (0.55 * stops.centrality + 0.45 * stops.hub_score)
    return stops


def compute_overlap(route_stops: pd.DataFrame, route_city: pd.Series) -> pd.DataFrame:
    """Per route: max stop-overlap ratio with another route of the same city."""
    rs = route_stops.assign(city=route_stops.route_id.map(route_city))
    rows = []
    for city, grp in rs.groupby("city"):
        r_codes, r_uni = pd.factorize(grp.route_id)
        s_codes, _ = pd.factorize(grp.stop_id)
        M = sparse.csr_matrix((np.ones(len(grp)), (r_codes, s_codes)))
        M.data[:] = 1.0
        sizes = np.asarray(M.sum(axis=1)).ravel()
        inter = (M @ M.T).tocoo()
        mask = inter.row != inter.col
        i, j, v = inter.row[mask], inter.col[mask], inter.data[mask]
        if len(i) == 0:
            rows.append(pd.DataFrame({"route_id": r_uni, "max_overlap_ratio": 0.0,
                                      "overlap_partner": None, "n_overlapping_routes": 0}))
            continue
        ratio = v / np.minimum(sizes[i], sizes[j])
        df = pd.DataFrame({"i": i, "j": j, "ratio": ratio})
        best = df.loc[df.groupby("i")["ratio"].idxmax()].set_index("i")
        n_over = df[df.ratio >= 0.5].groupby("i").size()
        res = pd.DataFrame({"route_id": r_uni})
        res["max_overlap_ratio"] = res.index.map(best["ratio"]).astype(float)
        res["overlap_partner"] = [r_uni[int(best.loc[k, "j"])] if k in best.index else None for k in res.index]
        res["n_overlapping_routes"] = res.index.map(n_over).fillna(0).astype(int)
        rows.append(res.fillna({"max_overlap_ratio": 0.0}))
    return pd.concat(rows, ignore_index=True)


def estimate_demand(hourly_trips: pd.DataFrame, route_stops: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """route_id x hour x day_type -> trips, boardings, pax_per_trip, load_factor."""
    pot = stops.set_index("stop_id")["potential"]
    out = []
    for day, profile in (("weekday", WEEKDAY_PROFILE), ("weekend", WEEKEND_PROFILE)):
        h = hourly_trips[hourly_trips.day_type == day][["route_id", "hour", "trips"]]
        m = route_stops.merge(h, on="route_id")
        m["potential"] = m.stop_id.map(pot).fillna(0.0)
        tot = m.groupby(["stop_id", "hour"])["trips"].transform("sum")
        m["board"] = m.potential * profile[m.hour.to_numpy()] * (m.trips / tot)
        g = m.groupby(["route_id", "hour"]).agg(boardings=("board", "sum"), trips=("trips", "first")).reset_index()
        g["day_type"] = day
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    res["pax_per_trip"] = res.boardings / res.trips.replace(0, np.nan)
    res["load_factor"] = (res.pax_per_trip * RIDE_FRACTION / BUS_CAPACITY).fillna(0.0)
    return res


# --------------------------------------------------------------------------
# 3. Route level
# --------------------------------------------------------------------------
def route_paths(t: dict, ts: pd.DataFrame) -> dict:
    """route_id -> list of (lat, lon) for a representative trip (used for maps)."""
    pick = ts.sort_values("n_stops", ascending=False).drop_duplicates("route_id")[["route_id", "trip_id"]]
    st = t["stop_times"][t["stop_times"].trip_id.isin(pick.trip_id)].merge(
        t["stops"][["stop_id", "stop_lat", "stop_lon"]], on="stop_id").sort_values(["trip_id", "stop_sequence"])
    tid2route = dict(zip(pick.trip_id, pick.route_id))
    paths = {}
    for tid, g in st.groupby("trip_id"):
        paths[tid2route[tid]] = list(zip(g.stop_lat.round(5), g.stop_lon.round(5)))
    return paths


def label_performance(df: pd.DataFrame) -> pd.Series:
    lab = np.where(df.peak_load_factor >= OVERCROWDED_PEAK_LF, "Overcrowded",
                   np.where(df.avg_load_factor < UNDERUTILISED_AVG_LF, "Underutilised", "Balanced"))
    return pd.Series(lab, index=df.index)


def build_features(t: dict) -> dict:
    """Run the whole feature-engineering stage on cleaned GTFS tables."""
    ts = build_trip_summary(t)
    hourly_trips = hourly_trip_counts(ts, t)
    rs = build_route_stops(t)
    stops = stop_table(t, rs)
    demand = estimate_demand(hourly_trips, rs, stops)
    wk = demand[demand.day_type == "weekday"]

    routes = t["routes"][["route_id", "route_short_name", "route_long_name", "city"]].copy()
    prof = ts.groupby("route_id").agg(route_length_km=("dist_km", "median"), n_stops=("n_stops", "median"),
                                      duration_min=("duration_min", "median")).reset_index()
    wk_t = hourly_trips[hourly_trips.day_type == "weekday"]
    we_t = hourly_trips[hourly_trips.day_type == "weekend"]
    trips_wd = wk_t.groupby("route_id")["trips"].sum().rename("trips_weekday")
    trips_we = we_t.groupby("route_id")["trips"].sum().rename("trips_weekend")
    span = (wk_t[wk_t.trips > 0].groupby("route_id")["hour"].agg(lambda s: s.max() - s.min() + 1)).rename("span_hours")
    peak_tph = (wk_t[wk_t.hour.isin(PEAK_HOURS)].groupby("route_id")["trips"].sum() / len(PEAK_HOURS)).rename("peak_trips_per_hr")

    f = (routes.merge(prof, on="route_id", how="left")
         .merge(trips_wd, on="route_id", how="left").merge(trips_we, on="route_id", how="left")
         .merge(span, on="route_id", how="left").merge(peak_tph, on="route_id", how="left"))
    f[["trips_weekday", "trips_weekend", "peak_trips_per_hr"]] = f[["trips_weekday", "trips_weekend", "peak_trips_per_hr"]].fillna(0.0)
    f["span_hours"] = f["span_hours"].fillna(1.0).clip(lower=1)
    f["avg_headway_min"] = np.where(f.trips_weekday > 0, f.span_hours * 60 / f.trips_weekday.replace(0, np.nan), np.nan)
    f["avg_headway_min"] = f["avg_headway_min"].fillna(f.span_hours * 60)
    f["peak_headway_min"] = np.where(f.peak_trips_per_hr > 0, 60 / f.peak_trips_per_hr.replace(0, np.nan), np.nan)
    f["peak_headway_min"] = f["peak_headway_min"].fillna(f.avg_headway_min)
    f["avg_stop_spacing_km"] = f.route_length_km / (f.n_stops - 1).clip(lower=1)
    f["avg_speed_kmh"] = f.route_length_km / (f.duration_min / 60).replace(0, np.nan)
    f["avg_speed_kmh"] = f["avg_speed_kmh"].fillna(f.avg_speed_kmh.median())
    f["weekend_ratio"] = f.trips_weekend / f.trips_weekday.clip(lower=1)

    # demand-derived route metrics (weekday)
    agg = wk.groupby("route_id").agg(est_daily_pax=("boardings", "sum"))
    served = wk[wk.trips > 0]
    agg["peak_load_factor"] = served.groupby("route_id")["load_factor"].max()
    peak_pax = wk[wk.hour.isin(PEAK_HOURS)].groupby("route_id")["boardings"].sum()
    agg["peak_ratio"] = peak_pax / agg.est_daily_pax.replace(0, np.nan)
    f = f.merge(agg.reset_index(), on="route_id", how="left")
    f[["est_daily_pax", "peak_load_factor", "peak_ratio"]] = f[["est_daily_pax", "peak_load_factor", "peak_ratio"]].fillna(0.0)
    f["avg_load_factor"] = f.est_daily_pax * RIDE_FRACTION / (f.trips_weekday.replace(0, np.nan) * BUS_CAPACITY)
    f["avg_load_factor"] = f["avg_load_factor"].fillna(0.0)
    f["vehicle_km"] = f.trips_weekday * f.route_length_km
    f["pax_per_km"] = f.est_daily_pax / f.vehicle_km.replace(0, np.nan)
    f["pax_per_km"] = f["pax_per_km"].fillna(0.0)

    # network structure features
    ov = compute_overlap(rs, routes.set_index("route_id")["city"])
    f = f.merge(ov, on="route_id", how="left")
    f[["max_overlap_ratio", "n_overlapping_routes"]] = f[["max_overlap_ratio", "n_overlapping_routes"]].fillna(0)
    rst = rs.merge(stops[["stop_id", "centrality", "hub_score"]], on="stop_id")
    cs = rst.groupby("route_id").agg(mean_stop_centrality=("centrality", "mean"), mean_stop_hub=("hub_score", "mean"))
    f = f.merge(cs.reset_index(), on="route_id", how="left")
    f[["mean_stop_centrality", "mean_stop_hub"]] = f[["mean_stop_centrality", "mean_stop_hub"]].fillna(0)

    f["performance_class"] = label_performance(f)
    f["route_idx"] = pd.factorize(f.route_id)[0]       # integer encoding of route IDs
    f = f.reset_index(drop=True)

    return dict(features=f, hourly=demand, stops=stops, route_stops=rs, paths=route_paths(t, ts))
