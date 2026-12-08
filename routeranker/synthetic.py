"""Synthetic GTFS generator.

The real Lepton Software GTFS bundle is a commercial/request-based dataset, so
this module produces a realistic *stand-in* in exactly the same GTFS format
(routes, trips, stop_times, stops, calendar) for 23 Indian cities. Everything
downstream (loader, cleaning, features, models, dashboard) works unchanged on
real GTFS feeds - just point it at them.

A little deliberate "dirt" is injected (blank times, zero coordinates,
duplicates, missing names) so the cleaning module has real work to do.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CITIES


def _fmt_seconds(sec: np.ndarray) -> pd.Series:
    sec = np.asarray(sec, dtype=np.int64)
    h, rem = sec // 3600, sec % 3600
    m, s = rem // 60, rem % 60
    return pd.Series(
        [f"{a:02d}:{b:02d}:{c:02d}" for a, b, c in zip(h.tolist(), m.tolist(), s.tolist())]
    )


def _xy_to_latlon(x, y, lat0, lon0):
    lat = lat0 + y / 111.0
    lon = lon0 + x / (111.0 * np.cos(np.radians(lat0)))
    return lat, lon


def _pick_corridor_stops(sx, sy, ax, ay, bx, by, widths=(1.0, 1.8, 2.8)):
    """Stops that lie close to the segment A->B, ordered along it."""
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = ((sx - ax) * dx + (sy - ay) * dy) / seg2
    px, py = ax + np.clip(t, 0, 1) * dx, ay + np.clip(t, 0, 1) * dy
    dist = np.hypot(sx - px, sy - py)
    for w in widths:
        idx = np.where((dist <= w) & (t >= -0.05) & (t <= 1.05))[0]
        if len(idx) >= 8:
            return idx[np.argsort(t[idx])]
    return np.array([], dtype=int)


def generate_city(name: str, cfg: dict, rng: np.random.Generator, dirty: bool = True) -> dict:
    code, lat0, lon0 = cfg["code"], cfg["lat"], cfg["lon"]
    n_routes, radius, speed = cfg["routes"], cfg["radius"], cfg["speed"]

    # ---- stops: dense in the centre, sparse outside -----------------------
    n_stops = n_routes * 13
    sx = rng.normal(0, radius * 0.45, n_stops)
    sy = rng.normal(0, radius * 0.45, n_stops)
    s_lat, s_lon = _xy_to_latlon(sx, sy, lat0, lon0)
    stop_ids = np.array([f"{code}S{i:04d}" for i in range(n_stops)])
    stops = pd.DataFrame({
        "stop_id": stop_ids,
        "stop_name": [f"{name} Stop {i + 1}" for i in range(n_stops)],
        "stop_lat": np.round(s_lat, 6),
        "stop_lon": np.round(s_lon, 6),
    })

    # ---- route patterns ---------------------------------------------------
    patterns: list[np.ndarray] = []
    attempts = 0
    while len(patterns) < n_routes and attempts < n_routes * 40:
        attempts += 1
        if patterns and rng.random() < 0.20:                      # near-duplicate variant
            base = patterns[rng.integers(0, len(patterns))]
            keep = rng.random(len(base)) > rng.uniform(0.0, 0.30)
            keep[0] = keep[-1] = True
            if keep.sum() >= 8:
                patterns.append(base[keep])
            continue
        if rng.random() < 0.65:                                   # corridor through the centre
            th = rng.uniform(0, np.pi)
            r1, r2 = rng.uniform(0.35, 1.0, 2) * radius
            ax, ay = r1 * np.cos(th), r1 * np.sin(th)
            bx, by = -r2 * np.cos(th + rng.normal(0, 0.35)), -r2 * np.sin(th + rng.normal(0, 0.35))
        else:                                                      # arbitrary chord
            i, j = rng.integers(0, n_stops, 2)
            ax, ay, bx, by = sx[i], sy[i], sx[j], sy[j]
        if np.hypot(bx - ax, by - ay) < 5:
            continue
        idx = _pick_corridor_stops(sx, sy, ax, ay, bx, by)
        if len(idx) < 8:
            continue
        max_stops = int(rng.integers(12, 31))
        if len(idx) > max_stops:
            idx = idx[np.round(np.linspace(0, len(idx) - 1, max_stops)).astype(int)]
        patterns.append(idx)

    # ---- routes / trips / stop_times -------------------------------------
    routes_rows, trips_rows, st_chunks = [], [], []
    svc = {"weekday": f"{code}_WKDY", "weekend": f"{code}_WKND"}

    for r_i, idx in enumerate(patterns):
        route_id = f"{code}_{r_i + 1:03d}"
        routes_rows.append({
            "route_id": route_id,
            "agency_id": f"{code}_BUS",
            "route_short_name": f"{code[:2]}{r_i + 1 + 100}",
            "route_long_name": f"{stops.stop_name.iloc[idx[0]]} - {stops.stop_name.iloc[idx[-1]]}",
            "route_type": 3,
        })

        # geometry -> cumulative offsets
        x, y = sx[idx], sy[idx]
        seg = np.hypot(np.diff(x), np.diff(y)) * 1.25            # road factor
        cum_km = np.r_[0, np.cumsum(seg)]
        v = speed * rng.uniform(0.8, 1.2)
        offsets = cum_km / v * 3600 + np.arange(len(idx)) * 20     # + 20s dwell/stop
        offsets = offsets.astype(np.int64)

        # headways (minutes)
        peak_hw = float(np.clip(rng.lognormal(np.log(13), 0.55), 4, 45))
        off_hw = peak_hw * rng.uniform(1.3, 2.2)
        edge_hw = min(off_hw * 1.4, 75)
        start_h = int(rng.choice([5, 5, 6]))
        end_h = int(rng.choice([21, 22, 22, 23]))

        for day, mult in (("weekday", 1.0), ("weekend", rng.uniform(1.1, 1.6))):
            trip_no = 0
            for h in range(start_h, end_h + 1):
                if h in (7, 8, 9, 17, 18, 19):
                    hw = peak_hw
                elif h in (5, 6, 21, 22, 23):
                    hw = edge_hw
                else:
                    hw = off_hw
                hw *= mult
                n = max(1, int(round(60.0 / hw)))
                starts = h * 3600 + np.arange(n) * (3600 // n) + int(rng.integers(0, 90))
                for s in starts:
                    trip_id = f"{route_id}_{'WD' if day == 'weekday' else 'WN'}_{trip_no:03d}"
                    direction = trip_no % 2
                    trips_rows.append({
                        "route_id": route_id, "service_id": svc[day], "trip_id": trip_id,
                        "trip_headsign": stops.stop_name.iloc[idx[-1 if direction == 0 else 0]],
                        "direction_id": direction,
                    })
                    seq_idx = idx if direction == 0 else idx[::-1]
                    arr = s + offsets
                    st_chunks.append(pd.DataFrame({
                        "trip_id": trip_id,
                        "arr": arr,
                        "stop_id": stop_ids[seq_idx],
                        "stop_sequence": np.arange(1, len(idx) + 1),
                    }))
                    trip_no += 1

    stop_times = pd.concat(st_chunks, ignore_index=True)
    stop_times["arrival_time"] = _fmt_seconds(stop_times["arr"].to_numpy()).to_numpy()
    stop_times["departure_time"] = stop_times["arrival_time"]
    stop_times = stop_times[["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"]]

    routes = pd.DataFrame(routes_rows)
    trips = pd.DataFrame(trips_rows)
    calendar = pd.DataFrame([
        {"service_id": svc["weekday"], "monday": 1, "tuesday": 1, "wednesday": 1, "thursday": 1,
         "friday": 1, "saturday": 0, "sunday": 0, "start_date": "20260101", "end_date": "20261231"},
        {"service_id": svc["weekend"], "monday": 0, "tuesday": 0, "wednesday": 0, "thursday": 0,
         "friday": 0, "saturday": 1, "sunday": 1, "start_date": "20260101", "end_date": "20261231"},
    ])

    if dirty:
        # blank a few times, add a few bad coordinates / duplicates / missing names
        blank = rng.random(len(stop_times)) < 0.002
        stop_times.loc[blank, ["arrival_time", "departure_time"]] = ""
        bad = rng.choice(len(stops), size=min(3, len(stops)), replace=False)
        stops.loc[bad, ["stop_lat", "stop_lon"]] = 0.0
        miss = rng.random(len(routes)) < 0.04
        routes.loc[miss, "route_short_name"] = ""
        trips = pd.concat([trips, trips.sample(min(15, len(trips)), random_state=1)], ignore_index=True)

    return dict(routes=routes, trips=trips, stop_times=stop_times, stops=stops, calendar=calendar)


def generate_dataset(out_dir: str | Path, cities: list[str] | None = None, seed: int = 42,
                     dirty: bool = True, verbose: bool = True) -> Path:
    """Write one GTFS folder per city under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name in (cities or list(CITIES)):
        tables = generate_city(name, CITIES[name], rng, dirty=dirty)
        city_dir = out / name
        city_dir.mkdir(exist_ok=True)
        for tname, df in tables.items():
            df.to_csv(city_dir / f"{tname}.txt", index=False)
        if verbose:
            print(f"  {name:<20} routes={len(tables['routes']):>3}  trips={len(tables['trips']):>6,}  "
                  f"stop_times={len(tables['stop_times']):>8,}")
    return out
