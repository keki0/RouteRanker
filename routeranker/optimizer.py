"""Route optimisation: turn model predictions into concrete recommendations and
simulate their impact (current vs optimised load).

Actions
-------
* Increase frequency - overcrowded route, add trips until peak load <= target
* Split route        - overcrowded AND long: extra service only on the busy core
                       (assumed 60% of the length), cheaper than a blanket boost
* Merge routes       - underutilised route whose stops are mostly shared with a
                       neighbouring route; consolidate service
* Reduce frequency   - underutilised route, remove trips without breaking peak load
* Monitor / No change

All impacts are first-order estimates built on the demand proxy described in
``features.py``; they are meant to rank and size options, not to replace a
detailed scheduling study.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import BUS_CAPACITY, OVERCROWDED_PEAK_LF, RIDE_FRACTION, UNDERUTILISED_AVG_LF

CORE_SHARE = 0.60   # share of a long route's length assumed to carry the heavy demand


@dataclass
class OptimizerParams:
    target_peak_lf: float = 0.85     # desired peak-hour load factor after changes
    target_avg_lf: float = 0.45      # desired average load factor for thinned routes
    min_avg_lf: float = UNDERUTILISED_AVG_LF
    merge_overlap: float = 0.60      # min stop-overlap ratio to consider a merge
    split_length_km: float = 28.0    # overcrowded routes at least this long are split
    max_boost: float = 2.0           # max frequency multiplier
    max_cut: float = 0.35            # max share of trips removed from a route

    def to_dict(self):
        return asdict(self)


def _plan_merges(df: pd.DataFrame, p: OptimizerParams) -> dict:
    """Greedy 1:1 matching of underutilised routes with their most-overlapping neighbour."""
    idx = df.set_index("route_id")
    pairs, used = {}, set()
    cand = df[(df.pred_class == "Underutilised") & (df.max_overlap_ratio >= p.merge_overlap)
              & df.overlap_partner.notna()].sort_values("max_overlap_ratio", ascending=False)
    for r in cand.itertuples():
        a, b = r.route_id, r.overlap_partner
        if a in used or b in used or b not in idx.index:
            continue
        if idx.loc[b, "city"] != idx.loc[a, "city"] or idx.loc[b, "pred_class"] == "Overcrowded":
            continue
        keep, drop = (a, b) if idx.loc[a, "est_daily_pax"] >= idx.loc[b, "est_daily_pax"] else (b, a)
        pairs[keep] = drop
        used |= {a, b}
    return pairs


def recommend(df: pd.DataFrame, params: OptimizerParams | None = None) -> pd.DataFrame:
    """``df`` needs the feature columns plus ``pred_class`` / ``confidence``."""
    p = params or OptimizerParams()
    df = df.reset_index(drop=True)
    merges = _plan_merges(df, p)
    dropped = {v: k for k, v in merges.items()}
    by_id = df.set_index("route_id")
    rows = []

    for r in df.itertuples():
        t0, h0, L0 = r.trips_weekday, r.avg_headway_min, r.route_length_km
        base = dict(
            route_id=r.route_id, route_short_name=r.route_short_name, city=r.city,
            predicted_class=r.pred_class, confidence=r.confidence, estimated_class=r.performance_class,
            partner_route=None, trips_before=t0, headway_before=h0, length_km=L0,
            avg_lf_before=r.avg_load_factor, peak_lf_before=r.peak_load_factor,
            pax=r.est_daily_pax, pax_after=r.est_daily_pax, vkm_before=t0 * L0,
        )
        t1, lf_m, vkm_m, pax_after = t0, 1.0, None, r.est_daily_pax
        action, why = "No change", "Predicted balanced - load is within the target band."

        if r.route_id in dropped:                                             # absorbed by a merge
            keep = dropped[r.route_id]
            rows.append({**base, "action": "Merged away", "partner_route": keep, "trips_after": 0.0,
                         "headway_after": np.nan, "avg_lf_after": np.nan, "peak_lf_after": np.nan,
                         "vkm_after": 0.0, "pax_after": 0.0,
                         "rationale": f"Service consolidated into route {by_id.loc[keep, 'route_short_name']} "
                                      f"(stop overlap {r.max_overlap_ratio:.0%})."})
            continue

        if r.route_id in merges:                                              # surviving half of a merge
            d = by_id.loc[merges[r.route_id]]
            pax_after = r.est_daily_pax + d.est_daily_pax
            t_sum = t0 + d.trips_weekday
            need_avg = pax_after * RIDE_FRACTION / (BUS_CAPACITY * p.target_avg_lf)
            peak_load_trips = (r.peak_load_factor * t0 + d.peak_load_factor * d.trips_weekday)
            need_peak = peak_load_trips / p.target_peak_lf
            t1 = float(np.clip(max(need_avg, need_peak), 0.55 * t_sum, t_sum))
            merged_len = L0 + d.route_length_km * (1 - r.max_overlap_ratio)
            peak_after = peak_load_trips / t1
            action = "Merge routes"
            why = (f"{r.max_overlap_ratio:.0%} of stops shared with route {d.route_short_name}; both are low-load. "
                   f"Merging removes duplicate service ({t_sum:.0f} -> {t1:.0f} trips/day).")
            rows.append({**base, "action": action, "partner_route": merges[r.route_id], "trips_after": t1,
                         "headway_after": h0 * t0 / t1, "length_km": merged_len,
                         "avg_lf_after": pax_after * RIDE_FRACTION / (t1 * BUS_CAPACITY),
                         "peak_lf_after": peak_after, "vkm_after": t1 * merged_len, "pax_after": pax_after,
                         "rationale": why})
            continue

        if r.pred_class == "Overcrowded" and r.peak_load_factor > p.target_peak_lf:
            need = r.peak_load_factor / p.target_peak_lf
            mult = float(np.clip(need, 1.05, p.max_boost))
            t1 = t0 * mult
            if L0 >= p.split_length_km:
                action = "Split route"
                vkm_m = 1 + CORE_SHARE * (mult - 1)
                why = (f"Long ({L0:.0f} km) and over capacity at peak (load {r.peak_load_factor:.0%}). Split and add "
                       f"{mult - 1:.0%} service on the busy core only.")
            else:
                action = "Increase frequency"
                why = (f"Peak load {r.peak_load_factor:.0%} exceeds the {p.target_peak_lf:.0%} target; "
                       f"+{mult - 1:.0%} trips needed.")
                if need > p.max_boost:
                    why += f" Capped at {p.max_boost:.1f}x - residual overload remains (consider larger buses / BRT)."

        elif r.pred_class == "Overcrowded":
            action, why = "Monitor", "Predicted overcrowded but estimated peak load is already within target."
        elif r.pred_class == "Underutilised":
            f = max(r.avg_load_factor / p.target_avg_lf, r.peak_load_factor / p.target_peak_lf, 1 - p.max_cut)
            if r.avg_load_factor < p.min_avg_lf and f < 0.95:
                t1 = t0 * f
                action = "Reduce frequency"
                why = (f"Average load {r.avg_load_factor:.0%} is below {p.min_avg_lf:.0%}; trimming "
                       f"{1 - f:.0%} of trips keeps peak load within target and frees buses.")
            else:
                action, why = "Monitor", "Predicted underutilised but little headroom to cut without hurting peak service."

        vkm1 = (t1 * L0) if vkm_m is None else (t0 * L0 * vkm_m)
        rows.append({**base, "action": action, "trips_after": t1, "headway_after": h0 * t0 / t1 if t1 else np.nan,
                     "avg_lf_after": pax_after * RIDE_FRACTION / (t1 * BUS_CAPACITY) if t1 else np.nan,
                     "peak_lf_after": r.peak_load_factor * t0 / t1 if t1 else np.nan,
                     "vkm_after": vkm1, "pax_after": pax_after, "rationale": why})

    out = pd.DataFrame(rows)
    out["wait_before_min"] = out.headway_before / 2
    out["wait_after_min"] = out.headway_after / 2
    return out


def impact_summary(recs: pd.DataFrame) -> dict:
    """System-level current vs optimised metrics."""
    active = recs[recs.action != "Merged away"]

    def util(trips, pax):
        return pax.sum() * RIDE_FRACTION / (trips.sum() * BUS_CAPACITY) if trips.sum() else np.nan

    before = dict(
        overcrowded_routes=int((recs.peak_lf_before >= OVERCROWDED_PEAK_LF).sum()),
        underutilised_routes=int((recs.avg_lf_before < UNDERUTILISED_AVG_LF).sum()),
        system_load_factor=util(recs.trips_before, recs.pax),
        vehicle_km=float(recs.vkm_before.sum()),
        avg_wait_min=float(np.average(recs.wait_before_min, weights=recs.pax.clip(lower=1e-9))),
        routes=len(recs),
    )
    after = dict(
        overcrowded_routes=int((active.peak_lf_after >= OVERCROWDED_PEAK_LF).sum()),
        underutilised_routes=int((active.avg_lf_after < UNDERUTILISED_AVG_LF).sum()),
        system_load_factor=util(active.trips_after, active.pax_after),
        vehicle_km=float(active.vkm_after.sum()),
        avg_wait_min=float(np.average(active.wait_after_min.fillna(0), weights=active.pax_after.clip(lower=1e-9))),
        routes=len(active),
    )
    delta = {k: after[k] - before[k] for k in before}
    delta["vehicle_km_pct"] = delta["vehicle_km"] / before["vehicle_km"] if before["vehicle_km"] else 0.0
    delta["wait_pct"] = delta["avg_wait_min"] / before["avg_wait_min"] if before["avg_wait_min"] else 0.0
    return dict(before=before, after=after, delta=delta)


def what_if(row: pd.Series, freq_multiplier: float) -> dict:
    """Single-route scenario: change the number of weekday trips by ``freq_multiplier``."""
    t1 = row.trips_weekday * freq_multiplier
    return dict(
        trips=t1,
        headway_min=row.avg_headway_min / freq_multiplier,
        avg_lf=row.est_daily_pax * RIDE_FRACTION / (t1 * BUS_CAPACITY) if t1 else np.nan,
        peak_lf=row.peak_load_factor / freq_multiplier,
        vehicle_km=t1 * row.route_length_km,
    )
