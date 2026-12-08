"""End-to-end orchestration: GTFS -> clean -> features -> predict -> cluster -> recommend."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import joblib
import pandas as pd

from .cleaning import clean_gtfs
from .config import MODEL_DIR, PROCESSED_DIR, SAMPLE_DIR
from .features import build_features
from .loader import inventory, load_dataset
from .models import (cluster_routes, load_bundle, oof_predict, predict_routes, save_bundle, train_classifiers)
from .optimizer import OptimizerParams, impact_summary, recommend

BUNDLE_PATH = MODEL_DIR / "route_ranker_bundle.joblib"
ANALYSIS_PATH = PROCESSED_DIR / "demo_analysis.joblib"


def _log(cb: Callable[[str], None] | None, msg: str):
    if cb:
        cb(msg)


def analyze_tables(tables: dict, bundle: dict, params: OptimizerParams | None = None,
                   use_oof: bool = False, progress: Callable[[str], None] | None = None) -> dict:
    """Run the full analysis on already-loaded GTFS tables."""
    _log(progress, "Cleaning GTFS data")
    inv_raw = inventory(tables)
    clean, report = clean_gtfs(tables)
    _log(progress, "Engineering features")
    fs = build_features(clean)
    feats = fs["features"]
    _log(progress, "Predicting route performance")
    proba = oof_predict(bundle, feats) if use_oof else None
    feats = predict_routes(bundle, feats, proba)
    _log(progress, "Clustering routes")
    if len(feats) >= 12:
        clu = cluster_routes(feats, "kmeans")
        feats["cluster"] = clu["labels"]
        feats["cluster_name"] = feats.cluster.map(clu["names"])
        cluster_info = dict(k=clu["k"], silhouette=clu["silhouette"], sweep=clu["sweep"])
    else:                                              # too small to cluster on its own
        from .models import name_clusters
        from .preprocessing import cluster_matrix
        X, _ = cluster_matrix(feats)
        labels = bundle["ref_kmeans"].predict(X) if X.shape[1] == bundle["ref_kmeans"].n_features_in_ else [0] * len(feats)
        feats["cluster"] = labels
        feats["cluster_name"] = feats.cluster.map(name_clusters(feats, feats.cluster.to_numpy()))
        cluster_info = dict(k=len(set(labels)), silhouette=float("nan"), sweep=pd.DataFrame())
    _log(progress, "Generating optimisation suggestions")
    params = params or OptimizerParams()
    recs = recommend(feats, params)
    return dict(
        features=feats, hourly=fs["hourly"], stops=fs["stops"], paths=fs["paths"],
        recommendations=recs, impact=impact_summary(recs), params=params.to_dict(),
        cleaning_report=report, inventory=inv_raw, cluster_info=cluster_info,
        cities=sorted(feats.city.unique().tolist()),
    )


def train_and_build_demo(sample_dir: Path = SAMPLE_DIR, progress: Callable[[str], None] | None = None,
                         generate_if_missing: bool = True) -> dict:
    """Milestones 1-6 in one call: load -> clean -> features -> train -> analyse -> save."""
    sample_dir = Path(sample_dir)
    if generate_if_missing and not (sample_dir.exists() and any(sample_dir.iterdir())):
        from .synthetic import generate_dataset
        _log(progress, "Generating synthetic 23-city GTFS dataset")
        generate_dataset(sample_dir, verbose=False)
    t0 = time.time()
    _log(progress, "Loading GTFS data")
    tables = load_dataset(sample_dir)
    clean, _ = clean_gtfs(tables)
    feats = build_features(clean)["features"]
    _log(progress, "Training classifiers (Random Forest / XGBoost)")
    bundle = train_classifiers(feats)
    save_bundle(bundle, BUNDLE_PATH)
    analysis = analyze_tables(tables, bundle, use_oof=True, progress=progress)
    analysis["bundle_summary"] = summarise_bundle(bundle)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(analysis, ANALYSIS_PATH)
    analysis["features"].to_csv(PROCESSED_DIR / "route_features.csv", index=False)
    analysis["recommendations"].to_csv(PROCESSED_DIR / "recommendations.csv", index=False)
    (PROCESSED_DIR / "metrics.json").write_text(json.dumps(analysis["bundle_summary"], indent=2, default=str))
    analysis["build_seconds"] = round(time.time() - t0, 1)
    return analysis


def summarise_bundle(bundle: dict) -> dict:
    res = {}
    for name, m in bundle["results"].items():
        res[name] = dict(
            accuracy=m["accuracy"], macro_f1=m["macro_f1"], weighted_f1=m["weighted_f1"],
            cv_macro_f1_mean=float(m["cv_macro_f1"].mean()), cv_macro_f1_std=float(m["cv_macro_f1"].std()),
            cross_city_macro_f1_mean=float(m["cross_city_macro_f1"].mean()) if "cross_city_macro_f1" in m else None,
        )
    return dict(best_model=bundle["best_model"], backend=bundle["backend"], xgboost_available=bundle["xgboost_available"],
                n_train=bundle["n_train"], n_cities=bundle["n_cities"], trained_at=bundle["trained_at"], models=res)


def load_or_build_demo(progress: Callable[[str], None] | None = None) -> tuple[dict, dict]:
    """Return (analysis, bundle), building them on first use."""
    if ANALYSIS_PATH.exists() and BUNDLE_PATH.exists():
        try:
            return joblib.load(ANALYSIS_PATH), load_bundle(BUNDLE_PATH)
        except Exception:                      # incompatible library versions -> rebuild
            pass
    analysis = train_and_build_demo(progress=progress)
    return analysis, load_bundle(BUNDLE_PATH)
