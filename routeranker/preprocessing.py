"""Preprocessing: feature sets, scaling, encoding and train/validation split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Supply-side / network-structure features used to PREDICT performance.
# (Demand-derived columns such as load factors are deliberately excluded - they
#  define the label, so including them would be target leakage.)
CLASSIFIER_NUMERIC = [
    "route_length_km", "n_stops", "avg_stop_spacing_km", "trips_weekday", "trips_weekend",
    "avg_headway_min", "peak_headway_min", "span_hours", "avg_speed_kmh", "weekend_ratio",
    "max_overlap_ratio", "n_overlapping_routes", "mean_stop_centrality", "mean_stop_hub",
]
CLASSIFIER_LOG = ["trips_weekday", "trips_weekend", "avg_headway_min", "peak_headway_min",
                  "n_overlapping_routes", "route_length_km"]
CLASSIFIER_CATEGORICAL = ["city"]

# Usage-profile features used to CLUSTER routes with similar behaviour.
CLUSTER_FEATURES = [
    "est_daily_pax", "avg_load_factor", "peak_load_factor", "pax_per_km",
    "peak_ratio", "avg_headway_min", "route_length_km", "trips_weekday",
]
CLUSTER_LOG = ["est_daily_pax", "pax_per_km", "avg_headway_min", "route_length_km", "trips_weekday"]


def _log1p_clip(x):
    return np.log1p(np.clip(x, 0, None))


def build_preprocessor(numeric: list[str], log_cols: list[str], categorical: list[str] | None = None) -> ColumnTransformer:
    plain = [c for c in numeric if c not in log_cols]
    log_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(_log1p_clip, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    parts = []
    if [c for c in numeric if c in log_cols]:
        parts.append(("log", log_pipe, [c for c in numeric if c in log_cols]))
    if plain:
        parts.append(("num", plain_pipe, plain))
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def classifier_preprocessor() -> ColumnTransformer:
    return build_preprocessor(CLASSIFIER_NUMERIC, CLASSIFIER_LOG, CLASSIFIER_CATEGORICAL)


def cluster_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Scaled matrix for clustering, fitted on the dataset itself (unsupervised)."""
    pre = build_preprocessor(CLUSTER_FEATURES, CLUSTER_LOG)
    X = pre.fit_transform(df[CLUSTER_FEATURES])
    return X, list(pre.get_feature_names_out())


def split_data(df: pd.DataFrame, target: str = "performance_class", test_size: float = 0.2, seed: int = 42):
    """Stratified train / validation split -> (train_df, val_df)."""
    strat = df[target] if df[target].value_counts().min() >= 2 else None
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
