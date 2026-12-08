"""Model selection & training: clustering (KMeans, DBSCAN) and classification
(Random Forest, XGBoost - with a scikit-learn fallback if XGBoost is absent)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             silhouette_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .config import CLASS_ORDER
from .preprocessing import (CLASSIFIER_CATEGORICAL, CLASSIFIER_NUMERIC, CLUSTER_FEATURES, classifier_preprocessor,
                            cluster_matrix, split_data)

try:                                    # XGBoost is optional at import time
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:                       # pragma: no cover
    XGBClassifier, HAS_XGB = None, False

FEATURES = CLASSIFIER_NUMERIC + CLASSIFIER_CATEGORICAL


# ==========================================================================
# Clustering
# ==========================================================================
def run_kmeans(X: np.ndarray, k: int | None = None, k_range=range(3, 9), seed: int = 42) -> dict:
    """KMeans; if ``k`` is None the best k by silhouette score is chosen."""
    sweep = []
    for kk in k_range:
        if kk >= len(X):
            break
        km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(X)
        sweep.append({"k": kk, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    sweep = pd.DataFrame(sweep)
    if k is None:
        k = int(sweep.loc[sweep.silhouette.idxmax(), "k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    sil = silhouette_score(X, km.labels_) if k > 1 and len(X) > k else float("nan")
    return dict(model=km, labels=km.labels_, k=k, silhouette=sil, sweep=sweep)


def suggest_eps(X: np.ndarray, min_samples: int = 5) -> float:
    nn = NearestNeighbors(n_neighbors=min(min_samples, len(X) - 1)).fit(X)
    d = nn.kneighbors(X)[0][:, -1]
    return float(np.quantile(d, 0.90))


def run_dbscan(X: np.ndarray, eps: float | None = None, min_samples: int = 5) -> dict:
    eps = eps or suggest_eps(X, min_samples)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = db.labels_
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    sil = silhouette_score(X[mask], labels[mask]) if n_clusters > 1 and mask.sum() > n_clusters else float("nan")
    return dict(model=db, labels=labels, eps=eps, n_clusters=n_clusters, n_noise=int((~mask).sum()), silhouette=sil)


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = PCA(n_components=2, random_state=0).fit(X)
    return p.transform(X), p.explained_variance_ratio_


def name_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Give each cluster a readable name from its usage profile."""
    d = df.assign(_c=labels)
    prof = d[d._c != -1].groupby("_c")[["avg_load_factor", "route_length_km", "avg_headway_min"]].mean()
    names = {-1: "Outliers (noise)"}
    if prof.empty:
        return names
    order = prof.avg_load_factor.rank(method="first")
    n = len(prof)
    long_thr, freq_thr = df.route_length_km.quantile(0.70), df.avg_headway_min.quantile(0.30)
    for c, row in prof.iterrows():
        pos = (order[c] - 1) / max(n - 1, 1)
        tier = "Low-load" if pos < 0.34 else ("Mid-load" if pos < 0.67 else "High-load")
        extra = " · Long-haul" if row.route_length_km >= long_thr else (" · Frequent" if row.avg_headway_min <= freq_thr else "")
        names[c] = f"C{c} · {tier}{extra}"
    return names


def cluster_routes(df: pd.DataFrame, method: str = "kmeans", k: int | None = None,
                   eps: float | None = None, min_samples: int = 5) -> dict:
    """Cluster routes on usage profile; returns labels, names, PCA coords and diagnostics."""
    X, _ = cluster_matrix(df)
    res = run_kmeans(X, k) if method == "kmeans" else run_dbscan(X, eps, min_samples)
    coords, var = pca_2d(X)
    res.update(coords=coords, explained=var, names=name_clusters(df, res["labels"]))
    return res


# ==========================================================================
# Classification
# ==========================================================================
def make_classifiers(seed: int = 42) -> dict:
    models = {"Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)}
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", random_state=seed, n_jobs=-1)
    else:
        models["Gradient Boosting (XGBoost fallback)"] = HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.08, max_iter=300, random_state=seed)
    return models


def _pipeline(clf) -> Pipeline:
    return Pipeline([("prep", classifier_preprocessor()), ("clf", clf)])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        per_class=pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s}),
        confusion=confusion_matrix(y_true, y_pred, labels=range(len(classes))),
    )


def feature_importance(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.DataFrame:
    """Native importances for tree ensembles; permutation importance otherwise."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        names = np.array(pipe.named_steps["prep"].get_feature_names_out())
        df = pd.DataFrame({"feature": names, "importance": np.asarray(clf.feature_importances_)})
        df["feature"] = df.feature.where(~df.feature.str.startswith("city_"), "city (one-hot)")
        return df.groupby("feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    from sklearn.inspection import permutation_importance
    r = permutation_importance(pipe, X, y, n_repeats=8, random_state=seed, scoring="f1_macro")
    df = pd.DataFrame({"feature": list(X.columns), "importance": np.clip(r.importances_mean, 0, None)})
    df["importance"] = df.importance / max(df.importance.sum(), 1e-12)
    return df.sort_values("importance", ascending=False)


def train_classifiers(df: pd.DataFrame, seed: int = 42, target: str = "performance_class") -> dict:
    """Train RF + XGBoost, validate on a hold-out set, check cross-city generalisation,
    then refit the best model (by macro-F1) on all data."""
    enc = LabelEncoder().fit([c for c in CLASS_ORDER if c in set(df[target])])
    classes = list(enc.classes_)
    train, val = split_data(df, target, seed=seed)
    Xtr, ytr = train[FEATURES], enc.transform(train[target])
    Xva, yva = val[FEATURES], enc.transform(val[target])
    X_all, y_all = df[FEATURES], enc.transform(df[target])

    results, fitted = {}, {}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    n_cities = df["city"].nunique()
    for name, clf in make_classifiers(seed).items():
        pipe = _pipeline(clf).fit(Xtr, ytr)
        m = _metrics(yva, pipe.predict(Xva), classes)
        m["cv_macro_f1"] = cross_val_score(_pipeline(clone(clf)), X_all, y_all, cv=skf, scoring="f1_macro")
        if n_cities >= 3:
            gkf = GroupKFold(n_splits=min(5, n_cities))
            m["cross_city_macro_f1"] = cross_val_score(_pipeline(clone(clf)), X_all, y_all, cv=gkf,
                                                       groups=df["city"], scoring="f1_macro")
        m["importance"] = feature_importance(pipe, Xva, yva, seed)
        results[name], fitted[name] = m, pipe

    best = max(results, key=lambda n: results[n]["macro_f1"])
    final = _pipeline(clone(make_classifiers(seed)[best])).fit(X_all, y_all)

    # reference clustering (for tiny uploads that cannot be clustered on their own)
    Xc, _ = cluster_matrix(df)
    ref_km = run_kmeans(Xc)["model"]

    return dict(
        pipeline=final, encoder=enc, classes=classes, best_model=best, results=results,
        backend="xgboost" if (HAS_XGB and best == "XGBoost") else ("random-forest" if best == "Random Forest" else "sklearn-gradient-boosting"),
        xgboost_available=HAS_XGB, n_train=len(df), n_cities=n_cities,
        trained_at=dt.datetime.now().isoformat(timespec="seconds"),
        features=FEATURES, cluster_features=CLUSTER_FEATURES, ref_kmeans=ref_km,
    )


def oof_predict(bundle: dict, df: pd.DataFrame, seed: int = 42, target: str = "performance_class") -> pd.DataFrame:
    """Out-of-fold class probabilities for the training data (avoids in-sample optimism)."""
    enc = bundle["encoder"]
    y = enc.transform(df[target])
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(clone(bundle["pipeline"]), df[FEATURES], y, cv=skf, method="predict_proba")
    return pd.DataFrame(proba, columns=[f"prob_{c}" for c in bundle["classes"]], index=df.index)


def predict_routes(bundle: dict, df: pd.DataFrame, proba: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add pred_class, confidence and class probabilities to ``df``."""
    classes = bundle["classes"]
    if proba is None:
        p = bundle["pipeline"].predict_proba(df[FEATURES])
        proba = pd.DataFrame(p, columns=[f"prob_{c}" for c in classes], index=df.index)
    out = df.copy()
    for c in classes:
        out[f"prob_{c}"] = proba[f"prob_{c}"].to_numpy()
    arr = proba[[f"prob_{c}" for c in classes]].to_numpy()
    out["pred_class"] = np.array(classes)[arr.argmax(axis=1)]
    out["confidence"] = arr.max(axis=1)
    for c in CLASS_ORDER:
        if f"prob_{c}" not in out:
            out[f"prob_{c}"] = 0.0
    return out


def save_bundle(bundle: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: str | Path) -> dict:
    return joblib.load(path)
