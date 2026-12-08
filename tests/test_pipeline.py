import numpy as np
import pandas as pd
import pytest

from routeranker.cleaning import clean_gtfs, gtfs_time_to_seconds
from routeranker.features import build_features
from routeranker.loader import GTFSError, load_dataset, read_gtfs_files
from routeranker.models import cluster_routes, predict_routes, train_classifiers
from routeranker.optimizer import OptimizerParams, impact_summary, recommend, what_if
from routeranker.pipeline import analyze_tables
from routeranker.synthetic import generate_dataset

CITIES = ["Delhi", "Mumbai", "Pune", "Jaipur", "Kochi", "Patna"]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("gtfs")
    generate_dataset(d, cities=CITIES, seed=7, verbose=False)
    return d


@pytest.fixture(scope="module")
def tables(data_dir):
    return load_dataset(data_dir)


@pytest.fixture(scope="module")
def cleaned(tables):
    return clean_gtfs(tables)


@pytest.fixture(scope="module")
def feats(cleaned):
    return build_features(cleaned[0])


def test_time_parsing_handles_over_24h():
    s = gtfs_time_to_seconds(pd.Series(["08:30:00", "25:10:05", "bad", None]))
    assert s.iloc[0] == 8 * 3600 + 1800
    assert s.iloc[1] == 25 * 3600 + 10 * 60 + 5
    assert np.isnan(s.iloc[2]) and np.isnan(s.iloc[3])


def test_loader_multi_city(tables):
    assert set(tables["routes"].city) == set(CITIES)
    assert {"routes", "trips", "stop_times", "stops", "calendar"} <= set(tables)


def test_loader_reports_missing_files():
    with pytest.raises(GTFSError):
        read_gtfs_files({"routes.txt": b"route_id\nR1\n"})


def test_cleaning_fixes_dirty_data(cleaned):
    clean, rep = cleaned
    assert rep["stops_bad_coordinates_removed"] > 0
    assert rep["stop_times_missing_time_interpolated"] > 0
    assert rep["trips_duplicates_removed"] > 0
    assert clean["stop_times"].arr_sec.notna().all()
    assert not ((clean["stops"].stop_lat == 0) & (clean["stops"].stop_lon == 0)).any()
    # times are monotonic within every trip
    assert (clean["stop_times"].groupby("trip_id")["arr_sec"].diff().dropna() >= 0).all()


def test_weekend_trips_survive_cleaning(feats):
    f = feats["features"]
    assert (f.trips_weekend > 0).mean() > 0.9


def test_features_are_sane(feats):
    f = feats["features"]
    assert f.route_id.is_unique
    assert (f.route_length_km > 0).all() and (f.n_stops >= 2).all()
    assert f.avg_load_factor.between(0, 5).all()
    assert set(f.performance_class) <= {"Underutilised", "Balanced", "Overcrowded"}
    assert f.performance_class.nunique() == 3
    assert f.max_overlap_ratio.between(0, 1).all()
    h = feats["hourly"]
    assert h.hour.between(0, 23).all() and (h.load_factor >= 0).all()


def test_models_and_clustering(feats):
    f = feats["features"]
    bundle = train_classifiers(f)
    # tiny 6-city fixture => noisy validation set; just require clearly-better-than-chance (0.33)
    assert bundle["results"][bundle["best_model"]]["macro_f1"] > 0.45
    out = predict_routes(bundle, f)
    assert set(out.pred_class) <= {"Underutilised", "Balanced", "Overcrowded"}
    assert out.confidence.between(0, 1).all()
    for method in ("kmeans", "dbscan"):
        res = cluster_routes(f, method)
        assert len(res["labels"]) == len(f)
    assert cluster_routes(f, "kmeans", k=4)["k"] == 4


def test_optimizer_and_end_to_end(tables, feats):
    bundle = train_classifiers(feats["features"])
    a = analyze_tables(tables, bundle)
    recs = a["recommendations"]
    assert len(recs) == len(a["features"])
    assert set(recs.action) <= {"No change", "Monitor", "Increase frequency", "Split route",
                                "Reduce frequency", "Merge routes", "Merged away"}
    # every merge has a partner that is merged away
    merged = recs[recs.action == "Merge routes"].partner_route
    assert set(merged) <= set(recs[recs.action == "Merged away"].route_id)
    imp = a["impact"]
    assert imp["after"]["overcrowded_routes"] <= imp["before"]["overcrowded_routes"]
    assert imp["after"]["avg_wait_min"] <= imp["before"]["avg_wait_min"] + 1e-9
    # stricter merge threshold => fewer merges
    strict = recommend(a["features"], OptimizerParams(merge_overlap=0.99))
    assert (strict.action == "Merge routes").sum() <= (recs.action == "Merge routes").sum()


def test_what_if_math(feats):
    row = feats["features"].iloc[0]
    r = what_if(row, 2.0)
    assert r["peak_lf"] == pytest.approx(row.peak_load_factor / 2)
    assert r["trips"] == pytest.approx(row.trips_weekday * 2)


def test_frequencies_txt_is_expanded(tmp_path):
    generate_dataset(tmp_path / "X", cities=["Kochi"], seed=3, verbose=False)
    t = load_dataset(tmp_path / "X")
    c, _ = clean_gtfs(t)
    base = build_features(c)["features"].set_index("route_id")
    rid = c["routes"].route_id.iloc[0]
    tid = c["trips"][(c["trips"].route_id == rid) & c["trips"].service_id.str.endswith("WKDY")].trip_id.iloc[0]
    c["frequencies"] = pd.DataFrame({"trip_id": [tid], "start_time": ["06:00:00"], "end_time": ["10:00:00"],
                                     "headway_secs": ["600"]})
    withf = build_features(c)["features"].set_index("route_id")
    assert withf.loc[rid, "trips_weekday"] != base.loc[rid, "trips_weekday"]
