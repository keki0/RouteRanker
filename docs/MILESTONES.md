# Milestone → code map

| Milestone | Week | What was done | Where in the repo |
|---|---|---|---|
| 1. Data collection & feature engineering | 1 | Load routes/trips/stop_times/stops/calendar (+frequencies); inspect structure | `routeranker/loader.py`, `routeranker/synthetic.py`, Dashboard → *Data & upload* |
| | 2 | Clean data; hour/weekday features; passengers per route-hour; route length & trip frequency | `routeranker/cleaning.py`, `routeranker/features.py` |
| 2. EDA & preprocessing | 3 | High-traffic windows, density heatmaps, hourly curves, overlap detection | Dashboard → *Explore* |
| | 4 | Scaling, encoding, train/validation split | `routeranker/preprocessing.py` |
| 3. Models & inference | 5 | KMeans/DBSCAN; Random Forest/XGBoost; metrics (hold-out, CV, unseen-city CV) | `routeranker/models.py`, Dashboard → *Route clusters*, *Model lab* |
| | 6 | Inference on new feeds; merge/split/frequency suggestions; current vs optimised | `routeranker/optimizer.py`, `routeranker/pipeline.py`, Dashboard → *Optimiser* |
| 4. Visualisation & report | 7 | Streamlit dashboard with upload, clusters, predictions, scenarios | `app.py`, `dashboard/` |
| | 8 | Architecture, outcomes, deployment notes | `README.md`, *About* page |

## Pipeline in one line
GTFS → `loader` → `cleaning` → `features` (+ demand estimate) → `preprocessing` → `models` → `optimizer` → dashboard.
