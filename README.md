# RouteRanker — AI-powered public transit route optimisation

RouteRanker analyses GTFS bus data for Indian cities, flags **overcrowded** and **underutilised** routes with machine
learning, recommends concrete changes (increase/reduce frequency, split, merge) and shows planners the simulated impact
in a Streamlit dashboard.

## What's inside

| Area | Details |
|---|---|
| Data | GTFS loader (folder / zip / uploaded files, multi-city), cleaning report, synthetic 23-city demo feed |
| Features | route length, stops, headway, span, speed, overlap between routes, estimated hourly demand & load factor |
| Models | KMeans, DBSCAN (route clusters) · Random Forest, XGBoost (performance class) |
| Optimiser | merge / split / frequency recommendations + current-vs-optimised simulation + what-if lab |
| Dashboard | Overview · Data & upload · Explore · Route clusters · Model lab · Optimiser · About |

## Project layout
```
RouteRanker/
├── app.py                  # Streamlit entry point
├── dashboard/              # UI (theme, shared helpers, one file per page)
├── routeranker/            # Library: loader, cleaning, features, preprocessing, models, optimizer, pipeline
├── scripts/                # generate_sample_data.py, train.py
├── tests/                  # pytest suite
├── docs/MILESTONES.md      # milestone -> code map (for the report)
├── .streamlit/config.toml  # theme
├── requirements.txt
└── data/, models/          # generated outputs (git-ignored)
```

## Setup

Requires **Python 3.10 or newer**.

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
                                   # Windows (cmd):        .venv\Scripts\activate.bat

# 2. install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
# (optional) build everything up front: generates demo GTFS, trains models, saves outputs (~1-2 min)
python scripts/train.py

# launch the dashboard
streamlit run app.py
```
Open http://localhost:8501. If you skip `scripts/train.py`, the first launch builds the demo data and models
automatically (about a minute) and caches them in `data/processed/` and `models/`.

Run the tests: `python -m pytest -q`

## Using real GTFS data (Lepton Software or any feed)
* **In the dashboard:** *Data & upload* → upload a `.zip` (or `routes.txt`, `trips.txt`, `stop_times.txt`, `stops.txt`, `calendar.txt`) → *Analyse feed*.
* **From the command line:** put one GTFS folder (or `.zip`) per city under a directory and run
  `python scripts/train.py --data path/to/that/directory` to retrain the models on it.

## How ridership is handled (read this before presenting)
GTFS contains schedules, **not passenger counts**. RouteRanker therefore *estimates* demand from stop centrality, how many
routes meet at each stop and a time-of-day profile, then derives each route's load factor (see `routeranker/features.py`
and the *About* page). Classes are defined from that estimate:

* Overcrowded: peak-hour load ≥ 100% of capacity · Underutilised: average load < 30% · otherwise Balanced.
* The classifier predicts the class from **schedule and network-structure features only** (the load factors that define the label are excluded to avoid leakage).
* Reported metrics: hold-out, 5-fold CV and *unseen-city* CV. The demo dataset is synthetic, so treat the numbers as a demonstration of the method, not of real-world accuracy.
* With measured boardings (ticketing/APC data), replace `estimate_demand` in `features.py`; everything downstream stays the same.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | activate the venv and re-run `pip install -r requirements.txt` |
| Dashboard looks unstyled / fonts differ | fonts load from Google Fonts; offline machines fall back to system fonts (still usable) |
| Stale or broken cache after upgrading libraries | delete `data/processed/` and `models/*.joblib`, then run `python scripts/train.py` |
| Map is blank | the basemap tiles need internet access |
| Port in use | `streamlit run app.py --server.port 8502` |
