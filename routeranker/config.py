"""Central configuration for RouteRanker."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Demand / capacity assumptions
# GTFS has no passenger counts, so ridership is *estimated* from stop
# centrality, hub-ness and a time-of-day profile (see routeranker/features.py).
# ---------------------------------------------------------------------------
BUS_CAPACITY = 60          # comfortable passenger capacity of a city bus
RIDE_FRACTION = 0.45       # average share of a route an average passenger rides
STOP_DEMAND_PEAK = 110.0   # peak-hour boardings a "typical" stop can generate (calibrated)
PEAK_HOURS = [7, 8, 9, 17, 18, 19]

WEEKDAY_PROFILE = np.array([
    0.02, 0.01, 0.01, 0.01, 0.03, 0.12, 0.35, 0.80, 1.00, 0.85, 0.55, 0.45,
    0.45, 0.45, 0.45, 0.55, 0.75, 0.95, 1.00, 0.80, 0.50, 0.30, 0.15, 0.06,
])
WEEKEND_PROFILE = np.array([
    0.02, 0.01, 0.01, 0.01, 0.02, 0.05, 0.12, 0.25, 0.40, 0.55, 0.70, 0.80,
    0.85, 0.85, 0.85, 0.85, 0.85, 0.80, 0.70, 0.55, 0.40, 0.25, 0.12, 0.05,
])
assert len(WEEKDAY_PROFILE) == 24 and len(WEEKEND_PROFILE) == 24

# ---------------------------------------------------------------------------
# Route performance classes
# ---------------------------------------------------------------------------
CLASS_ORDER = ["Underutilised", "Balanced", "Overcrowded"]
OVERCROWDED_PEAK_LF = 1.00   # peak-hour load factor at/above which a route is overcrowded
UNDERUTILISED_AVG_LF = 0.30  # average load factor below which a route is underutilised

# India bounding box used to flag obviously wrong stop coordinates
INDIA_BBOX = dict(lat_min=6.0, lat_max=38.0, lon_min=68.0, lon_max=98.0)

# ---------------------------------------------------------------------------
# The 23 cities used by the demo dataset (synthetic stand-in for Lepton GTFS)
# routes = number of bus routes, radius = typical urban radius in km,
# speed = typical average bus speed in km/h
# ---------------------------------------------------------------------------
CITIES = {
    "Delhi":              dict(code="DEL", lat=28.6139, lon=77.2090, routes=32, radius=16, speed=19),
    "Mumbai":             dict(code="MUM", lat=19.0760, lon=72.8777, routes=30, radius=14, speed=16),
    "Bengaluru":          dict(code="BLR", lat=12.9716, lon=77.5946, routes=30, radius=14, speed=17),
    "Hyderabad":          dict(code="HYD", lat=17.3850, lon=78.4867, routes=26, radius=14, speed=20),
    "Chennai":            dict(code="MAA", lat=13.0827, lon=80.2707, routes=26, radius=12, speed=18),
    "Kolkata":            dict(code="CCU", lat=22.5726, lon=88.3639, routes=26, radius=12, speed=15),
    "Pune":               dict(code="PNQ", lat=18.5204, lon=73.8567, routes=22, radius=12, speed=19),
    "Ahmedabad":          dict(code="AMD", lat=23.0225, lon=72.5714, routes=20, radius=11, speed=21),
    "Jaipur":             dict(code="JAI", lat=26.9124, lon=75.7873, routes=18, radius=10, speed=22),
    "Lucknow":            dict(code="LKO", lat=26.8467, lon=80.9462, routes=16, radius=10, speed=21),
    "Surat":              dict(code="STV", lat=21.1702, lon=72.8311, routes=16, radius=10, speed=22),
    "Nagpur":             dict(code="NAG", lat=21.1458, lon=79.0882, routes=14, radius=9,  speed=23),
    "Indore":             dict(code="IDR", lat=22.7196, lon=75.8577, routes=14, radius=9,  speed=22),
    "Bhopal":             dict(code="BHO", lat=23.2599, lon=77.4126, routes=12, radius=9,  speed=23),
    "Kanpur":             dict(code="KNU", lat=26.4499, lon=80.3319, routes=12, radius=9,  speed=20),
    "Patna":              dict(code="PAT", lat=25.5941, lon=85.1376, routes=12, radius=8,  speed=18),
    "Vadodara":           dict(code="BDQ", lat=22.3072, lon=73.1812, routes=12, radius=8,  speed=23),
    "Visakhapatnam":      dict(code="VTZ", lat=17.6868, lon=83.2185, routes=12, radius=10, speed=22),
    "Coimbatore":         dict(code="CJB", lat=11.0168, lon=76.9558, routes=12, radius=8,  speed=22),
    "Kochi":              dict(code="COK", lat=9.9312,  lon=76.2673, routes=12, radius=9,  speed=19),
    "Chandigarh":         dict(code="IXC", lat=30.7333, lon=76.7794, routes=12, radius=8,  speed=26),
    "Thiruvananthapuram": dict(code="TRV", lat=8.5241,  lon=76.9366, routes=10, radius=8,  speed=21),
    "Guwahati":           dict(code="GAU", lat=26.1445, lon=91.7362, routes=10, radius=8,  speed=19),
}

# Colours shared by the dashboard (tuned for a light background)
CLASS_COLORS = {
    "Overcrowded": "#D7263D",
    "Balanced": "#1B998B",
    "Underutilised": "#E8A200",
}
ACTION_COLORS = {
    "Increase frequency": "#D7263D",
    "Split route": "#7B2CBF",
    "Merge routes": "#1F5FBF",
    "Reduce frequency": "#E8A200",
    "Merged away": "#98A2B3",
    "Monitor": "#7FB7B0",
    "No change": "#C9D1DA",
}
