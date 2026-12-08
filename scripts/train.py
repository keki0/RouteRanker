"""Run Milestones 1-6 end to end: load -> clean -> features -> train -> infer -> recommend.

Usage:
    python scripts/train.py                     # uses data/sample (generated if missing)
    python scripts/train.py --data path/to/gtfs # a folder of per-city GTFS feeds (or one feed)
Outputs: models/route_ranker_bundle.joblib, data/processed/*.csv|json|joblib
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routeranker.config import SAMPLE_DIR  # noqa: E402
from routeranker.pipeline import train_and_build_demo  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(SAMPLE_DIR), help="GTFS folder (per-city sub-folders or a single feed)")
    a = ap.parse_args()
    res = train_and_build_demo(Path(a.data), progress=lambda m: print(f"[..] {m}"))
    print("\n=== Model summary ===")
    print(json.dumps(res["bundle_summary"], indent=2, default=str))
    imp = res["impact"]
    print("\n=== Simulated impact (current -> optimised) ===")
    for k in ("overcrowded_routes", "underutilised_routes", "system_load_factor", "vehicle_km", "avg_wait_min", "routes"):
        print(f"{k:<22} {imp['before'][k]:>12,.2f} -> {imp['after'][k]:>12,.2f}")
    print(f"\nDone in {res['build_seconds']}s. Launch the dashboard with:  streamlit run app.py")
