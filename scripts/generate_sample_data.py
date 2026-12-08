"""Generate the synthetic 23-city GTFS demo dataset into data/sample/.

Usage:  python scripts/generate_sample_data.py [--out data/sample] [--seed 42] [--clean]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routeranker.config import SAMPLE_DIR  # noqa: E402
from routeranker.synthetic import generate_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(SAMPLE_DIR))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true", help="do not inject dirty records")
    a = ap.parse_args()
    print(f"Generating synthetic GTFS for 23 Indian cities -> {a.out}")
    generate_dataset(a.out, seed=a.seed, dirty=not a.clean)
    print("Done.")
