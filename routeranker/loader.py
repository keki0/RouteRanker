"""GTFS loading: folders, zip files, uploaded files, and multi-city datasets."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import BinaryIO, Mapping

import pandas as pd

REQUIRED = ["routes", "trips", "stop_times", "stops"]
OPTIONAL = ["calendar", "frequencies", "shapes", "calendar_dates"]
STOP_TIMES_COLS = ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"]


class GTFSError(ValueError):
    """Raised when a GTFS feed is missing required files/columns."""


def _read_csv(src, usecols=None) -> pd.DataFrame:
    df = pd.read_csv(src, dtype=str, encoding="utf-8-sig", skipinitialspace=True,
                     low_memory=False, keep_default_na=False, na_values=[""])
    df.columns = [c.strip() for c in df.columns]
    if usecols is not None:
        df = df[[c for c in usecols if c in df.columns]]
    return df


def _finalise(tables: dict, city: str) -> dict:
    missing = [t for t in REQUIRED if t not in tables]
    if missing:
        raise GTFSError(f"Missing required GTFS file(s): {', '.join(m + '.txt' for m in missing)}")
    for name, cols in {"routes": ["route_id"], "trips": ["route_id", "trip_id", "service_id"],
                       "stops": ["stop_id", "stop_lat", "stop_lon"],
                       "stop_times": ["trip_id", "stop_id", "stop_sequence"]}.items():
        absent = [c for c in cols if c not in tables[name].columns]
        if absent:
            raise GTFSError(f"{name}.txt is missing column(s): {', '.join(absent)}")
    tables["routes"]["city"] = city
    tables["stops"]["city"] = city
    return tables


def read_gtfs_dir(path: str | Path, city: str | None = None) -> dict:
    path = Path(path)
    city = city or path.name
    tables = {}
    for name in REQUIRED + OPTIONAL:
        f = path / f"{name}.txt"
        if f.exists():
            tables[name] = _read_csv(f, STOP_TIMES_COLS if name == "stop_times" else None)
    return _finalise(tables, city)


def read_gtfs_zip(src: str | Path | BinaryIO, city: str = "Uploaded feed") -> dict:
    tables = {}
    with zipfile.ZipFile(src) as zf:
        members = {Path(n).name: n for n in zf.namelist() if n.endswith(".txt")}
        for name in REQUIRED + OPTIONAL:
            if f"{name}.txt" in members:
                with zf.open(members[f"{name}.txt"]) as fh:
                    tables[name] = _read_csv(io.BytesIO(fh.read()),
                                             STOP_TIMES_COLS if name == "stop_times" else None)
    return _finalise(tables, city)


def read_gtfs_files(files: Mapping[str, bytes | BinaryIO], city: str = "Uploaded feed") -> dict:
    """``files`` maps file names (``routes.txt``...) to bytes or file-like objects."""
    tables = {}
    for fname, content in files.items():
        key = Path(fname).name.lower().removesuffix(".txt")
        if key in REQUIRED + OPTIONAL:
            buf = io.BytesIO(content) if isinstance(content, (bytes, bytearray)) else content
            tables[key] = _read_csv(buf, STOP_TIMES_COLS if key == "stop_times" else None)
    return _finalise(tables, city)


def concat_feeds(feeds: list[dict]) -> dict:
    """Merge several per-city feeds; namespace ids only if they would collide."""
    if len(feeds) == 1:
        return feeds[0]
    seen_routes, collide = set(), False
    for f in feeds:
        ids = set(f["routes"]["route_id"])
        collide |= bool(ids & seen_routes)
        seen_routes |= ids
    if collide:
        for f in feeds:
            ns = str(f["routes"]["city"].iloc[0]).lower().replace(" ", "_") + ":"
            for tname, cols in {"routes": ["route_id"], "trips": ["route_id", "trip_id", "service_id"],
                                "stops": ["stop_id"], "stop_times": ["trip_id", "stop_id"],
                                "calendar": ["service_id"], "frequencies": ["trip_id"]}.items():
                if tname in f:
                    for c in cols:
                        if c in f[tname].columns:
                            f[tname][c] = ns + f[tname][c].astype(str)
    out = {}
    for name in REQUIRED + OPTIONAL:
        parts = [f[name] for f in feeds if name in f]
        if parts:
            out[name] = pd.concat(parts, ignore_index=True)
    return out


def load_dataset(root: str | Path, verbose: bool = False) -> dict:
    """Load a single GTFS folder/zip OR a directory of per-city feeds."""
    root = Path(root)
    if root.is_file() and root.suffix == ".zip":
        return read_gtfs_zip(root, city=root.stem)
    if (root / "routes.txt").exists():
        return read_gtfs_dir(root)
    feeds = []
    for child in sorted(root.iterdir()):
        try:
            if child.is_dir() and (child / "routes.txt").exists():
                feeds.append(read_gtfs_dir(child))
            elif child.suffix == ".zip":
                feeds.append(read_gtfs_zip(child, city=child.stem))
        except GTFSError as exc:
            if verbose:
                print(f"  skipping {child.name}: {exc}")
    if not feeds:
        raise GTFSError(f"No GTFS feeds found under {root}")
    return concat_feeds(feeds)


def inventory(tables: dict) -> pd.DataFrame:
    rows = [{"file": f"{k}.txt", "rows": len(v), "columns": len(v.columns),
             "required": k in REQUIRED} for k, v in tables.items()]
    return pd.DataFrame(rows)
