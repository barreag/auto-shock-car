"""Locate checked-in catalogs and the local price cache."""

from __future__ import annotations

import os
from pathlib import Path


def find_data_dir() -> Path:
    override = os.environ.get("AUTO_SHOCK_CAR_DATA")
    if override:
        path = Path(override).expanduser().resolve()
        if not (path / "tickers.csv").exists():
            raise FileNotFoundError(f"AUTO_SHOCK_CAR_DATA does not contain tickers.csv: {path}")
        return path

    search_roots = [Path.cwd(), *Path(__file__).resolve().parents]
    for root in search_roots:
        candidate = root / "data"
        if (candidate / "tickers.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find data/tickers.csv. Run from the repository root or set AUTO_SHOCK_CAR_DATA."
    )


def cache_dir(data_dir: Path | None = None) -> Path:
    root = data_dir or find_data_dir()
    path = root / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def graphs_dir(data_dir: Path | None = None) -> Path:
    root = data_dir or find_data_dir()
    return root / "graphs"


def edgar_cache_dir(data_dir: Path | None = None) -> Path:
    path = cache_dir(data_dir) / "edgar"
    path.mkdir(parents=True, exist_ok=True)
    return path
