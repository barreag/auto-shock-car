"""Load and validate the checked-in ticker and shock catalogs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from auto_shock_car.paths import find_data_dir
from auto_shock_car.schemas import ShockRecord, TickerRecord


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str).fillna("")


@lru_cache(maxsize=4)
def load_tickers(data_dir: str | None = None) -> tuple[TickerRecord, ...]:
    root = Path(data_dir) if data_dir else find_data_dir()
    frame = _read_csv(root / "tickers.csv")
    records = tuple(TickerRecord.model_validate(row) for row in frame.to_dict(orient="records"))
    firms = [r for r in records if r.is_firm]
    benches = [r for r in records if not r.is_firm]
    if len(firms) != 57:
        raise ValueError(f"Expected 57 firms, found {len(firms)}")
    if len(benches) != 11:
        raise ValueError(f"Expected 11 benchmarks, found {len(benches)}")
    tickers = [r.ticker for r in records]
    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate tickers in catalog")
    return records


@lru_cache(maxsize=4)
def load_shocks(data_dir: str | None = None) -> tuple[ShockRecord, ...]:
    root = Path(data_dir) if data_dir else find_data_dir()
    frame = _read_csv(root / "shocks.csv")
    records = tuple(ShockRecord.model_validate(row) for row in frame.to_dict(orient="records"))
    if len(records) != 17:
        raise ValueError(f"Expected 17 shocks, found {len(records)}")
    ids = [r.shock_id for r in records]
    if ids != [f"S{i:02d}" for i in range(1, 18)]:
        raise ValueError(f"Shock ids must be S01..S17 in order, got {ids}")
    return records


def ticker_map(data_dir: str | None = None) -> dict[str, TickerRecord]:
    return {row.ticker: row for row in load_tickers(data_dir)}


def shock_map(data_dir: str | None = None) -> dict[str, ShockRecord]:
    return {row.shock_id: row for row in load_shocks(data_dir)}


def firm_tickers(data_dir: str | None = None) -> list[TickerRecord]:
    return [row for row in load_tickers(data_dir) if row.is_firm]


def benchmark_tickers(data_dir: str | None = None) -> list[TickerRecord]:
    return [row for row in load_tickers(data_dir) if not row.is_firm]
