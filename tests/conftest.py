"""Synthetic fixtures so unit tests never hit Yahoo Finance."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_shock_car.calendar import HOLIDAYS, is_weekend
from auto_shock_car.catalog import load_tickers
from auto_shock_car.paths import find_data_dir


def _sessions(calendar: str, start: date, end: date) -> list[date]:
    holidays = HOLIDAYS.get(calendar, frozenset())
    days = []
    cursor = start
    while cursor <= end:
        if not is_weekend(cursor) and cursor not in holidays:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def write_synthetic_prices(dest: Path, start: date = date(2010, 1, 4), end: date = date(2025, 6, 30)) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    records = load_tickers(str(find_data_dir()))
    market_paths: dict[str, pd.Series] = {}

    # Shared factor paths by calendar so betas are recoverable.
    calendars = sorted({row.calendar for row in records})
    factor_returns: dict[str, pd.Series] = {}
    sector_returns: dict[str, pd.Series] = {}
    for calendar in calendars:
        sessions = _sessions(calendar, start, end)
        idx = pd.to_datetime(sessions)
        factor_returns[calendar] = pd.Series(rng.normal(0.0002, 0.01, size=len(idx)), index=idx)
        sector_returns[calendar] = pd.Series(rng.normal(0.0001, 0.012, size=len(idx)), index=idx)

    for record in records:
        listing = record.listing_start or start
        sessions = [d for d in _sessions(record.calendar, start, end) if d >= listing]
        if record.ticker == "CARZ":
            sessions = [d for d in sessions if d >= date(2011, 5, 10)]
        if record.ticker == "LIT":
            sessions = [d for d in sessions if d >= date(2010, 7, 23)]
        idx = pd.to_datetime(sessions)
        m = factor_returns[record.calendar].reindex(idx).fillna(0.0)
        s = sector_returns[record.calendar].reindex(idx).fillna(0.0)
        if record.group == "BENCHMARK":
            rets = (
                m
                if record.ticker == record.market_benchmark
                or record.ticker.startswith("^")
                or record.ticker == "000001.SS"
                else s
            )
            if record.ticker in {"CARZ", "XLI", "SOXX", "LIT"}:
                rets = 0.7 * m + 0.3 * s
        else:
            beta_m = 1.05
            beta_s = 0.35
            noise = rng.normal(0.0, 0.008, size=len(idx))
            rets = 0.0001 + beta_m * m + beta_s * s + noise
        prices = 100 * np.exp(np.cumsum(rets.to_numpy()))
        # Yahoo-style SPAC backfill for LCID / MP so the loader filter is testable.
        frame = pd.DataFrame(
            {"date": [d.isoformat() for d in sessions], "adj_close": prices, "close": prices, "ticker": record.ticker}
        )
        if record.post_spac_start_date is not None:
            spac_start = record.listing_start or start
            spac_sessions = [
                d for d in _sessions(record.calendar, spac_start, record.post_spac_start_date - timedelta(days=1))
            ]
            if spac_sessions:
                spac_prices = 10 + np.linspace(0, 0.4, len(spac_sessions))
                spac = pd.DataFrame(
                    {
                        "date": [d.isoformat() for d in spac_sessions],
                        "adj_close": spac_prices,
                        "close": spac_prices,
                        "ticker": record.ticker,
                    }
                )
                frame = pd.concat(
                    [spac, frame.loc[pd.to_datetime(frame["date"]).dt.date >= record.post_spac_start_date]],
                    ignore_index=True,
                )
        safe = record.ticker.replace("^", "IDX_")
        frame.to_csv(dest / f"{safe}.csv", index=False)
        market_paths[record.ticker] = pd.Series(prices, index=idx)
    return dest


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return find_data_dir()


@pytest.fixture(scope="session")
def fixture_price_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dest = tmp_path_factory.mktemp("fixture_prices")
    return write_synthetic_prices(dest)


@pytest.fixture
def synthetic_ols_panel() -> dict[str, pd.Series]:
    """Exact linear returns used to check CAR OLS math."""
    sessions = _sessions("US", date(2017, 1, 3), date(2018, 8, 31))
    idx = pd.to_datetime(sessions)
    rng = np.random.default_rng(3)
    market = pd.Series(rng.normal(0.0, 0.01, size=len(idx)), index=idx, name="mkt")
    sector = pd.Series(rng.normal(0.0, 0.012, size=len(idx)), index=idx, name="sec")
    firm = 0.0004 + 1.2 * market + 0.5 * sector
    firm.name = "firm"
    day0 = pd.Timestamp("2018-05-02")
    firm.loc[day0] = firm.loc[day0] - 0.03
    firm.loc[day0 + pd.Timedelta(days=1)] = firm.loc[day0 + pd.Timedelta(days=1)] - 0.01
    return {"firm": firm, "market": market, "sector": sector, "day0": day0}
