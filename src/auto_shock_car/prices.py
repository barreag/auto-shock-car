"""Yahoo Finance daily adjusted-close loader with local cache and offline fixtures."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from auto_shock_car.calendar import EXCHANGE_TZ
from auto_shock_car.catalog import load_tickers, ticker_map
from auto_shock_car.paths import cache_dir, find_data_dir
from auto_shock_car.schemas import TickerRecord

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
USER_AGENT = "Mozilla/5.0 (compatible; auto-shock-car/0.1; research; +https://github.com/barreag/auto-shock-car)"
DEFAULT_START = date(2010, 1, 1)
DEFAULT_END = date(2026, 12, 24)


class PriceLoaderError(RuntimeError):
    """Raised when a Yahoo series is missing, empty, or unusable."""


def _unix(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def cache_path(ticker: str, cache_root: Path, fmt: str = "parquet") -> Path:
    safe = ticker.replace("^", "IDX_").replace("/", "_")
    suffix = ".parquet" if fmt == "parquet" else ".csv"
    return cache_root / f"{safe}{suffix}"


def _to_local_dates(timestamps: list[int], calendar: str) -> list[date]:
    tz = ZoneInfo(EXCHANGE_TZ.get(calendar, "UTC"))
    out: list[date] = []
    for ts in timestamps:
        local = datetime.fromtimestamp(int(ts), tz=UTC).astimezone(tz)
        out.append(local.date())
    return out


def parse_chart_payload(payload: dict, ticker: str, calendar: str) -> pd.DataFrame:
    chart = payload.get("chart") or {}
    error = chart.get("error")
    if error:
        raise PriceLoaderError(f"{ticker}: Yahoo error {error}")
    results = chart.get("result") or []
    if not results:
        raise PriceLoaderError(f"{ticker}: empty Yahoo chart result")
    result = results[0]
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    adj_block = (indicators.get("adjclose") or [{}])[0]
    quote_block = (indicators.get("quote") or [{}])[0]
    adj = adj_block.get("adjclose")
    close = quote_block.get("close")
    if not timestamps:
        raise PriceLoaderError(f"{ticker}: Yahoo returned 0 rows")
    if adj is None:
        adj = close
    if adj is None:
        raise PriceLoaderError(f"{ticker}: no close or adjusted-close series")
    dates = _to_local_dates(timestamps, calendar)
    frame = pd.DataFrame(
        {
            "date": dates,
            "adj_close": pd.to_numeric(pd.Series(adj), errors="coerce"),
            "close": pd.to_numeric(pd.Series(close if close is not None else adj), errors="coerce"),
        }
    )
    frame = frame.dropna(subset=["adj_close"]).drop_duplicates(subset=["date"], keep="last")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise PriceLoaderError(f"{ticker}: adjusted-close series is empty after cleaning")
    frame["ticker"] = ticker
    return frame


def fetch_yahoo_chart(
    ticker: str,
    calendar: str,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    session: requests.Session | None = None,
    retries: int = 4,
    pause_s: float = 0.6,
    timeout_s: float = 30.0,
) -> pd.DataFrame:
    sess = session or requests.Session()
    params: dict[str, str | int] = {
        "period1": _unix(start),
        "period2": _unix(end) + 86400,
        "interval": "1d",
        "events": "div,splits",
        "includeAdjustedClose": "true",
    }
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    last_error: Exception | None = None
    url = YAHOO_CHART_URL.format(ticker=ticker)
    for attempt in range(retries):
        try:
            response = sess.get(url, params=params, headers=headers, timeout=timeout_s)
            if response.status_code in {429, 500, 502, 503, 504}:
                raise PriceLoaderError(f"{ticker}: HTTP {response.status_code}")
            if response.status_code == 404:
                raise PriceLoaderError(f"{ticker}: HTTP 404, symbol missing or delisted")
            response.raise_for_status()
            payload = response.json()
            return parse_chart_payload(payload, ticker=ticker, calendar=calendar)
        except (requests.RequestException, PriceLoaderError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            time.sleep(pause_s * (2**attempt))
    raise PriceLoaderError(f"{ticker}: failed after {retries} attempts: {last_error}")


def write_cache(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    if path.suffix == ".csv":
        out.to_csv(path, index=False)
        write_cache_metadata(frame, path)
        return
    try:
        out.to_parquet(path, index=False)
    except (ImportError, ValueError):
        csv_path = path.with_suffix(".csv")
        out.to_csv(csv_path, index=False)
    write_cache_metadata(frame, path)


def read_cache(path: Path) -> pd.DataFrame:
    if path.exists() and path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif path.exists():
        frame = pd.read_csv(path)
    elif path.with_suffix(".csv").exists():
        frame = pd.read_csv(path.with_suffix(".csv"))
    elif path.with_suffix(".parquet").exists():
        frame = pd.read_parquet(path.with_suffix(".parquet"))
    else:
        raise FileNotFoundError(path)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame


def cache_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def write_cache_metadata(frame: pd.DataFrame, path: Path, *, source: str = "yahoo") -> dict:
    dates = pd.to_datetime(frame["date"]) if not frame.empty else pd.Series(dtype="datetime64[ns]")
    metadata = {
        "source": source,
        "rows": int(len(frame)),
        "start": None if dates.empty else str(dates.min().date()),
        "end": None if dates.empty else str(dates.max().date()),
        "written_at_utc": datetime.now(UTC).isoformat(),
    }
    meta_path = cache_metadata_path(path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def read_cache_metadata(path: Path) -> dict | None:
    meta_path = cache_metadata_path(path)
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_is_stale(frame: pd.DataFrame, *, end: date, max_age_days: int = 3) -> bool:
    if frame.empty:
        return True
    latest = pd.to_datetime(frame["date"]).max().date()
    return (end - latest).days > max_age_days


def merge_price_frames(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    merged = pd.concat([old, new], ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.date
    return merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def apply_spac_filter(frame: pd.DataFrame, record: TickerRecord) -> pd.DataFrame:
    """Drop SPAC-shell rows that Yahoo backfills under the post-merger ticker."""
    if record.post_spac_start_date is None:
        return frame
    cutoff = record.post_spac_start_date
    filtered = frame.loc[frame["date"] >= cutoff].copy()
    return filtered.reset_index(drop=True)


def load_fixture_prices(fixture_dir: Path) -> dict[str, pd.DataFrame]:
    prices: dict[str, pd.DataFrame] = {}
    for path in sorted(fixture_dir.glob("*")):
        if path.suffix not in {".csv", ".parquet"}:
            continue
        ticker = path.stem.replace("IDX_", "^")
        prices[ticker] = read_cache(path)
    if not prices:
        raise FileNotFoundError(f"No fixture prices in {fixture_dir}")
    return prices


class PriceStore:
    """In-memory daily price panel keyed by Yahoo ticker."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.frames = frames
        self._adj_close_cache: dict[str, pd.Series] = {}
        self._returns_cache: dict[str, pd.Series] = {}
        self._trading_dates_cache: dict[str, set[date]] = {}

    def get(self, ticker: str) -> pd.DataFrame:
        if ticker not in self.frames:
            raise KeyError(f"No prices loaded for {ticker}")
        return self.frames[ticker]

    def adj_close(self, ticker: str) -> pd.Series:
        if ticker not in self._adj_close_cache:
            frame = self.get(ticker)
            series = pd.Series(
                frame["adj_close"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(pd.to_datetime(frame["date"])).tz_localize(None),
            )
            series.name = ticker
            self._adj_close_cache[ticker] = series.sort_index()
        return self._adj_close_cache[ticker]

    def returns(self, ticker: str) -> pd.Series:
        if ticker not in self._returns_cache:
            self._returns_cache[ticker] = log_returns(self.adj_close(ticker)).dropna()
        return self._returns_cache[ticker]

    def trading_dates(self, ticker: str) -> set[date]:
        if ticker not in self._trading_dates_cache:
            frame = self.get(ticker)
            self._trading_dates_cache[ticker] = set(pd.to_datetime(frame["date"]).dt.date)
        return self._trading_dates_cache[ticker]


def load_prices(
    tickers: Iterable[str] | None = None,
    *,
    data_dir: Path | None = None,
    cache_root: Path | None = None,
    offline: bool = False,
    fixture_dir: Path | None = None,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    apply_spac: bool = True,
    pause_s: float = 0.6,
    refresh_stale: bool = False,
    max_age_days: int = 3,
    max_workers: int = 1,
) -> PriceStore:
    root = data_dir or find_data_dir()
    catalog = ticker_map(str(root))
    wanted = list(tickers) if tickers is not None else [row.ticker for row in load_tickers(str(root))]
    cache = cache_root or cache_dir(root)
    frames: dict[str, pd.DataFrame] = {}

    fixture_frames: dict[str, pd.DataFrame] = {}
    if fixture_dir is not None:
        fixture_frames = load_fixture_prices(fixture_dir)

    # Resolve cache/fixture first; only missing/stale tickers touch network.
    pending: dict[str, tuple[date, pd.DataFrame | None]] = {}
    for ticker in wanted:
        record = catalog.get(ticker)
        frame: pd.DataFrame | None = None
        if ticker in fixture_frames:
            frame = fixture_frames[ticker]
        else:
            try:
                frame = read_cache(cache_path(ticker, cache))
            except FileNotFoundError:
                frame = None
        if frame is not None and not (
            refresh_stale and ticker not in fixture_frames and cache_is_stale(frame, end=end, max_age_days=max_age_days)
        ):
            if apply_spac and record is not None:
                frame = apply_spac_filter(frame, record)
            frames[ticker] = frame.reset_index(drop=True)
            continue
        if offline:
            raise PriceLoaderError(f"{ticker}: offline mode requires cache or fixtures under {cache}")
        fetch_start = start
        if frame is not None and not frame.empty:
            latest = pd.to_datetime(frame["date"]).max().date()
            # Overlap a few sessions so adjusted-close revisions are captured.
            fetch_start = max(start, latest - pd.Timedelta(days=7).to_pytimedelta())
        pending[ticker] = (fetch_start, frame)

    if pending:
        semaphore = threading.Semaphore(max(1, max_workers))
        last_request = [0.0]
        lock = threading.Lock()

        def fetch_one(ticker: str) -> tuple[str, pd.DataFrame]:
            fetch_start, cached_frame = pending[ticker]
            record = catalog.get(ticker)
            calendar = record.calendar if record is not None else "US"
            with semaphore:
                if pause_s > 0:
                    with lock:
                        wait = pause_s - (time.monotonic() - last_request[0])
                        if wait > 0:
                            time.sleep(wait)
                        last_request[0] = time.monotonic()
                fetched = fetch_yahoo_chart(
                    ticker,
                    calendar=calendar,
                    start=fetch_start,
                    end=end,
                    session=requests.Session(),
                    pause_s=pause_s,
                )
            merged = merge_price_frames(cached_frame, fetched) if cached_frame is not None else fetched
            write_cache(merged, cache_path(ticker, cache))
            return ticker, merged

        if max_workers <= 1:
            fetched_rows = [fetch_one(ticker) for ticker in pending]
        else:
            fetched_rows = []
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(fetch_one, ticker) for ticker in pending]
                for future in as_completed(futures):
                    fetched_rows.append(future.result())
        for ticker, frame in fetched_rows:
            record = catalog.get(ticker)
            if apply_spac and record is not None:
                frame = apply_spac_filter(frame, record)
            frames[ticker] = frame.reset_index(drop=True)
    return PriceStore({ticker: frames[ticker] for ticker in wanted})


def log_returns(adj_close: pd.Series) -> pd.Series:
    prices = adj_close.astype(float)
    ratio = prices / prices.shift(1)
    values = np.where(ratio.to_numpy(dtype=float) > 0, ratio.to_numpy(dtype=float), np.nan)
    logged = pd.Series(np.log(values), index=adj_close.index, name=adj_close.name)
    return logged
