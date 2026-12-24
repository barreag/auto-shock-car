"""Market- and sector-adjusted cumulative abnormal returns."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from auto_shock_car.calendar import resolve_day0, trading_dates_from_index
from auto_shock_car.catalog import firm_tickers, shock_map
from auto_shock_car.prices import PriceStore, log_returns
from auto_shock_car.schemas import CarObservation, ShockRecord, TickerRecord

ESTIMATION_START = -120
ESTIMATION_END = -10
EVENT_WINDOWS = ((0, 1), (0, 5), (0, 20))
CARZ_FALLBACK = "XLI"
MIN_ESTIMATION_OBS = 80


class CarEngineError(RuntimeError):
    """Raised when a firm-event CAR cannot be estimated cleanly."""


def _as_date_index(series: pd.Series) -> pd.Series:
    out = series.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index()


def aligned_returns(store: PriceStore, ticker: str) -> pd.Series:
    return log_returns(_as_date_index(store.adj_close(ticker))).dropna()


def session_offset_index(returns: pd.Series, day0: date) -> pd.DatetimeIndex:
    idx = pd.to_datetime(returns.index)
    day0_ts = pd.Timestamp(day0)
    if day0_ts not in idx:
        # Use the first available session on or after the mapped Day 0.
        later = idx[idx >= day0_ts]
        if later.empty:
            raise CarEngineError(f"No session on or after Day 0 {day0}")
        day0_ts = later[0]
    return idx


def locate_day0_position(returns: pd.Series, day0: date) -> int:
    idx = pd.to_datetime(returns.index)
    day0_ts = pd.Timestamp(day0)
    matches = np.where(idx.normalize() == day0_ts)[0]
    if len(matches):
        return int(matches[0])
    later = np.where(idx.normalize() >= day0_ts)[0]
    if len(later) == 0:
        raise CarEngineError(f"Day 0 {day0} is after the last available return")
    return int(later[0])


def choose_sector_benchmark(
    firm: TickerRecord,
    shock: ShockRecord,
    store: PriceStore,
    day0: date,
) -> tuple[str, bool]:
    preferred = firm.sector_benchmark or "CARZ"
    if preferred not in store.frames:
        preferred = "CARZ" if "CARZ" in store.frames else CARZ_FALLBACK
    try:
        sector_rets = aligned_returns(store, preferred)
        pos = locate_day0_position(sector_rets, day0)
        start = pos + ESTIMATION_START
        if start >= 0 and preferred in store.frames:
            window = sector_rets.iloc[start : pos + ESTIMATION_END + 1]
            if window.dropna().shape[0] >= MIN_ESTIMATION_OBS:
                return preferred, False
    except (CarEngineError, KeyError):
        pass
    if CARZ_FALLBACK in store.frames:
        return CARZ_FALLBACK, preferred != CARZ_FALLBACK
    return firm.market_benchmark, True


def estimation_overlaps_spac(firm: TickerRecord, estimation_dates: pd.DatetimeIndex) -> bool:
    if firm.post_spac_start_date is None or estimation_dates.empty:
        return False
    first = estimation_dates.min().date()
    return first < firm.post_spac_start_date


def fit_market_sector_ols(
    firm_rets: pd.Series,
    market_rets: pd.Series,
    sector_rets: pd.Series,
) -> tuple[float, float, float, np.ndarray, int]:
    joined = pd.concat(
        [firm_rets.rename("y"), market_rets.rename("m"), sector_rets.rename("s")],
        axis=1,
        join="inner",
    ).dropna()
    if joined.shape[0] < MIN_ESTIMATION_OBS:
        raise CarEngineError(f"Only {joined.shape[0]} overlapping estimation rows")
    y = joined["y"].to_numpy(dtype=float)
    x = np.column_stack(
        [
            np.ones(joined.shape[0]),
            joined["m"].to_numpy(dtype=float),
            joined["s"].to_numpy(dtype=float),
        ]
    )
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coef
    resid = y - fitted
    return float(coef[0]), float(coef[1]), float(coef[2]), resid, int(joined.shape[0])


def abnormal_returns(
    firm_rets: pd.Series,
    market_rets: pd.Series,
    sector_rets: pd.Series,
    alpha: float,
    beta_m: float,
    beta_s: float,
) -> pd.Series:
    joined = pd.concat(
        [firm_rets.rename("y"), market_rets.rename("m"), sector_rets.rename("s")],
        axis=1,
        join="inner",
    ).dropna()
    expected = alpha + beta_m * joined["m"] + beta_s * joined["s"]
    ar = joined["y"] - expected
    ar.name = "ar"
    return ar


def window_car(ar: pd.Series, day0_pos: int, start: int, end: int) -> float:
    lo = day0_pos + start
    hi = day0_pos + end
    if lo < 0 or hi >= len(ar):
        raise CarEngineError(f"Event window [{start},{end}] exceeds available abnormal returns")
    return float(ar.iloc[lo : hi + 1].sum())


def compute_firm_car(
    store: PriceStore,
    firm: TickerRecord,
    shock: ShockRecord,
    *,
    require_clean: bool = True,
) -> CarObservation | None:
    market_ticker = firm.market_benchmark
    if firm.ticker not in store.frames or market_ticker not in store.frames:
        return None

    firm_rets = aligned_returns(store, firm.ticker)
    market_rets = aligned_returns(store, market_ticker)
    trading = trading_dates_from_index(store.adj_close(market_ticker).index)
    # Prefer the firm's own sessions when the listing calendar matches.
    firm_sessions = trading_dates_from_index(store.adj_close(firm.ticker).index)
    try:
        day0_info = resolve_day0(
            firm.calendar,
            shock.event_timestamp_utc,
            trading_dates=firm_sessions or trading,
        )
    except RuntimeError:
        return None
    day0 = day0_info.day0
    if (day0 - shock.event_date).days > 7:
        return None
    if firm.operating_start and day0 < firm.operating_start:
        return None

    sector_ticker, sector_fallback = choose_sector_benchmark(firm, shock, store, day0)
    if sector_ticker not in store.frames:
        return None
    sector_rets = aligned_returns(store, sector_ticker)

    try:
        day0_pos = locate_day0_position(firm_rets, day0)
    except CarEngineError:
        return None

    est_lo = day0_pos + ESTIMATION_START
    est_hi = day0_pos + ESTIMATION_END
    event_hi = day0_pos + 20
    if est_lo < 0 or event_hi >= len(firm_rets):
        return None

    estimation_index = firm_rets.index[est_lo : est_hi + 1]
    if require_clean and estimation_overlaps_spac(firm, pd.to_datetime(estimation_index)):
        return None

    try:
        alpha, beta_m, beta_s, resid, n_est = fit_market_sector_ols(
            firm_rets.iloc[est_lo : est_hi + 1],
            market_rets,
            sector_rets,
        )
        ar = abnormal_returns(firm_rets, market_rets, sector_rets, alpha, beta_m, beta_s)
        ar_day0_pos = locate_day0_position(ar, day0)
        car_01 = window_car(ar, ar_day0_pos, 0, 1)
        car_05 = window_car(ar, ar_day0_pos, 0, 5)
        car_20 = window_car(ar, ar_day0_pos, 0, 20)
    except CarEngineError:
        return None

    sigma = float(np.std(resid, ddof=3)) if len(resid) > 3 else float("nan")
    scar = None if not np.isfinite(sigma) or sigma == 0 else car_20 / (sigma * np.sqrt(21))

    return CarObservation(
        shock_id=shock.shock_id,
        ticker=firm.ticker,
        group=firm.group,
        split=shock.split,
        calendar=firm.calendar,
        currency=firm.currency,
        day0=day0,
        holiday_delayed=day0_info.holiday_delayed,
        overlap_flag=shock.overlap_flag,
        market_benchmark=market_ticker,
        sector_benchmark=sector_ticker,
        sector_fallback=sector_fallback,
        n_estimation=n_est,
        alpha=alpha,
        beta_market=beta_m,
        beta_sector=beta_s,
        car_0_1=car_01,
        car_0_5=car_05,
        car_0_20=car_20,
        scar_0_20=None if scar is None else float(scar),
    )


def build_car_panel(
    store: PriceStore,
    *,
    data_dir: str | None = None,
    shock_ids: list[str] | None = None,
    tickers: list[str] | None = None,
    require_clean: bool = True,
) -> pd.DataFrame:
    shocks = shock_map(data_dir)
    firms = firm_tickers(data_dir)
    if tickers is not None:
        wanted = set(tickers)
        firms = [f for f in firms if f.ticker in wanted]
    selected = [shocks[sid] for sid in (shock_ids or list(shocks))]
    rows: list[dict] = []
    for shock in selected:
        for firm in firms:
            obs = compute_firm_car(store, firm, shock, require_clean=require_clean)
            if obs is not None:
                rows.append(obs.model_dump())
    if not rows:
        return pd.DataFrame(columns=list(CarObservation.model_fields))
    return pd.DataFrame(rows)
