"""Market- and sector-adjusted cumulative abnormal returns."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from auto_shock_car.calendar import resolve_day0
from auto_shock_car.catalog import firm_tickers, shock_map
from auto_shock_car.prices import PriceStore
from auto_shock_car.schemas import CarObservation, ShockRecord, TickerRecord

ESTIMATION_START = -120
ESTIMATION_END = -10
EVENT_WINDOWS = ((0, 1), (0, 5), (0, 20))
CARZ_FALLBACK = "XLI"
MIN_ESTIMATION_OBS = 80


@dataclass(frozen=True)
class CarConfig:
    estimation_start: int = ESTIMATION_START
    estimation_end: int = ESTIMATION_END
    factor_model: Literal["market_sector", "market_only"] = "market_sector"
    winsorize_quantile: float | None = None
    exclude_overlap: bool = False
    min_estimation_obs: int = MIN_ESTIMATION_OBS

    def __post_init__(self) -> None:
        if self.estimation_start >= self.estimation_end:
            raise ValueError("estimation_start must be before estimation_end")
        if self.winsorize_quantile is not None and not 0 < self.winsorize_quantile < 0.5:
            raise ValueError("winsorize_quantile must be in (0, 0.5)")


class CarEngineError(RuntimeError):
    """Raised when a firm-event CAR cannot be estimated cleanly."""


def _as_date_index(series: pd.Series) -> pd.Series:
    out = series.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index()


def aligned_returns(store: PriceStore, ticker: str) -> pd.Series:
    return store.returns(ticker)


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
    config: CarConfig | None = None,
) -> tuple[str, bool]:
    cfg = config or CarConfig()
    preferred = firm.sector_benchmark or "CARZ"
    if preferred not in store.frames:
        preferred = "CARZ" if "CARZ" in store.frames else CARZ_FALLBACK
    try:
        sector_rets = aligned_returns(store, preferred)
        pos = locate_day0_position(sector_rets, day0)
        start = pos + cfg.estimation_start
        if start >= 0 and preferred in store.frames:
            window = sector_rets.iloc[start : pos + cfg.estimation_end + 1]
            if window.dropna().shape[0] >= cfg.min_estimation_obs:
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
    *,
    config: CarConfig | None = None,
) -> tuple[float, float, float, np.ndarray, int]:
    cfg = config or CarConfig()
    joined = pd.concat(
        [firm_rets.rename("y"), market_rets.rename("m"), sector_rets.rename("s")],
        axis=1,
        join="inner",
    ).dropna()
    if joined.shape[0] < cfg.min_estimation_obs:
        raise CarEngineError(f"Only {joined.shape[0]} overlapping estimation rows")
    y = joined["y"].to_numpy(dtype=float)
    if cfg.winsorize_quantile is not None:
        lo, hi = np.quantile(y, [cfg.winsorize_quantile, 1 - cfg.winsorize_quantile])
        y = np.clip(y, lo, hi)
    columns = [np.ones(joined.shape[0]), joined["m"].to_numpy(dtype=float)]
    if cfg.factor_model == "market_sector":
        columns.append(joined["s"].to_numpy(dtype=float))
    x = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    if cfg.factor_model == "market_only":
        coef = np.array([coef[0], coef[1], 0.0])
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
    config: CarConfig | None = None,
) -> CarObservation | None:
    cfg = config or CarConfig()
    if cfg.exclude_overlap and shock.overlap_flag:
        return None
    market_ticker = firm.market_benchmark
    if firm.ticker not in store.frames or market_ticker not in store.frames:
        return None

    firm_rets = aligned_returns(store, firm.ticker)
    market_rets = aligned_returns(store, market_ticker)
    trading = store.trading_dates(market_ticker)
    firm_sessions = store.trading_dates(firm.ticker)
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

    sector_ticker, sector_fallback = choose_sector_benchmark(firm, shock, store, day0, cfg)
    if sector_ticker not in store.frames:
        return None
    sector_rets = aligned_returns(store, sector_ticker)

    try:
        day0_pos = locate_day0_position(firm_rets, day0)
    except CarEngineError:
        return None

    est_lo = day0_pos + cfg.estimation_start
    est_hi = day0_pos + cfg.estimation_end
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
            config=cfg,
        )
        # Only estimation/placebo/event span is needed; avoid full-history joins.
        span_lo = max(0, day0_pos - 25)
        span_hi = min(len(firm_rets), day0_pos + 21)
        ar = abnormal_returns(
            firm_rets.iloc[span_lo:span_hi],
            market_rets,
            sector_rets,
            alpha,
            beta_m,
            beta_s,
        )
        ar_day0_pos = locate_day0_position(ar, day0)
        car_01 = window_car(ar, ar_day0_pos, 0, 1)
        car_05 = window_car(ar, ar_day0_pos, 0, 5)
        car_20 = window_car(ar, ar_day0_pos, 0, 20)
        placebo_1 = window_car(ar, ar_day0_pos, -20, -15)
        placebo_2 = window_car(ar, ar_day0_pos, -10, -5)
    except CarEngineError:
        return None

    sigma = float(np.std(resid, ddof=3)) if len(resid) > 3 else float("nan")
    scar = None if not np.isfinite(sigma) or sigma == 0 else car_20 / (sigma * np.sqrt(21))
    scar_5 = None if not np.isfinite(sigma) or sigma == 0 else car_05 / (sigma * np.sqrt(6))
    estimation_returns = firm_rets.iloc[est_lo : est_hi + 1].to_numpy(dtype=float)
    total_ss = float(np.sum((estimation_returns - estimation_returns.mean()) ** 2))
    estimation_r2 = None if total_ss == 0 else float(1.0 - np.sum(resid**2) / total_ss)
    pre_price = float(store.adj_close(firm.ticker).iloc[max(0, day0_pos - 1)])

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
        scar_0_5=None if scar_5 is None else float(scar_5),
        placebo_car_m20_m15=float(placebo_1),
        placebo_car_m10_m5=float(placebo_2),
        pre_event_volatility=float(sigma) if np.isfinite(sigma) else None,
        pre_event_mean_abs_return=float(np.mean(np.abs(estimation_returns))),
        pre_event_log_price=float(np.log(pre_price)) if pre_price > 0 else None,
        estimation_r2=estimation_r2,
        factor_model=cfg.factor_model,
        estimation_start=cfg.estimation_start,
        estimation_end=cfg.estimation_end,
    )


def build_car_panel(
    store: PriceStore,
    *,
    data_dir: str | None = None,
    shock_ids: list[str] | None = None,
    tickers: list[str] | None = None,
    require_clean: bool = True,
    config: CarConfig | None = None,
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
            obs = compute_firm_car(store, firm, shock, require_clean=require_clean, config=config)
            if obs is not None:
                rows.append(obs.model_dump())
    if not rows:
        return pd.DataFrame(columns=list(CarObservation.model_fields))
    return pd.DataFrame(rows)


def build_car_sensitivity(
    store: PriceStore,
    configs: dict[str, CarConfig],
    *,
    data_dir: str | None = None,
    shock_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Run named CAR configurations for robustness comparison."""
    frames = []
    for name, config in configs.items():
        frame = build_car_panel(store, data_dir=data_dir, shock_ids=shock_ids, config=config)
        if not frame.empty:
            frame = frame.assign(config_name=name)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
