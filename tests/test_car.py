from datetime import date

import numpy as np
import pandas as pd

from auto_shock_car.car import (
    abnormal_returns,
    choose_sector_benchmark,
    fit_market_sector_ols,
    locate_day0_position,
    window_car,
)
from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.prices import PriceStore, load_prices
from auto_shock_car.car import compute_firm_car


def test_ols_recovers_known_betas_and_car(synthetic_ols_panel):
    firm = synthetic_ols_panel["firm"]
    market = synthetic_ols_panel["market"]
    sector = synthetic_ols_panel["sector"]
    day0 = synthetic_ols_panel["day0"]
    pos = locate_day0_position(firm, day0.date())
    alpha, beta_m, beta_s, resid, n_est = fit_market_sector_ols(
        firm.iloc[pos - 120 : pos - 9],
        market,
        sector,
    )
    assert n_est >= 80
    assert abs(alpha - 0.0004) < 1e-9
    assert abs(beta_m - 1.2) < 1e-9
    assert abs(beta_s - 0.5) < 1e-9
    ar = abnormal_returns(firm, market, sector, alpha, beta_m, beta_s)
    ar_pos = locate_day0_position(ar, day0.date())
    car_01 = window_car(ar, ar_pos, 0, 1)
    car_05 = window_car(ar, ar_pos, 0, 5)
    assert abs(car_01 - (-0.04)) < 1e-9
    assert abs(car_05 - (-0.04)) < 1e-9
    assert np.max(np.abs(resid)) < 1e-9


def test_carz_falls_back_to_xli_for_2011_shock(data_dir, fixture_price_dir):
    store = load_prices(
        data_dir=data_dir,
        offline=True,
        fixture_dir=fixture_price_dir,
    )
    firm = ticker_map(str(data_dir))["F"]
    shock = shock_map(str(data_dir))["S01"]
    sector, fallback = choose_sector_benchmark(firm, shock, store, date(2011, 3, 11))
    assert sector == "XLI"
    assert fallback is True
    obs = compute_firm_car(store, firm, shock)
    assert obs is not None
    assert obs.sector_benchmark == "XLI"
    assert obs.sector_fallback is True


def test_spac_estimation_window_excludes_lcid_before_despac(data_dir, fixture_price_dir):
    store = load_prices(
        tickers=["LCID", "^GSPC", "CARZ", "XLI"],
        data_dir=data_dir,
        offline=True,
        fixture_dir=fixture_price_dir,
        apply_spac=True,
    )
    firm = ticker_map(str(data_dir))["LCID"]
    # S04 estimation window would overlap the SPAC shell if rows were kept.
    shock = shock_map(str(data_dir))["S04"]
    obs = compute_firm_car(store, firm, shock, require_clean=True)
    assert obs is None
    # After enough post-SPAC history, a later shock is eligible.
    later = shock_map(str(data_dir))["S10"]
    later_obs = compute_firm_car(store, firm, later, require_clean=True)
    assert later_obs is not None
    assert later_obs.day0 >= date(2021, 7, 26)
