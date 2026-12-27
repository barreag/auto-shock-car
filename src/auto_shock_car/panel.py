"""Join CAR labels with graph features into a modeling panel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from auto_shock_car.car import CarConfig, build_car_panel
from auto_shock_car.features import ExternalFeatureHook, build_feature_table
from auto_shock_car.prices import PriceStore, load_prices


def build_panel(
    store: PriceStore | None = None,
    *,
    data_dir: Path | None = None,
    offline: bool = False,
    fixture_dir: Path | None = None,
    shock_ids: list[str] | None = None,
    car_config: CarConfig | None = None,
    external_hook: ExternalFeatureHook | None = None,
) -> pd.DataFrame:
    root = data_dir
    data_key = str(root) if root is not None else None
    prices = store or load_prices(
        data_dir=root,
        offline=offline,
        fixture_dir=fixture_dir,
    )
    labels = build_car_panel(prices, data_dir=data_key, shock_ids=shock_ids, config=car_config)
    features = build_feature_table(data_dir=data_key, shock_ids=shock_ids, external_hook=external_hook)
    if labels.empty:
        merged = features.copy()
        for col in (
            "car_0_1",
            "car_0_5",
            "car_0_20",
            "day0",
            "holiday_delayed",
            "beta_market",
            "beta_sector",
            "pre_event_volatility",
            "pre_event_mean_abs_return",
            "pre_event_log_price",
            "estimation_r2",
            "scar_0_5",
            "placebo_car_m20_m15",
            "placebo_car_m10_m5",
        ):
            merged[col] = pd.NA
        return merged
    merged = labels.merge(features, on=["shock_id", "ticker", "group", "split"], how="left")
    return merged
