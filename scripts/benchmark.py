"""Offline micro-benchmarks for graph features and log returns."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from auto_shock_car.features import build_feature_table
from auto_shock_car.graphs import available_graph_ids
from auto_shock_car.prices import log_returns


def main() -> None:
    prices = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(7).normal(0, 0.01, 100_000))))
    start = time.perf_counter()
    for _ in range(20):
        log_returns(prices)
    print(f"log_returns_100k_x20_s={time.perf_counter() - start:.3f}")
    start = time.perf_counter()
    table = build_feature_table(shock_ids=list(available_graph_ids()))
    print(f"feature_table_rows={len(table)}")
    print(f"feature_table_s={time.perf_counter() - start:.3f}")


if __name__ == "__main__":
    main()
