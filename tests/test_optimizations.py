from datetime import date

import numpy as np
import pandas as pd
import pytest

from auto_shock_car.car import CarConfig
from auto_shock_car.edgar import (
    assert_no_receipt_feature_columns,
    evaluate_extractor_golden_set,
    filter_new_filings,
)
from auto_shock_car.evaluation import (
    event_bootstrap_mae_difference,
    event_sign_rank_tests,
    optimal_shrinkage,
    prediction_metrics,
)
from auto_shock_car.features import build_feature_table, validate_external_features
from auto_shock_car.graphs import available_graph_ids, graph_coverage_report
from auto_shock_car.model import select_hyperparameters_loeo
from auto_shock_car.prices import cache_is_stale, log_returns, merge_price_frames
from auto_shock_car.schemas import EdgarFilingRef
from auto_shock_car.validation import validate_catalogs


def test_graph_coverage_and_validation(data_dir):
    assert set(available_graph_ids(data_dir)) >= {"S11", "S12", "S13", "S16", "S17"}
    report = graph_coverage_report(data_dir)
    assert sum(row["has_graph"] for row in report) == 17
    assert validate_catalogs(data_dir)["valid"] is True
    missing = {row["shock_id"] for row in report if not row["has_graph"]}
    assert missing == set()


def test_exposure_and_taxonomy_features(data_dir):
    table = build_feature_table(data_dir=str(data_dir), shock_ids=["S13", "S16"])
    vw = table.loc[(table.shock_id == "S13") & (table.ticker == "VOW3.DE")].iloc[0]
    assert vw.direct_exposure_weight == pytest.approx(0.8)
    assert vw.signed_exposure_weight < 0
    assert vw.mode_geopolitical == 1
    ford = table.loc[(table.shock_id == "S16") & (table.ticker == "F")].iloc[0]
    assert ford.direct_exposure_weight == 1
    assert ford.mode_labor_x_reachable == 1
    gm = table.loc[(table.shock_id == "S16") & (table.ticker == "GM")].iloc[0]
    assert gm.direct_exposure_weight == 1
    assert gm.reachable_flag == 1


def test_external_feature_leakage_guard(data_dir):
    from auto_shock_car.catalog import shock_map

    shock = shock_map(str(data_dir))["S16"]
    with pytest.raises(ValueError):
        validate_external_features({"evidence_date": "2023-09-15", "leverage_ratio": 2.0}, shock)
    assert validate_external_features({"evidence_date": "2023-09-14", "leverage_ratio": 2.0}, shock) == {
        "leverage_ratio": 2.0
    }


def test_event_inference_and_metrics():
    frame = pd.DataFrame(
        {
            "shock_id": ["A", "A", "B", "B", "C", "C"],
            "y": [-0.05, 0.01, -0.04, 0.02, -0.03, 0.0],
            "pred": [-0.04, 0.0, -0.03, 0.01, -0.02, 0.0],
            "base": [0.0] * 6,
        }
    )
    boot = event_bootstrap_mae_difference(frame, prediction="pred", baseline="base", target="y", n_boot=200)
    assert boot["n_events"] == 3
    assert boot["mean_difference"] < 0
    tests = event_sign_rank_tests(frame, prediction="pred", baseline="base", target="y")
    assert tests["wins"] == 3
    metrics = prediction_metrics(frame.y.to_numpy(), frame.pred.to_numpy(), top_k=2)
    assert metrics["downside_topk_precision"] == 1
    assert 0 <= optimal_shrinkage(frame.y.to_numpy(), frame.pred.to_numpy()) <= 1


def test_price_cache_helpers_and_vector_log():
    old = pd.DataFrame({"date": [date(2024, 1, 1)], "adj_close": [100.0]})
    new = pd.DataFrame({"date": [date(2024, 1, 1), date(2024, 1, 2)], "adj_close": [101.0, 102.0]})
    merged = merge_price_frames(old, new)
    assert merged.adj_close.tolist() == [101.0, 102.0]
    assert cache_is_stale(merged, end=date(2024, 1, 10), max_age_days=3)
    returns = log_returns(pd.Series([100.0, 110.0, -1.0]))
    assert returns.iloc[1] == pytest.approx(np.log(1.1))
    assert np.isnan(returns.iloc[2])


def test_car_config_validation():
    with pytest.raises(ValueError):
        CarConfig(estimation_start=-10, estimation_end=-120)
    assert CarConfig(factor_model="market_only", exclude_overlap=True).exclude_overlap


def test_loeo_selection_and_edgar_hooks():
    rows = []
    for event in range(4):
        for firm in range(8):
            rows.append(
                {
                    "shock_id": f"S{event}",
                    "split": "train",
                    "reachable_flag": firm % 2,
                    "car_0_5": -0.02 * (firm % 2),
                }
            )
    selected = select_hyperparameters_loeo(pd.DataFrame(rows), feature_columns=["reachable_flag"])
    assert set(selected) == {"ridge_alpha", "elastic_alpha"}
    filing = EdgarFilingRef(
        ticker="F",
        cik="37996",
        form_type="10-Q",
        accession_number="0000037996-24-000001",
        filing_date=date(2024, 2, 1),
        filing_url="https://www.sec.gov/example",
    )
    assert filter_new_filings([filing], {filing.accession_number}) == []
    score = evaluate_extractor_golden_set(
        [
            {
                "text": "Production cut due to parts shortage.",
                "filing": filing,
                "expected_impact_types": {"production_cut", "parts_shortage"},
            }
        ]
    )
    assert score["recall"] == 1
    with pytest.raises(ValueError):
        assert_no_receipt_feature_columns(["reachable_flag", "impact_type"])
