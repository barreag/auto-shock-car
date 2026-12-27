from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.features import FEATURE_COLUMNS, build_feature_table, extract_pair_features
from auto_shock_car.graphs import load_graph
from auto_shock_car.model import chronological_split, train_and_evaluate
from auto_shock_car.panel import build_panel
from auto_shock_car.prices import load_prices


def test_graph_features_for_renesas_fire(data_dir):
    graph = load_graph("S05", data_dir=data_dir)
    shock = shock_map(str(data_dir))["S05"]
    renesas = ticker_map(str(data_dir))["6723.T"]
    toyota = ticker_map(str(data_dir))["TM"]
    ford = ticker_map(str(data_dir))["F"]
    f_renesas = extract_pair_features(graph, renesas, shock)
    f_toyota = extract_pair_features(graph, toyota, shock)
    f_ford = extract_pair_features(graph, ford, shock)
    assert f_renesas["hop_distance"] == 0
    assert f_toyota["hop_distance"] <= 2
    assert f_ford["hop_distance"] <= 2
    assert f_toyota["hq_country_match"] == 1
    assert f_ford["hq_country_match"] == 0
    assert set(FEATURE_COLUMNS).issubset(f_toyota)
    assert f_renesas["reachable_flag"] == 1
    assert f_renesas["hop_distance_capped"] == 0
    assert f_renesas["inverse_hop_distance"] == 1


def test_event_grouped_split_never_mixes_a_shock():
    import pandas as pd

    panel = pd.DataFrame(
        {
            "shock_id": ["S03", "S03", "S10", "S07"],
            "split": ["train", "train", "val", "test"],
            "ticker": ["F", "TM", "F", "TM"],
        }
    )
    splits = chronological_split(panel)
    assert set(splits["train"]["shock_id"]) == {"S03"}
    assert set(splits["val"]["shock_id"]) == {"S10"}
    leaked = panel.copy()
    leaked.loc[1, "split"] = "val"
    try:
        chronological_split(leaked)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_end_to_end_baseline_on_fixture_panel(data_dir, fixture_price_dir):
    store = load_prices(data_dir=data_dir, offline=True, fixture_dir=fixture_price_dir)
    panel = build_panel(
        store,
        data_dir=data_dir,
        shock_ids=["S03", "S05", "S09", "S10", "S16", "S07", "S12"],
    )
    assert not panel.empty
    assert {"car_0_1", "car_0_5", "car_0_20", "hop_distance", "materiality_score"}.issubset(panel.columns)
    labeled = panel.dropna(subset=["car_0_5", "hop_distance"])
    assert labeled["split"].nunique() >= 2
    metrics, models = train_and_evaluate(labeled, target="car_0_5")
    assert {
        "zero",
        "train_mean",
        "train_median",
        "hop_distance",
        "ridge",
        "elastic_net",
        "hist_gradient_boosting",
        "quantile_boosting_50",
        "ridge_shrunk_zero",
        "ridge_shrunk_median",
    }.issubset(set(metrics["model_name"]))
    assert (metrics["mae"] >= 0).all()
    assert (metrics["rmse"] >= 0).all()
    per_event = metrics.dropna(subset=["shock_id"])
    assert not per_event.empty
    assert "ridge" in models


def test_feature_table_covers_anchor_and_non_anchor_shocks(data_dir):
    table = build_feature_table(data_dir=str(data_dir), shock_ids=["S03", "S13"])
    assert set(table["shock_id"]) == {"S03", "S13"}
    s03 = table.loc[table["shock_id"] == "S03"]
    assert (s03["ticker"] == "F").any()
    meridian_customers = s03.loc[s03["ticker"] == "F", "hop_distance"].iloc[0]
    assert meridian_customers <= 2
