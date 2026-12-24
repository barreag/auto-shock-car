import math

from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.features import extract_pair_features, hop_distance, supply_hop_targets
from auto_shock_car.graphs import load_graph, undirected_supply_view


def test_hq_in_and_country_nodes_never_create_finite_supply_hop(data_dir):
    graph = load_graph("S03", data_dir=data_dir)
    view = undirected_supply_view(graph)
    assert "US" not in view
    assert "JP" not in view
    for u, v, data in graph.edges(data=True):
        if data.get("edge_type") != "HQ_IN":
            continue
        assert not view.has_edge(u, v)
    shock = shock_map(str(data_dir))["S03"]
    targets = supply_hop_targets(graph, shock)
    assert "US" not in targets
    dupont = hop_distance(view, "DD", targets)
    tesla = hop_distance(view, "TSLA", targets)
    assert math.isinf(dupont)
    assert math.isinf(tesla)


def test_s03_non_meridian_us_firms_have_no_finite_supply_hop(data_dir):
    graph = load_graph("S03", data_dir=data_dir)
    shock = shock_map(str(data_dir))["S03"]
    firms = ticker_map(str(data_dir))
    for ticker in ("DD", "TSLA"):
        features = extract_pair_features(graph, firms[ticker], shock)
        assert math.isinf(features["hop_distance"])
        assert features["hq_country_match"] == 1
    ford = extract_pair_features(graph, firms["F"], shock)
    assert ford["hop_distance"] <= 2
    assert ford["hq_country_match"] == 1


def test_s09_dupont_and_onsemi_do_not_reach_ukraine_through_us_ford_aptiv(data_dir):
    graph = load_graph("S09", data_dir=data_dir)
    shock = shock_map(str(data_dir))["S09"]
    view = undirected_supply_view(graph)
    targets = supply_hop_targets(graph, shock)
    assert "UA" not in targets
    assert "UA_HARNESS" in targets
    firms = ticker_map(str(data_dir))
    for ticker in ("DD", "ON"):
        features = extract_pair_features(graph, firms[ticker], shock)
        assert math.isinf(features["hop_distance"])
        assert math.isinf(hop_distance(view, ticker, ["UA", "UA_HARNESS"]))
        assert features["hq_country_match"] == 0
    aptiv = extract_pair_features(graph, firms["APTV"], shock)
    assert aptiv["hop_distance"] <= 2
