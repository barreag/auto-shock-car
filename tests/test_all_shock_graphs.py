import math

import networkx as nx
import pytest

from auto_shock_car.catalog import firm_tickers, shock_map
from auto_shock_car.features import extract_pair_features, supply_hop_targets
from auto_shock_car.graphs import (
    assert_no_lookahead,
    load_graph,
    load_snapshot_model,
    undirected_supply_view,
    validate_snapshot,
)
from auto_shock_car.paths import graphs_dir


ALL_IDS = [f"S{i:02d}" for i in range(1, 18)]


def test_all_seventeen_snapshot_files_exist(data_dir):
    names = sorted(path.name for path in graphs_dir(data_dir).glob("S*.json"))
    assert names == [f"{shock_id}.json" for shock_id in ALL_IDS]


@pytest.mark.parametrize("shock_id", ALL_IDS)
def test_every_shock_snapshot_is_point_in_time(data_dir, shock_id):
    snapshot = load_snapshot_model(shock_id, data_dir)
    shock = shock_map(str(data_dir))[shock_id]
    assert snapshot.shock_id == shock_id
    assert snapshot.event_date == shock.event_date
    assert_no_lookahead(snapshot, shock)
    assert validate_snapshot(snapshot, shock) == []
    assert snapshot.edges
    for edge in snapshot.edges:
        assert edge.evidence_date < shock.event_date
        assert edge.source_url.startswith("http")


@pytest.mark.parametrize("shock_id", ALL_IDS)
def test_every_snapshot_has_non_country_targets_and_three_exposed_firms(data_dir, shock_id):
    graph = load_graph(shock_id, data_dir=data_dir)
    shock = shock_map(str(data_dir))[shock_id]
    targets = supply_hop_targets(graph, shock)
    non_country = [
        node
        for node in targets
        if node in graph and graph.nodes[node].get("node_type") != "country"
    ]
    assert non_country, f"{shock_id} has no non-country supply hop target"
    exposed = []
    for firm in firm_tickers(str(data_dir)):
        hop = extract_pair_features(graph, firm, shock)["hop_distance"]
        if hop != float("inf") and hop < 99:
            exposed.append(firm.ticker)
    assert len(exposed) >= 3, f"{shock_id} has only {len(exposed)} supply-exposed catalog firms: {exposed}"


@pytest.mark.parametrize("shock_id", ALL_IDS)
def test_hq_in_and_country_nodes_do_not_create_supply_hops(data_dir, shock_id):
    graph = load_graph(shock_id, data_dir=data_dir)
    shock = shock_map(str(data_dir))[shock_id]
    view = undirected_supply_view(graph)
    targets = supply_hop_targets(graph, shock)
    for node, data in graph.nodes(data=True):
        if data.get("node_type") == "country":
            assert node not in view
            assert node not in targets
    for u, v, data in graph.edges(data=True):
        if data.get("edge_type") == "HQ_IN":
            assert not view.has_edge(u, v)
    for firm in firm_tickers(str(data_dir)):
        hop = extract_pair_features(graph, firm, shock)["hop_distance"]
        if math.isinf(hop) or hop >= 99:
            continue
        reachable = any(
            firm.ticker == target
            or (firm.ticker in view and target in view and nx.has_path(view, firm.ticker, target))
            for target in targets
        )
        assert reachable, f"{shock_id} {firm.ticker} finite hop is not on the supply view"
