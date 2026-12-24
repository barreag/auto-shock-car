from datetime import date

import pytest

from auto_shock_car.catalog import shock_map
from auto_shock_car.graphs import (
    ANCHOR_SHOCK_IDS,
    GraphLeakageError,
    assert_no_lookahead,
    load_anchor_graphs,
    load_graph,
    load_snapshot_model,
)
from auto_shock_car.schemas import GraphEdge, GraphSnapshot


def test_anchor_ids_match_catalog_dates(data_dir):
    shocks = shock_map(str(data_dir))
    assert ANCHOR_SHOCK_IDS == ("S03", "S05", "S09", "S10", "S07")
    assert shocks["S03"].event_date == date(2018, 5, 2)
    assert shocks["S05"].event_date == date(2021, 3, 19)
    assert shocks["S09"].event_date == date(2022, 2, 24)
    assert shocks["S10"].event_date == date(2023, 10, 20)
    assert shocks["S07"].event_date == date(2024, 1, 1)


@pytest.mark.parametrize("shock_id", ["S03", "S05", "S09", "S10", "S07"])
def test_snapshot_edges_strictly_predate_shock(data_dir, shock_id):
    snapshot = load_snapshot_model(shock_id, data_dir)
    shock = shock_map(str(data_dir))[shock_id]
    assert_no_lookahead(snapshot, shock)
    assert snapshot.edges
    for edge in snapshot.edges:
        assert edge.evidence_date < shock.event_date
        assert edge.edge_type in {"SUPPLIES", "CUSTOMER_OF", "OWNED_BY", "HQ_IN"}
        assert edge.source_url.startswith("http")
        assert 0.0 <= edge.confidence <= 1.0
    graph = load_graph(shock_id, data_dir=data_dir)
    assert graph.number_of_edges() >= len(snapshot.edges)
    for _, _, data in graph.edges(data=True):
        evidence = date.fromisoformat(data["evidence_date"])
        assert evidence < shock.event_date


def test_lookahead_edge_is_rejected(data_dir):
    snapshot = load_snapshot_model("S03", data_dir)
    leaked = snapshot.model_copy(deep=True)
    leaked.edges.append(
        GraphEdge(
            source="MERIDIAN",
            target="F",
            edge_type="SUPPLIES",
            evidence_date=date(2018, 5, 2),
            source_url="https://example.com/same-day",
            citation="same-day leak",
            confidence=0.9,
        )
    )
    with pytest.raises((GraphLeakageError, AssertionError)):
        assert_no_lookahead(leaked, shock_map(str(data_dir))["S03"])


def test_load_all_anchor_graphs(data_dir):
    graphs = load_anchor_graphs(data_dir)
    assert set(graphs) == set(ANCHOR_SHOCK_IDS)
    assert "MERIDIAN" in graphs["S03"]
    assert "6723.T" in graphs["S05"]
    assert "UA" in graphs["S09"]
    assert "CN_GRAPHITE" in graphs["S10"]
    assert "NOTO_PARTS" in graphs["S07"]
