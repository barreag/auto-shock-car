"""GM catalog entry and the second sparse-graph pass (S01/S02/S04/S06/S08/S14/S15)."""

from __future__ import annotations

import pytest

from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.features import build_feature_table
from auto_shock_car.graphs import assert_no_lookahead, load_graph, load_snapshot_model, validate_snapshot
from auto_shock_car.validation import validate_catalogs

NEW_GRAPHS = {
    "S01": {"TM", "7201.T", "6902.T", "6723.T"},
    "S02": {"TM", "HMC", "7201.T", "6902.T", "7259.T"},
    "S04": {"LYB", "BAS.DE", "GT", "TM", "GM", "TXN"},
    "S06": {"TM", "7201.T", "6902.T", "7259.T", "7270.T", "HMC"},
    "S08": {"TSLA", "TM", "6752.T"},
    "S14": {"ON", "STM", "NXPI", "IFX.DE", "TXN", "ADI", "APH", "GT"},
    "S15": {"TSLA", "VOW3.DE", "GM", "300750.SZ", "BAS.DE", "MGA", "VC", "LEA", "APTV"},
}
EXPOSURE_TYPES = {"EXPOSED_TO", "DEPENDS_ON_ROUTE", "SUBJECT_TO_POLICY"}


@pytest.mark.parametrize("shock_id", sorted(NEW_GRAPHS))
def test_new_sparse_graph_evidence_and_exposure(data_dir, shock_id):
    shock = shock_map(str(data_dir))[shock_id]
    snapshot = load_snapshot_model(shock_id, data_dir)
    assert_no_lookahead(snapshot, shock)
    assert validate_snapshot(snapshot, shock) == []
    assert all(edge.evidence_date < shock.event_date for edge in snapshot.edges)
    exposed = {e.source for e in snapshot.edges if e.edge_type in EXPOSURE_TYPES}
    assert exposed == NEW_GRAPHS[shock_id]
    for edge in snapshot.edges:
        if edge.edge_type in EXPOSURE_TYPES:
            assert edge.target in snapshot.shocked_nodes
            assert edge.sign == -1
            assert edge.exposure_weight is not None and 0.0 < edge.exposure_weight <= 1.0
            assert "judgmental" in edge.citation or "measured" in edge.citation
    # Every catalog firm is a scored node with an HQ edge; shocked node is reachable.
    firms = {r.ticker for r in ticker_map(str(data_dir)).values() if r.is_firm}
    assert len(firms) == 58
    assert firms <= {node.node_id for node in snapshot.nodes}
    graph = load_graph(shock_id, data_dir=data_dir)
    for node in snapshot.shocked_nodes:
        assert node in graph


def test_gm_scored_everywhere(data_dir):
    gm = ticker_map(str(data_dir))["GM"]
    assert gm.is_firm and gm.group == "OEM" and gm.exchange == "NYSE" and gm.hq_country == "US"
    result = validate_catalogs(data_dir)
    assert result["valid"] is True
    assert result["firms"] == 58
    assert result["graphs"] == 17
    table = build_feature_table(data_dir=str(data_dir), shock_ids=["S04", "S15", "S16"])
    gm_rows = table[table.ticker == "GM"].set_index("shock_id")
    assert gm_rows.loc["S16", "direct_exposure_weight"] == 1
    assert gm_rows.loc["S04", "direct_exposure_weight"] == pytest.approx(0.8)
    assert gm_rows.loc["S15", "direct_exposure_weight"] == pytest.approx(0.4)
    tesla_s15 = table.loc[(table.shock_id == "S15") & (table.ticker == "TSLA")].iloc[0]
    assert tesla_s15.direct_exposure_weight == pytest.approx(0.517)
