from auto_shock_car.catalog import shock_map
from auto_shock_car.graphs import load_snapshot_model


def _has_edge(snapshot, source: str, target: str, edge_type: str) -> bool:
    return any(
        edge.source == source and edge.target == target and edge.edge_type == edge_type
        for edge in snapshot.edges
    )


def test_s05_ford_renesas_customer_edge_is_pre_shock(data_dir):
    snapshot = load_snapshot_model("S05", data_dir)
    shock = shock_map(str(data_dir))["S05"]
    assert _has_edge(snapshot, "F", "6723.T", "CUSTOMER_OF")
    edge = next(
        edge
        for edge in snapshot.edges
        if edge.source == "F" and edge.target == "6723.T" and edge.edge_type == "CUSTOMER_OF"
    )
    assert edge.evidence_date < shock.event_date
    assert edge.source_url.startswith("http")
    assert "Renesas" in edge.citation


def test_s09_magna_and_autoliv_ukraine_edges_are_pre_shock(data_dir):
    snapshot = load_snapshot_model("S09", data_dir)
    shock = shock_map(str(data_dir))["S09"]
    assert _has_edge(snapshot, "UA_HARNESS", "MGA", "SUPPLIES")
    assert _has_edge(snapshot, "MGA", "UA_HARNESS", "CUSTOMER_OF")
    assert _has_edge(snapshot, "UA_HARNESS", "ALV", "SUPPLIES")
    assert _has_edge(snapshot, "ALV", "UA_HARNESS", "CUSTOMER_OF")
    for edge in snapshot.edges:
        if edge.source in {"MGA", "ALV", "UA_HARNESS"} and edge.target in {"MGA", "ALV", "UA_HARNESS"}:
            if edge.edge_type in {"SUPPLIES", "CUSTOMER_OF"} and (
                "MGA" in {edge.source, edge.target} or "ALV" in {edge.source, edge.target}
            ):
                assert edge.evidence_date < shock.event_date


def test_s07_honda_noto_supplier_link_is_pre_shock(data_dir):
    snapshot = load_snapshot_model("S07", data_dir)
    shock = shock_map(str(data_dir))["S07"]
    assert _has_edge(snapshot, "NOTO_PARTS", "HMC", "SUPPLIES")
    assert _has_edge(snapshot, "HMC", "NOTO_PARTS", "CUSTOMER_OF")
    edge = next(
        edge
        for edge in snapshot.edges
        if edge.source == "HMC" and edge.target == "NOTO_PARTS" and edge.edge_type == "CUSTOMER_OF"
    )
    assert edge.evidence_date < shock.event_date
    assert "Honda" in edge.citation
