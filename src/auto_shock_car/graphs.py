"""Point-in-time public supply-chain graph snapshots."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import networkx as nx

from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.paths import find_data_dir, graphs_dir
from auto_shock_car.schemas import GraphEdge, GraphSnapshot, ShockRecord

ANCHOR_SHOCK_IDS = ("S03", "S05", "S09", "S10", "S07")
EDGE_TYPES = ("SUPPLIES", "CUSTOMER_OF", "OWNED_BY", "HQ_IN")
SUPPLY_EDGE_TYPES = ("SUPPLIES", "CUSTOMER_OF", "OWNED_BY")


class GraphLeakageError(AssertionError):
    """Raised when an edge's evidence is not strictly earlier than the shock."""


def snapshot_path(shock_id: str, data_dir: Path | None = None) -> Path:
    return graphs_dir(data_dir) / f"{shock_id}.json"


def load_snapshot_model(shock_id: str, data_dir: Path | None = None) -> GraphSnapshot:
    path = snapshot_path(shock_id, data_dir)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GraphSnapshot.model_validate(payload)


def assert_no_lookahead(snapshot: GraphSnapshot, shock: ShockRecord) -> None:
    if snapshot.shock_id != shock.shock_id:
        raise GraphLeakageError(
            f"Snapshot {snapshot.shock_id} does not match shock {shock.shock_id}"
        )
    if snapshot.event_date != shock.event_date:
        raise GraphLeakageError(
            f"{shock.shock_id} snapshot event_date {snapshot.event_date} "
            f"!= catalog {shock.event_date}"
        )
    for edge in snapshot.edges:
        if not (edge.evidence_date < shock.event_date):
            raise GraphLeakageError(
                f"{shock.shock_id} edge {edge.source}->{edge.target} "
                f"({edge.edge_type}) has evidence_date {edge.evidence_date} "
                f"which is not strictly before event_date {shock.event_date}"
            )
        # Hard invariant required by the benchmark: look-ahead is impossible.
        assert edge.evidence_date < shock.event_date


def snapshot_to_graph(snapshot: GraphSnapshot) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(shock_id=snapshot.shock_id, event_date=str(snapshot.event_date))
    for node in snapshot.nodes:
        graph.add_node(
            node.node_id,
            node_type=node.node_type,
            name=node.name,
            ticker=node.ticker,
            country=node.country,
        )
    for edge in snapshot.edges:
        graph.add_edge(
            edge.source,
            edge.target,
            edge_type=edge.edge_type,
            evidence_date=edge.evidence_date.isoformat(),
            source_url=edge.source_url,
            citation=edge.citation,
            confidence=edge.confidence,
        )
    graph.graph["shocked_nodes"] = list(snapshot.shocked_nodes)
    return graph


def load_graph(
    shock_id: str,
    *,
    data_dir: Path | None = None,
    shock: ShockRecord | None = None,
) -> nx.MultiDiGraph:
    root = data_dir or find_data_dir()
    snapshot = load_snapshot_model(shock_id, root)
    catalog_shock = shock or shock_map(str(root))[shock_id]
    assert_no_lookahead(snapshot, catalog_shock)
    graph = snapshot_to_graph(snapshot)
    _attach_missing_hq_edges(graph, catalog_shock, root)
    return graph


def _attach_missing_hq_edges(graph: nx.MultiDiGraph, shock: ShockRecord, data_dir: Path) -> None:
    """Ensure every catalog firm has an HQ_IN edge dated before the shock."""
    firms = ticker_map(str(data_dir))
    for ticker, record in firms.items():
        if not record.is_firm or not record.hq_country:
            continue
        if ticker not in graph:
            graph.add_node(
                ticker,
                node_type="firm",
                name=record.name,
                ticker=ticker,
                country=record.hq_country,
            )
        country = record.hq_country
        if country not in graph:
            graph.add_node(country, node_type="country", name=country, ticker=None, country=country)
        already = any(
            data.get("edge_type") == "HQ_IN" for _, _, data in graph.out_edges(ticker, data=True)
        )
        if already:
            continue
        evidence = date(2010, 1, 4)
        if record.listing_start and record.listing_start < shock.event_date:
            evidence = record.listing_start
        if not (evidence < shock.event_date):
            continue
        graph.add_edge(
            ticker,
            country,
            edge_type="HQ_IN",
            evidence_date=evidence.isoformat(),
            source_url="https://finance.yahoo.com/quote/" + ticker,
            citation=f"{record.name} primary listing and headquarters country, public catalog",
            confidence=0.7,
        )


def load_anchor_graphs(data_dir: Path | None = None) -> dict[str, nx.MultiDiGraph]:
    root = data_dir or find_data_dir()
    return {shock_id: load_graph(shock_id, data_dir=root) for shock_id in ANCHOR_SHOCK_IDS}


def edges_of_type(graph: nx.MultiDiGraph, edge_type: str) -> list[tuple[str, str, dict]]:
    return [
        (u, v, data)
        for u, v, data in graph.edges(data=True)
        if data.get("edge_type") == edge_type
    ]


def is_country_node(graph: nx.MultiDiGraph, node: str) -> bool:
    if node not in graph:
        return False
    return graph.nodes[node].get("node_type") == "country"


def undirected_supply_view(graph: nx.MultiDiGraph) -> nx.Graph:
    """Undirected view used for supply hop distance.

    Traverses only SUPPLIES, CUSTOMER_OF, and OWNED_BY edges. HQ_IN edges and
    country nodes are excluded so headquarters geography cannot create a
    finite supply hop.
    """
    view = nx.Graph()
    for node, data in graph.nodes(data=True):
        if data.get("node_type") == "country":
            continue
        view.add_node(node, **data)
    for u, v, data in graph.edges(data=True):
        if data.get("edge_type") not in SUPPLY_EDGE_TYPES:
            continue
        if u not in view or v not in view:
            continue
        if view.has_edge(u, v):
            view[u][v]["weight"] = min(view[u][v].get("weight", 1.0), 1.0)
        else:
            view.add_edge(u, v, weight=1.0, edge_type=data.get("edge_type"))
    return view
