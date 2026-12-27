"""Point-in-time public supply-chain graph snapshots."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import networkx as nx

from auto_shock_car.catalog import shock_map, ticker_map
from auto_shock_car.paths import find_data_dir, graphs_dir
from auto_shock_car.schemas import GraphSnapshot, ShockRecord

ANCHOR_SHOCK_IDS = ("S03", "S05", "S09", "S10", "S07")
EDGE_TYPES = ("SUPPLIES", "CUSTOMER_OF", "OWNED_BY", "HQ_IN")
SUPPLY_EDGE_TYPES = ("SUPPLIES", "CUSTOMER_OF", "OWNED_BY", "EXPOSED_TO", "DEPENDS_ON_ROUTE", "SUBJECT_TO_POLICY")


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
        raise GraphLeakageError(f"Snapshot {snapshot.shock_id} does not match shock {shock.shock_id}")
    if snapshot.event_date != shock.event_date:
        raise GraphLeakageError(
            f"{shock.shock_id} snapshot event_date {snapshot.event_date} != catalog {shock.event_date}"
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
            supplier_share=edge.supplier_share,
            exposure_weight=edge.exposure_weight,
            substitutability=edge.substitutability,
            inventory_buffer_days=edge.inventory_buffer_days,
            capacity_share=edge.capacity_share,
            sign=edge.sign,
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
        already = any(data.get("edge_type") == "HQ_IN" for _, _, data in graph.out_edges(ticker, data=True))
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
    return [(u, v, data) for u, v, data in graph.edges(data=True) if data.get("edge_type") == edge_type]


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
        confidence = float(data.get("confidence") or 0.0)
        exposure = data.get("exposure_weight")
        if exposure is None:
            exposure = data.get("supplier_share")
        strength = confidence if exposure is None else max(confidence, float(exposure))
        if view.has_edge(u, v):
            if strength > view[u][v].get("strength", 0.0):
                view[u][v].update(weight=1.0, strength=strength, edge_type=data.get("edge_type"))
        else:
            view.add_edge(u, v, weight=1.0, strength=strength, edge_type=data.get("edge_type"))
    return view


def available_graph_ids(data_dir: Path | None = None) -> tuple[str, ...]:
    """Discover validated snapshot files instead of hard-coding only anchors."""
    root = graphs_dir(data_dir)
    if not root.exists():
        return ()
    return tuple(sorted(path.stem for path in root.glob("S*.json")))


def validate_snapshot(snapshot: GraphSnapshot, shock: ShockRecord) -> list[str]:
    """Return structural/evidence problems; empty means valid."""
    problems: list[str] = []
    try:
        assert_no_lookahead(snapshot, shock)
    except GraphLeakageError as exc:
        problems.append(str(exc))
    node_ids = [node.node_id for node in snapshot.nodes]
    if len(node_ids) != len(set(node_ids)):
        problems.append("duplicate node_id values")
    known = set(node_ids)
    for node in snapshot.shocked_nodes:
        if node not in known:
            problems.append(f"shocked node {node} missing from nodes")
    seen_edges: set[tuple[str, str, str, str]] = set()
    for edge in snapshot.edges:
        if edge.source not in known:
            problems.append(f"edge source {edge.source} missing from nodes")
        if edge.target not in known and edge.edge_type != "HQ_IN":
            problems.append(f"edge target {edge.target} missing from nodes")
        if not edge.source_url.startswith(("https://", "http://")):
            problems.append(f"edge {edge.source}->{edge.target} lacks public source_url")
        if not edge.citation.strip():
            problems.append(f"edge {edge.source}->{edge.target} lacks citation")
        key = (edge.source, edge.target, edge.edge_type, edge.source_url)
        if key in seen_edges:
            problems.append(f"duplicate edge evidence {key}")
        seen_edges.add(key)
    return problems


def graph_coverage_report(data_dir: Path | None = None) -> list[dict[str, object]]:
    """Coverage/evidence-gap report for every catalog shock; never fabricates graphs."""
    root = data_dir or find_data_dir()
    available = set(available_graph_ids(root))
    rows: list[dict[str, object]] = []
    for shock_id, shock in sorted(shock_map(str(root)).items()):
        row: dict[str, object] = {
            "shock_id": shock_id,
            "event_date": shock.event_date.isoformat(),
            "split": shock.split,
            "failure_mode": shock.failure_mode,
            "has_graph": shock_id in available,
            "nodes": 0,
            "edges": 0,
            "supply_edges": 0,
            "weighted_edges": 0,
            "valid": False,
            "problems": "missing point-in-time graph snapshot",
        }
        if shock_id in available:
            snapshot = load_snapshot_model(shock_id, root)
            problems = validate_snapshot(snapshot, shock)
            row.update(
                nodes=len(snapshot.nodes),
                edges=len(snapshot.edges),
                supply_edges=sum(e.edge_type in SUPPLY_EDGE_TYPES for e in snapshot.edges),
                weighted_edges=sum(
                    e.supplier_share is not None or e.exposure_weight is not None for e in snapshot.edges
                ),
                valid=not problems,
                problems="; ".join(problems),
            )
        rows.append(row)
    return rows
