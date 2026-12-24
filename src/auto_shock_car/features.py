"""Graph-structural features for each (firm, shock) pair."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import networkx as nx
import pandas as pd

from auto_shock_car.catalog import firm_tickers, shock_map, ticker_map
from auto_shock_car.graphs import (
    ANCHOR_SHOCK_IDS,
    is_country_node,
    load_graph,
    undirected_supply_view,
)
from auto_shock_car.schemas import ShockRecord, TickerRecord

MaterialityHook = Callable[[str, ShockRecord, dict], float]


def default_materiality_score(ticker: str, shock: ShockRecord, features: dict) -> float:
    """Deterministic hook: closer hops and sole-source links score higher.

    Callers may replace this with an LLM or filing-based scorer. The default
    uses only point-in-time graph features, never post-event prices.
    """
    hop = features.get("hop_distance")
    if hop is None or hop == float("inf"):
        base = 0.0
    else:
        base = max(0.0, 1.0 - 0.25 * float(hop))
    if features.get("sole_source_flag"):
        base = min(1.0, base + 0.2)
    if features.get("hq_country_match"):
        base = min(1.0, base + 0.1)
    return round(base, 4)


def _shocked_nodes(graph: nx.MultiDiGraph, shock: ShockRecord) -> list[str]:
    nodes = list(graph.graph.get("shocked_nodes") or [])
    for candidate in (shock.primary_shocked_node, shock.primary_shocked_country):
        if candidate and candidate not in nodes:
            nodes.append(candidate)
    return [node for node in nodes if node in graph or node in graph.nodes]


def supply_hop_targets(graph: nx.MultiDiGraph, shock: ShockRecord) -> list[str]:
    """Shocked supply nodes used for hop distance, excluding country nodes.

    Country exposure stays in ``hq_country_match``. A firm is never treated as
    supply-exposed merely because it shares a headquarters country with the
    shock or with another supply-linked firm.
    """
    return [node for node in _shocked_nodes(graph, shock) if not is_country_node(graph, node)]


def hop_distance(view: nx.Graph, firm: str, targets: list[str]) -> float:
    if firm not in view:
        return float("inf")
    best = float("inf")
    for target in targets:
        if target not in view:
            continue
        if firm == target:
            return 0.0
        try:
            dist = nx.shortest_path_length(view, firm, target)
        except nx.NetworkXNoPath:
            continue
        best = min(best, float(dist))
    return best


def num_disjoint_paths(view: nx.Graph, firm: str, targets: list[str], cutoff: int = 4) -> int:
    if firm not in view:
        return 0
    total = 0
    for target in targets:
        if target not in view or firm == target:
            continue
        try:
            paths = nx.node_disjoint_paths(view, firm, target)
            count = 0
            for _ in paths:
                count += 1
                if count >= cutoff:
                    break
            total = max(total, count)
        except (nx.NetworkXNoPath, nx.NetworkXError):
            continue
    return total


def upstream_suppliers(graph: nx.MultiDiGraph, firm: str) -> list[str]:
    suppliers: list[str] = []
    if firm not in graph:
        return suppliers
    for source, _, data in graph.in_edges(firm, data=True):
        if data.get("edge_type") == "SUPPLIES":
            suppliers.append(source)
    for _, target, data in graph.out_edges(firm, data=True):
        if data.get("edge_type") == "CUSTOMER_OF":
            suppliers.append(target)
    # Unique, preserve order
    seen: set[str] = set()
    ordered: list[str] = []
    for node in suppliers:
        if node not in seen:
            seen.add(node)
            ordered.append(node)
    return ordered


def upstream_hhi(graph: nx.MultiDiGraph, firm: str) -> float:
    suppliers = upstream_suppliers(graph, firm)
    if not suppliers:
        return 0.0
    share = 1.0 / len(suppliers)
    return float(len(suppliers) * (share**2))


def sole_source_flag(graph: nx.MultiDiGraph, firm: str, shocked: list[str]) -> int:
    suppliers = upstream_suppliers(graph, firm)
    if len(suppliers) == 1 and suppliers[0] in shocked:
        return 1
    # Direct sole customer/supplier of a shocked node.
    if firm in graph:
        neighbors = set(upstream_suppliers(graph, firm))
        if len(neighbors) == 1 and any(node in shocked for node in neighbors):
            return 1
    return 0


def hq_country_match(graph: nx.MultiDiGraph, firm: TickerRecord, shock: ShockRecord) -> int:
    if firm.hq_country and firm.hq_country == shock.primary_shocked_country:
        return 1
    if firm.ticker in graph:
        for _, target, data in graph.out_edges(firm.ticker, data=True):
            if data.get("edge_type") == "HQ_IN" and target == shock.primary_shocked_country:
                return 1
    return 0


def ownership_link_flag(graph: nx.MultiDiGraph, firm: str, shocked: list[str]) -> int:
    if firm not in graph:
        return 0
    owned_targets = set(shocked)
    for source, target, data in graph.edges(data=True):
        if data.get("edge_type") != "OWNED_BY":
            continue
        if source == firm and target in owned_targets:
            return 1
        if target == firm and source in owned_targets:
            return 1
        if source == firm:
            # Parent of the firm is shocked, or firm owns a shocked node.
            if target in owned_targets:
                return 1
    # Two-hop: firm owned by X, X owns shocked node.
    parents = [
        target
        for _, target, data in graph.out_edges(firm, data=True)
        if data.get("edge_type") == "OWNED_BY"
    ]
    for parent in parents:
        if parent in owned_targets:
            return 1
        for _, target, data in graph.out_edges(parent, data=True):
            if data.get("edge_type") == "OWNED_BY" and target in owned_targets:
                return 1
    return 0


def extract_pair_features(
    graph: nx.MultiDiGraph | None,
    firm: TickerRecord,
    shock: ShockRecord,
    materiality_hook: MaterialityHook | None = None,
) -> dict:
    hook = materiality_hook or default_materiality_score
    features = {
        "shock_id": shock.shock_id,
        "ticker": firm.ticker,
        "group": firm.group,
        "split": shock.split,
        "hop_distance": float("inf"),
        "num_disjoint_paths": 0,
        "sole_source_flag": 0,
        "upstream_hhi": 0.0,
        "hq_country_match": 1 if firm.hq_country == shock.primary_shocked_country else 0,
        "ownership_link_flag": 0,
        "materiality_score": 0.0,
        "tier_oem": 1 if firm.group == "OEM" else 0,
        "tier_1": 1 if firm.group == "TIER1" else 0,
        "tier_2": 1 if firm.group == "TIER2" else 0,
    }
    if graph is None:
        features["materiality_score"] = hook(firm.ticker, shock, features)
        return features

    view = undirected_supply_view(graph)
    shocked = _shocked_nodes(graph, shock)
    supply_targets = supply_hop_targets(graph, shock)
    features["hop_distance"] = hop_distance(view, firm.ticker, supply_targets)
    features["num_disjoint_paths"] = num_disjoint_paths(view, firm.ticker, supply_targets)
    features["sole_source_flag"] = sole_source_flag(graph, firm.ticker, supply_targets)
    features["upstream_hhi"] = upstream_hhi(graph, firm.ticker)
    features["hq_country_match"] = hq_country_match(graph, firm, shock)
    features["ownership_link_flag"] = ownership_link_flag(graph, firm.ticker, shocked)
    features["materiality_score"] = hook(firm.ticker, shock, features)
    return features


FEATURE_COLUMNS = [
    "hop_distance",
    "num_disjoint_paths",
    "sole_source_flag",
    "upstream_hhi",
    "hq_country_match",
    "ownership_link_flag",
    "materiality_score",
    "tier_oem",
    "tier_1",
    "tier_2",
]


def finite_hop(value: float) -> float:
    if value == float("inf") or pd.isna(value):
        return 99.0
    return float(value)


def build_feature_table(
    *,
    data_dir: str | None = None,
    shock_ids: list[str] | None = None,
    materiality_hook: MaterialityHook | None = None,
) -> pd.DataFrame:
    shocks = shock_map(data_dir)
    firms = firm_tickers(data_dir)
    selected = shock_ids or list(shocks)
    graphs: dict[str, nx.MultiDiGraph | None] = {}
    rows: list[dict] = []
    for shock_id in selected:
        shock = shocks[shock_id]
        if shock_id not in graphs:
            if shock_id in ANCHOR_SHOCK_IDS:
                graphs[shock_id] = load_graph(
                    shock_id,
                    data_dir=None if data_dir is None else Path(data_dir),
                )
            else:
                graphs[shock_id] = None
        graph = graphs[shock_id]
        for firm in firms:
            rows.append(extract_pair_features(graph, firm, shock, materiality_hook=materiality_hook))
    frame = pd.DataFrame(rows)
    frame["hop_distance"] = frame["hop_distance"].map(finite_hop)
    return frame
