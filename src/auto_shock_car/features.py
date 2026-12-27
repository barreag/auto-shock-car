"""Graph-structural features for each (firm, shock) pair."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import networkx as nx
import pandas as pd

from auto_shock_car.catalog import firm_tickers, shock_map
from auto_shock_car.graphs import (
    available_graph_ids,
    is_country_node,
    load_graph,
    undirected_supply_view,
)
from auto_shock_car.schemas import ShockRecord, TickerRecord

MaterialityHook = Callable[[str, ShockRecord, dict], float]
ExternalFeatureHook = Callable[[str, ShockRecord], Mapping[str, float]]


@dataclass
class GraphFeatureContext:
    """Precomputed graph structures shared by all firms for one shock."""

    graph: nx.MultiDiGraph
    shock: ShockRecord
    view: nx.Graph = field(init=False)
    shocked: list[str] = field(init=False)
    supply_targets: list[str] = field(init=False)
    distances: dict[str, float] = field(init=False)
    suppliers: dict[str, list[tuple[str, dict]]] = field(init=False)
    ownership_neighbors: dict[str, set[str]] = field(init=False)
    disjoint_cache: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.view = undirected_supply_view(self.graph)
        self.shocked = _shocked_nodes(self.graph, self.shock)
        self.supply_targets = supply_hop_targets(self.graph, self.shock)
        self.distances = _multi_source_distances(self.view, self.supply_targets)
        self.suppliers = _supplier_adjacency(self.graph)
        self.ownership_neighbors = _ownership_adjacency(self.graph)


def _multi_source_distances(view: nx.Graph, targets: list[str]) -> dict[str, float]:
    distances: dict[str, float] = {}
    queue: deque[str] = deque()
    for target in targets:
        if target in view and target not in distances:
            distances[target] = 0.0
            queue.append(target)
    while queue:
        node = queue.popleft()
        for neighbor in view.neighbors(node):
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1.0
                queue.append(neighbor)
    return distances


def _supplier_adjacency(graph: nx.MultiDiGraph) -> dict[str, list[tuple[str, dict]]]:
    adjacency: dict[str, dict[str, dict]] = defaultdict(dict)
    for source, target, data in graph.edges(data=True):
        if data.get("edge_type") == "SUPPLIES":
            adjacency[target][source] = data
        elif data.get("edge_type") == "CUSTOMER_OF":
            adjacency[source][target] = data
    return {firm: list(suppliers.items()) for firm, suppliers in adjacency.items()}


def _ownership_adjacency(graph: nx.MultiDiGraph) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for source, target, data in graph.edges(data=True):
        if data.get("edge_type") == "OWNED_BY":
            adjacency[source].add(target)
            adjacency[target].add(source)
    return dict(adjacency)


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
    parents = [target for _, target, data in graph.out_edges(firm, data=True) if data.get("edge_type") == "OWNED_BY"]
    for parent in parents:
        if parent in owned_targets:
            return 1
        for _, target, data in graph.out_edges(parent, data=True):
            if data.get("edge_type") == "OWNED_BY" and target in owned_targets:
                return 1
    return 0


def _edge_weight(data: Mapping) -> float:
    for key in ("exposure_weight", "supplier_share", "capacity_share"):
        if data.get(key) is not None:
            return float(data[key])
    return float(data.get("confidence") or 0.0)


def weighted_supplier_features(context: GraphFeatureContext, firm: str) -> dict[str, float]:
    suppliers = context.suppliers.get(firm, [])
    if not suppliers:
        return {
            "weighted_upstream_hhi": 0.0,
            "mean_supplier_edge_confidence": 0.0,
            "shocked_supplier_exposure": 0.0,
            "min_supplier_substitutability": 0.0,
            "mean_inventory_buffer_days": 0.0,
            "weighted_exposure_score": 0.0,
        }
    weights = [_edge_weight(data) for _, data in suppliers]
    total = sum(weights)
    shares = [w / total for w in weights] if total > 0 else [1.0 / len(weights)] * len(weights)
    shocked = set(context.supply_targets)
    shocked_exposure = sum(share for (supplier, _), share in zip(suppliers, shares, strict=True) if supplier in shocked)
    substitutability = [
        float(data["substitutability"]) for _, data in suppliers if data.get("substitutability") is not None
    ]
    inventory = [
        float(data["inventory_buffer_days"]) for _, data in suppliers if data.get("inventory_buffer_days") is not None
    ]
    distance = context.distances.get(firm, float("inf"))
    proximity = 0.0 if distance == float("inf") else 1.0 / (1.0 + distance)
    return {
        "weighted_upstream_hhi": float(sum(share * share for share in shares)),
        "mean_supplier_edge_confidence": float(
            sum(float(data.get("confidence") or 0.0) for _, data in suppliers) / len(suppliers)
        ),
        "shocked_supplier_exposure": float(shocked_exposure),
        "min_supplier_substitutability": float(min(substitutability)) if substitutability else 0.0,
        "mean_inventory_buffer_days": float(sum(inventory) / len(inventory)) if inventory else 0.0,
        "weighted_exposure_score": float(proximity * (0.5 + 0.5 * max(shocked_exposure, max(shares)))),
    }


def taxonomy_features(shock: ShockRecord, base: Mapping[str, object]) -> dict[str, float]:
    modes = {
        "natural": shock.failure_mode == "natural_disaster_plant_fire",
        "geopolitical": shock.failure_mode == "geopolitical_trade_logistics",
        "labor": shock.failure_mode == "labor_port_supplier_distress",
    }
    out: dict[str, float] = {}
    for name, active in modes.items():
        flag = 1.0 if active else 0.0
        out[f"mode_{name}"] = flag
        out[f"mode_{name}_x_reachable"] = flag * float(str(base.get("reachable_flag", 0.0)))
        out[f"mode_{name}_x_inverse_hop"] = flag * float(str(base.get("inverse_hop_distance", 0.0)))
        out[f"mode_{name}_x_hhi"] = flag * float(str(base.get("weighted_upstream_hhi", base.get("upstream_hhi", 0.0))))
    return out


def validate_external_features(values: Mapping[str, object], shock: ShockRecord) -> dict[str, float]:
    """Validate leverage/exposure hooks; evidence must predate the shock."""
    evidence = values.get("evidence_date")
    if evidence is not None:
        evidence_date = evidence if isinstance(evidence, date) else date.fromisoformat(str(evidence))
        if not evidence_date < shock.event_date:
            raise ValueError("external firm feature evidence_date must be strictly before shock")
    allowed = {
        "leverage_ratio",
        "revenue_exposure_share",
        "inventory_days",
        "supplier_concentration_external",
    }
    return {key: float(str(values[key])) for key in allowed if values.get(key) is not None}


def extract_pair_features(
    graph: nx.MultiDiGraph | None,
    firm: TickerRecord,
    shock: ShockRecord,
    materiality_hook: MaterialityHook | None = None,
    context: GraphFeatureContext | None = None,
    external_hook: ExternalFeatureHook | None = None,
) -> dict:
    hook = materiality_hook or default_materiality_score
    features = {
        "shock_id": shock.shock_id,
        "ticker": firm.ticker,
        "group": firm.group,
        "split": shock.split,
        "hop_distance": float("inf"),
        "reachable_flag": 0,
        "hop_distance_capped": 4.0,
        "inverse_hop_distance": 0.0,
        "known_supplier_count": 0,
        "num_disjoint_paths": 0,
        "sole_source_flag": 0,
        "upstream_hhi": 0.0,
        "hq_country_match": 1 if firm.hq_country == shock.primary_shocked_country else 0,
        "ownership_link_flag": 0,
        "materiality_score": 0.0,
        "weighted_upstream_hhi": 0.0,
        "mean_supplier_edge_confidence": 0.0,
        "shocked_supplier_exposure": 0.0,
        "min_supplier_substitutability": 0.0,
        "mean_inventory_buffer_days": 0.0,
        "weighted_exposure_score": 0.0,
        "direct_exposure_weight": 0.0,
        "signed_exposure_weight": 0.0,
        "leverage_ratio": 0.0,
        "revenue_exposure_share": 0.0,
        "inventory_days": 0.0,
        "supplier_concentration_external": 0.0,
        "tier_oem": 1 if firm.group == "OEM" else 0,
        "tier_1": 1 if firm.group == "TIER1" else 0,
        "tier_2": 1 if firm.group == "TIER2" else 0,
    }
    if external_hook is not None:
        features.update(validate_external_features(external_hook(firm.ticker, shock), shock))
    if graph is None:
        features.update(taxonomy_features(shock, features))
        features["materiality_score"] = hook(firm.ticker, shock, features)
        return features

    ctx = context or GraphFeatureContext(graph, shock)
    view = ctx.view
    shocked = ctx.shocked
    supply_targets = ctx.supply_targets
    features["hop_distance"] = ctx.distances.get(firm.ticker, float("inf"))
    if features["hop_distance"] != float("inf"):
        features["reachable_flag"] = 1
        features["hop_distance_capped"] = min(float(str(features["hop_distance"])), 4.0)
        features["inverse_hop_distance"] = 1.0 / (1.0 + float(str(features["hop_distance"])))
    supplier_rows = ctx.suppliers.get(firm.ticker, [])
    features["known_supplier_count"] = len(supplier_rows)
    if firm.ticker not in ctx.disjoint_cache:
        ctx.disjoint_cache[firm.ticker] = (
            num_disjoint_paths(view, firm.ticker, supply_targets) if features["reachable_flag"] else 0
        )
    features["num_disjoint_paths"] = ctx.disjoint_cache[firm.ticker]
    features["sole_source_flag"] = int(len(supplier_rows) == 1 and supplier_rows[0][0] in set(supply_targets))
    features["upstream_hhi"] = 1.0 / len(supplier_rows) if supplier_rows else 0.0
    features.update(weighted_supplier_features(ctx, firm.ticker))
    direct = []
    if firm.ticker in graph:
        for _, target, data in graph.out_edges(firm.ticker, data=True):
            if target in set(ctx.shocked) and data.get("edge_type") in {
                "EXPOSED_TO",
                "DEPENDS_ON_ROUTE",
                "SUBJECT_TO_POLICY",
            }:
                direct.append(data)
    if direct:
        weights = [_edge_weight(data) for data in direct]
        features["direct_exposure_weight"] = float(max(weights))
        features["signed_exposure_weight"] = float(
            sum(int(data.get("sign", -1)) * _edge_weight(data) for data in direct)
        )
        features["weighted_exposure_score"] = max(
            float(str(features["weighted_exposure_score"])),
            float(str(features["direct_exposure_weight"])),
        )
    features["hq_country_match"] = hq_country_match(graph, firm, shock)
    ownership = ctx.ownership_neighbors.get(firm.ticker, set())
    second_hop = set().union(*(ctx.ownership_neighbors.get(node, set()) for node in ownership)) if ownership else set()
    features["ownership_link_flag"] = int(bool((ownership | second_hop) & set(shocked)))
    features.update(taxonomy_features(shock, features))
    features["materiality_score"] = hook(firm.ticker, shock, features)
    return features


FEATURE_COLUMNS = [
    "reachable_flag",
    "hop_distance_capped",
    "inverse_hop_distance",
    "known_supplier_count",
    "num_disjoint_paths",
    "sole_source_flag",
    "upstream_hhi",
    "hq_country_match",
    "ownership_link_flag",
    "materiality_score",
    "weighted_upstream_hhi",
    "mean_supplier_edge_confidence",
    "shocked_supplier_exposure",
    "min_supplier_substitutability",
    "mean_inventory_buffer_days",
    "weighted_exposure_score",
    "direct_exposure_weight",
    "signed_exposure_weight",
    "leverage_ratio",
    "revenue_exposure_share",
    "inventory_days",
    "supplier_concentration_external",
    "mode_natural",
    "mode_geopolitical",
    "mode_labor",
    "mode_natural_x_reachable",
    "mode_geopolitical_x_reachable",
    "mode_labor_x_reachable",
    "mode_natural_x_inverse_hop",
    "mode_geopolitical_x_inverse_hop",
    "mode_labor_x_inverse_hop",
    "mode_natural_x_hhi",
    "mode_geopolitical_x_hhi",
    "mode_labor_x_hhi",
    "tier_oem",
    "tier_1",
    "tier_2",
]

# Pre-event market features supplied by CAR panel (estimation window only).
PRE_EVENT_FEATURE_COLUMNS = [
    "beta_market",
    "beta_sector",
    "pre_event_volatility",
    "pre_event_mean_abs_return",
    "pre_event_log_price",
    "estimation_r2",
]
MODEL_FEATURE_COLUMNS = FEATURE_COLUMNS + PRE_EVENT_FEATURE_COLUMNS


def finite_hop(value: float) -> float:
    if value == float("inf") or pd.isna(value):
        return 99.0
    return float(value)


def build_feature_table(
    *,
    data_dir: str | None = None,
    shock_ids: list[str] | None = None,
    materiality_hook: MaterialityHook | None = None,
    external_hook: ExternalFeatureHook | None = None,
) -> pd.DataFrame:
    shocks = shock_map(data_dir)
    firms = firm_tickers(data_dir)
    selected = shock_ids or list(shocks)
    graphs: dict[str, nx.MultiDiGraph | None] = {}
    rows: list[dict] = []
    for shock_id in selected:
        shock = shocks[shock_id]
        if shock_id not in graphs:
            if shock_id in available_graph_ids(Path(data_dir) if data_dir else None):
                graphs[shock_id] = load_graph(
                    shock_id,
                    data_dir=None if data_dir is None else Path(data_dir),
                )
            else:
                graphs[shock_id] = None
        graph = graphs[shock_id]
        context = GraphFeatureContext(graph, shock) if graph is not None else None
        for firm in firms:
            rows.append(
                extract_pair_features(
                    graph,
                    firm,
                    shock,
                    materiality_hook=materiality_hook,
                    context=context,
                    external_hook=external_hook,
                )
            )
    frame = pd.DataFrame(rows)
    frame["hop_distance"] = frame["hop_distance"].map(finite_hop)
    return frame
