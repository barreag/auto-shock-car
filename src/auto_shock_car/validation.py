"""Catalog, graph, and release-manifest validation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from auto_shock_car import __version__
from auto_shock_car.catalog import load_shocks, load_tickers
from auto_shock_car.graphs import graph_coverage_report
from auto_shock_car.paths import find_data_dir


def validate_catalogs(data_dir: Path | None = None) -> dict[str, object]:
    root = data_dir or find_data_dir()
    tickers = load_tickers(str(root))
    shocks = load_shocks(str(root))
    problems: list[str] = []
    ticker_ids = [row.ticker for row in tickers]
    if len(ticker_ids) != len(set(ticker_ids)):
        problems.append("duplicate ticker values")
    shock_ids = [row.shock_id for row in shocks]
    if len(shock_ids) != len(set(shock_ids)):
        problems.append("duplicate shock_id values")
    known = set(ticker_ids)
    for row in tickers:
        if row.market_benchmark not in known:
            problems.append(f"{row.ticker} market benchmark {row.market_benchmark} missing")
        if row.sector_benchmark and row.sector_benchmark not in known:
            problems.append(f"{row.ticker} sector benchmark {row.sector_benchmark} missing")
    coverage = graph_coverage_report(root)
    invalid_graphs = [row for row in coverage if row["has_graph"] and not row["valid"]]
    problems.extend(f"{row['shock_id']}: {row['problems']}" for row in invalid_graphs)
    return {
        "valid": not problems,
        "problems": problems,
        "tickers": len(tickers),
        "firms": sum(row.is_firm for row in tickers),
        "shocks": len(shocks),
        "graphs": sum(bool(row["has_graph"]) for row in coverage),
        "coverage": coverage,
    }


def release_manifest(data_dir: Path | None = None) -> dict[str, object]:
    root = data_dir or find_data_dir()
    files = [root / "tickers.csv", root / "shocks.csv", *sorted((root / "graphs").glob("*.json"))]
    hashes = {}
    for path in files:
        if path.exists():
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    validation = validate_catalogs(root)
    return {
        "package": "auto-shock-car",
        "version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "valid": validation["valid"],
        "tickers": validation["tickers"],
        "shocks": validation["shocks"],
        "graphs": validation["graphs"],
        "sha256": hashes,
    }


def write_release_manifest(out: Path, data_dir: Path | None = None) -> dict[str, object]:
    manifest = release_manifest(data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
