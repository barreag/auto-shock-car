"""Command-line interface for auto-shock-car."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from auto_shock_car import __version__
from auto_shock_car.car import CarConfig
from auto_shock_car.catalog import load_shocks, load_tickers
from auto_shock_car.edgar import (
    DeterministicInsightExtractor,
    EdgarClient,
    collect_insights,
    default_search_window,
    parse_filing_path,
    parse_iso_date,
    us_filing_tickers,
    write_insight_outputs,
)
from auto_shock_car.evaluation import placebo_summary
from auto_shock_car.graphs import available_graph_ids, graph_coverage_report
from auto_shock_car.model import train_and_evaluate
from auto_shock_car.panel import build_panel
from auto_shock_car.paths import cache_dir, edgar_cache_dir, find_data_dir
from auto_shock_car.prices import load_prices
from auto_shock_car.schemas import EdgarFilingRef
from auto_shock_car.validation import validate_catalogs, write_release_manifest


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to the data/ directory")
    parser.add_argument("--offline", action="store_true", help="Use cache/fixtures only; no network")
    parser.add_argument("--fixture-dir", type=Path, default=None, help="Optional fixture price directory")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override data/cache")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auto-shock-car",
        description="OEM-agnostic automotive supply-shock to CAR benchmark",
    )
    parser.add_argument("--version", action="version", version=f"auto-shock-car {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-prices", help="Download or load daily adjusted-close history")
    _add_common(fetch)
    fetch.add_argument("--tickers", nargs="*", default=None, help="Subset of Yahoo tickers")
    fetch.add_argument("--refresh-stale", action="store_true", help="Incrementally refresh stale cache")
    fetch.add_argument("--max-age-days", type=int, default=3)
    fetch.add_argument("--max-workers", type=int, default=1, help="Bounded Yahoo fetch concurrency")

    panel = sub.add_parser("build-panel", help="Compute Day-0 CARs and graph features")
    _add_common(panel)
    panel.add_argument("--out", type=Path, default=Path("data/cache/panel.csv"))
    panel.add_argument("--shocks", nargs="*", default=None)
    panel.add_argument("--factor-model", choices=["market_sector", "market_only"], default="market_sector")
    panel.add_argument("--exclude-overlap", action="store_true")
    panel.add_argument("--winsorize-quantile", type=float, default=None)
    panel.add_argument(
        "--all-shocks",
        action="store_true",
        help="Include catalog shocks without graph snapshots (default: available graph shocks only)",
    )

    train = sub.add_parser("train-baseline", help="Train event-grouped Ridge and boosting baselines")
    _add_common(train)
    train.add_argument("--panel", type=Path, default=None, help="Existing panel CSV; otherwise build one")
    train.add_argument("--out", type=Path, default=Path("data/cache/baseline_metrics.csv"))
    train.add_argument("--target", default="car_0_5")
    train.add_argument("--shocks", nargs="*", default=None)
    train.add_argument(
        "--all-shocks",
        action="store_true",
        help="Include catalog shocks without graph snapshots (default: available graph shocks only)",
    )

    search = sub.add_parser(
        "edgar-search",
        help=(
            "Search EDGAR for 8-K/6-K shock triggers and 10-Q/10-K/20-F/6-K operational receipts. "
            "Requires SEC_EDGAR_USER_AGENT with a real contact email."
        ),
    )
    search.add_argument("--data-dir", type=Path, default=None)
    search.add_argument("--cache-dir", type=Path, default=None, help="Override data/cache/edgar")
    search.add_argument("--offline", action="store_true", help="Use cached EDGAR responses only")
    search.add_argument(
        "--user-agent",
        default=None,
        help=(
            "SEC User-Agent; defaults to SEC_EDGAR_USER_AGENT. "
            "Must include a real contact email; noreply.github.com is rejected with HTTP 403."
        ),
    )
    search.add_argument("--tickers", nargs="*", default=None, help="Defaults to US-filing catalog tickers")
    search.add_argument("--start", default=None, help="Inclusive start date YYYY-MM-DD")
    search.add_argument("--end", default=None, help="Inclusive end date YYYY-MM-DD")
    search.add_argument(
        "--kind",
        choices=["triggers", "impacts", "all"],
        default="all",
        help="triggers=8-K/6-K, impacts=10-Q/10-K/20-F/6-K, all=both",
    )
    search.add_argument("--max-filings", type=int, default=15)
    search.add_argument("--keyword-search", action="store_true", help="Also query the EDGAR full-text search index")
    search.add_argument(
        "--event-terms",
        nargs="*",
        default=None,
        help="Optional event tokens that a matched sentence must mention, e.g. Renesas Noto Ukraine",
    )
    search.add_argument("--out", type=Path, default=Path("data/cache/edgar/insights.json"))

    parse = sub.add_parser(
        "edgar-parse",
        help="Parse local or cached EDGAR HTML/text filings, including 6-K operational receipts",
    )
    parse.add_argument("paths", nargs="+", type=Path, help="Local filing HTML or text files")
    parse.add_argument("--form-type", required=True, help="Form type such as 8-K or 10-Q")
    parse.add_argument("--ticker", default="UNKNOWN")
    parse.add_argument("--cik", default="0000000000")
    parse.add_argument("--accession", default="0000000000-00-000000")
    parse.add_argument("--filing-date", required=True, help="Filing date YYYY-MM-DD")
    parse.add_argument("--report-date", default=None)
    parse.add_argument("--filing-url", default="local://filing")
    parse.add_argument(
        "--event-terms",
        nargs="*",
        default=None,
        help="Optional event tokens that a matched sentence must mention",
    )
    parse.add_argument("--out", type=Path, default=Path("data/cache/edgar/parsed.json"))

    validate = sub.add_parser("validate-data", help="Validate catalogs and graph snapshots")
    validate.add_argument("--data-dir", type=Path, default=None)
    coverage = sub.add_parser("graph-coverage", help="Report graph coverage and evidence gaps")
    coverage.add_argument("--data-dir", type=Path, default=None)
    coverage.add_argument("--out", type=Path, default=None)
    manifest = sub.add_parser("release-manifest", help="Write data release manifest with hashes")
    manifest.add_argument("--data-dir", type=Path, default=None)
    manifest.add_argument("--out", type=Path, default=Path("data/cache/release-manifest.json"))
    return parser


def _data_dir(args: argparse.Namespace) -> Path:
    return args.data_dir or find_data_dir()


def cmd_fetch_prices(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    load_tickers(str(data_dir))
    store = load_prices(
        tickers=args.tickers,
        data_dir=data_dir,
        cache_root=args.cache_dir or cache_dir(data_dir),
        offline=args.offline,
        fixture_dir=args.fixture_dir,
        refresh_stale=args.refresh_stale,
        max_age_days=args.max_age_days,
        max_workers=args.max_workers,
    )
    summary = {
        ticker: {
            "rows": int(len(frame)),
            "start": str(frame["date"].min()),
            "end": str(frame["date"].max()),
        }
        for ticker, frame in store.frames.items()
    }
    print(json.dumps({"n_tickers": len(summary), "series": summary}, indent=2))
    return 0


def cmd_build_panel(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    load_shocks(str(data_dir))
    panel = build_panel(
        data_dir=data_dir,
        offline=args.offline,
        fixture_dir=args.fixture_dir,
        shock_ids=args.shocks or (None if args.all_shocks else list(available_graph_ids(data_dir))),
        car_config=CarConfig(
            factor_model=args.factor_model,
            exclude_overlap=args.exclude_overlap,
            winsorize_quantile=args.winsorize_quantile,
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.out, index=False)
    print(json.dumps({"rows": int(len(panel)), "out": str(args.out)}, indent=2))
    return 0


def cmd_train_baseline(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    if args.panel and args.panel.exists():
        panel = pd.read_csv(args.panel)
    else:
        panel = build_panel(
            data_dir=data_dir,
            offline=args.offline,
            fixture_dir=args.fixture_dir,
            shock_ids=args.shocks or (None if args.all_shocks else list(available_graph_ids(data_dir))),
        )
    metrics, _ = train_and_evaluate(panel, target=args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out, index=False)
    pooled = metrics.loc[metrics["shock_id"].isna()]
    print(pooled.to_string(index=False))
    placebo = placebo_summary(panel)
    if not placebo.empty:
        print("\nPlacebo/event windows:")
        print(placebo.to_string(index=False))
    return 0


def cmd_edgar_search(args: argparse.Namespace) -> int:
    data_dir = _data_dir(args)
    load_tickers(str(data_dir))
    tickers = args.tickers or us_filing_tickers(data_dir)
    start_default, end_default = default_search_window()
    start = parse_iso_date(args.start) or start_default
    end = parse_iso_date(args.end) or end_default
    client = EdgarClient(
        user_agent=args.user_agent,
        cache_root=args.cache_dir or edgar_cache_dir(data_dir),
        data_dir=data_dir,
        offline=args.offline,
    )
    payload = collect_insights(
        client,
        tickers=tickers,
        start=start,
        end=end,
        include_triggers=args.kind in {"triggers", "all"},
        include_impacts=args.kind in {"impacts", "all"},
        max_filings=args.max_filings,
        keyword_search=args.keyword_search,
        event_terms=args.event_terms,
    )
    write_insight_outputs(payload, args.out)
    print(
        json.dumps(
            {
                "tickers": tickers,
                "filings": len(payload["filings"]),
                "shock_candidates": len(payload["shock_candidates"]),
                "impact_receipts": len(payload["impact_receipts"]),
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


def cmd_edgar_parse(args: argparse.Namespace) -> int:
    filing = EdgarFilingRef(
        ticker=args.ticker,
        cik=args.cik,
        form_type=args.form_type,
        accession_number=args.accession,
        filing_date=parse_iso_date(args.filing_date) or __import__("datetime").date.today(),
        report_date=parse_iso_date(args.report_date),
        filing_url=args.filing_url,
    )
    extractor = DeterministicInsightExtractor(event_terms=args.event_terms)
    candidates = []
    receipts = []
    for path in args.paths:
        found_candidates, found_receipts = parse_filing_path(path, filing, extractor=extractor)
        candidates.extend(found_candidates)
        receipts.extend(found_receipts)
    payload = {
        "filings": [filing.model_dump(mode="json")],
        "shock_candidates": [row.model_dump(mode="json") for row in candidates],
        "impact_receipts": [row.model_dump(mode="json") for row in receipts],
    }
    write_insight_outputs(payload, args.out)
    print(
        json.dumps(
            {
                "shock_candidates": len(candidates),
                "impact_receipts": len(receipts),
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


def cmd_validate_data(args: argparse.Namespace) -> int:
    result = validate_catalogs(_data_dir(args))
    print(json.dumps({k: v for k, v in result.items() if k != "coverage"}, indent=2))
    return 0 if result["valid"] else 1


def cmd_graph_coverage(args: argparse.Namespace) -> int:
    rows = graph_coverage_report(_data_dir(args))
    frame = pd.DataFrame(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, index=False)
    print(frame.to_string(index=False))
    return 0


def cmd_release_manifest(args: argparse.Namespace) -> int:
    manifest = write_release_manifest(args.out, _data_dir(args))
    print(json.dumps({"out": str(args.out), "valid": manifest["valid"], "graphs": manifest["graphs"]}, indent=2))
    return 0 if manifest["valid"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch-prices":
        return cmd_fetch_prices(args)
    if args.command == "build-panel":
        return cmd_build_panel(args)
    if args.command == "train-baseline":
        return cmd_train_baseline(args)
    if args.command == "edgar-search":
        return cmd_edgar_search(args)
    if args.command == "edgar-parse":
        return cmd_edgar_parse(args)
    if args.command == "validate-data":
        return cmd_validate_data(args)
    if args.command == "graph-coverage":
        return cmd_graph_coverage(args)
    if args.command == "release-manifest":
        return cmd_release_manifest(args)
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
