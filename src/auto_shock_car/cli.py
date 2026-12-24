"""Command-line interface for auto-shock-car."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from auto_shock_car import __version__
from auto_shock_car.catalog import load_shocks, load_tickers
from auto_shock_car.model import train_and_evaluate
from auto_shock_car.panel import build_panel
from auto_shock_car.paths import cache_dir, find_data_dir
from auto_shock_car.prices import load_prices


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

    panel = sub.add_parser("build-panel", help="Compute Day-0 CARs and graph features")
    _add_common(panel)
    panel.add_argument("--out", type=Path, default=Path("data/cache/panel.csv"))
    panel.add_argument("--shocks", nargs="*", default=None)

    train = sub.add_parser("train-baseline", help="Train event-grouped Ridge and boosting baselines")
    _add_common(train)
    train.add_argument("--panel", type=Path, default=None, help="Existing panel CSV; otherwise build one")
    train.add_argument("--out", type=Path, default=Path("data/cache/baseline_metrics.csv"))
    train.add_argument("--target", default="car_0_5")
    train.add_argument("--shocks", nargs="*", default=None)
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
        shock_ids=args.shocks,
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
            shock_ids=args.shocks,
        )
    metrics, _ = train_and_evaluate(panel, target=args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out, index=False)
    pooled = metrics.loc[metrics["shock_id"].isna()]
    print(pooled.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch-prices":
        return cmd_fetch_prices(args)
    if args.command == "build-panel":
        return cmd_build_panel(args)
    if args.command == "train-baseline":
        return cmd_train_baseline(args)
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
