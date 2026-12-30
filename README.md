# auto-shock-car

OEM-agnostic, open-source (MIT) Python benchmark that links **public automotive supply-chain shocks** to daily **cumulative abnormal returns (CAR)**.

The package ships ticker and shock catalogs, point-in-time graph snapshots, a Yahoo Finance loader, an exchange-aware event-study engine, graph features, and event-grouped Ridge / histogram-gradient-boosting baselines. Raw downloaded prices are never committed.

## What this MVP does

1. Loads 58 verified automotive listings (16 OEMs, 21 Tier-1 suppliers, 21 Tier-2+ chip / battery / materials names) and 11 market or sector benchmarks.
2. Maps each shock's UTC timestamp onto each exchange's **Day 0**: the first session that **closes after** the event.
3. Fits a local-currency market + sector OLS model on trading days `[-120, -10]` and reports CAR over `[0, +1]`, `[0, +5]`, and `[0, +20]`. The primary validation horizon is `[0, +5]` (`+5d`): live placebo diagnostics found no usable signal at `+1d`, while `+20d` showed pre-event drift.
4. Builds NetworkX `MultiDiGraph` snapshots for all seventeen shocks (five anchor supply graphs plus twelve sparse exposure graphs) using only evidence dated **strictly before** the event.
5. Trains hop-distance, Ridge, and `HistGradientBoostingRegressor` models with **event-grouped chronological splits**. Firms from the same shock never leak across folds.
6. Collects primary-source SEC EDGAR evidence: 8-K/6-K filings as exogenous `t_0` shock triggers, and 10-Q/10-K/20-F filings as retrospective operational ground truth.

## Catalogs

| File | Contents |
|---|---|
| `data/tickers.csv` | 58 firms + 11 benchmarks with `group`, `exchange`, `currency`, `calendar`, `market_benchmark`, `sector_benchmark`, `post_spac_start_date` |
| `data/shocks.csv` | 17 public shocks, 2011–2025, with UTC timestamps, failure mode, shocked node/country, `train`/`val`/`test`, overlap flags, and citations |
| `data/graphs/*.json` | Point-in-time snapshots for all 17 shocks, S01–S17 |

Ticker continuity fixes baked into the catalog:

- `DCH` (Dauch Corporation) replaces the empty `AXL` series.
- Schaeffler is `SHA0.DE`.
- Forvia is `FRVIA.PA` and carries the predecessor history.
- `LCID` rows before **2021-07-26** and `MP` rows before **2020-11-17** are SPAC-shell prices and are dropped before estimation.
- `GM` (General Motors Company, NYSE) entered the catalog with `listing_start` **2010-11-18**, its post-bankruptcy IPO trading debut; the S01 (2011-03-11) estimation window is therefore incomplete and that firm-event row is dropped.

### Shock splits

| Split | Shocks | Years |
|---|---|---|
| Train | S01, S02, S03, S04, S05, S06, S08, S09, S14, S15 | 2011–2022 |
| Validation | S10, S11, S16 | 2023 |
| Test | S07, S12, S13, S17 | 2024–2025 |

Overlapping `[0, +20]` windows are flagged on S05/S08 and S06/S15.

Anchor graphs (public evidence only):

| ID | Date | Shock |
|---|---|---|
| S03 | 2018-05-02 | Meridian Magnesium Eaton Rapids plant fire |
| S05 | 2021-03-19 | Renesas Naka fab fire |
| S09 | 2022-02-24 | Ukraine wiring-harness disruption |
| S10 | 2023-10-20 | China graphite export-control announcement |
| S07 | 2024-01-01 | Noto Peninsula earthquake |

S10 is the catalog id for the 20 October 2023 graphite announcement.

Sparse exposure graphs added 2026-12-27: S11 Red Sea route (Tesla plus CATL and Panasonic cell-supplier links), S12 Section 301 (CATL/Ford plus Tesla), S13 reciprocal tariffs (weighted Mexico/import shares), S16 UAW (Ford/Stellantis/GM plus documented supplier links; GM is now a scored catalog firm), S17 ILA ports (documented port users). A second sparse pass added the remaining seven: S01 Tohoku production (Toyota/Nissan/DENSO/Renesas), S02 Thailand production (Toyota/Honda/Nissan/DENSO/Aisin), S04 Texas/Gulf Coast production (LyondellBasell/BASF/Goodyear/Toyota/GM/Texas Instruments), S06 Tohoku/northern-Japan production (Toyota/Nissan/DENSO/Aisin, plus lower-weight northern-Kanto Subaru/Honda), S08 Suez route dependence (Tesla Shanghai–Zeebrugge, Toyota CKD ocean lane, and Panasonic cell supply), S14 Malaysia production (ON/STM/NXP/Infineon/Texas Instruments/Analog Devices/Amphenol/Goodyear), and S15 Shanghai production (Tesla measured 51.7% of 2021 deliveries, Volkswagen, GM, CATL, BASF, Magna, Visteon, Lear, Aptiv). These deliberately do not pad firm breadth where pre-event evidence was insufficient; exposure weights are judgmental unless a citation says measured. See `docs/graph-coverage.md`.

## Methodology

### Day 0

Day 0 for a listing is the first session on that exchange whose local cash close is **after** the shock UTC timestamp. Holiday-delayed rows are flagged. Worked examples:

- Noto, 2024-01-01: US/EU Day 0 is 2024-01-02; Tokyo Day 0 is **2024-01-04**.
- Texas freeze, 2021-02-15: US Day 0 is **2021-02-16** (Presidents Day); China Day 0 is **2021-02-18** (New Year).
- ILA port strike, 2024-10-01: Korea Day 0 is **2024-10-02**; China Day 0 is **2024-10-08** (Golden Week).
- Reciprocal tariffs, 2025-04-02 after the US close: Day 0 is **2025-04-03** on every catalog exchange.

ADRs such as `TM` and `HMC` follow the US calendar.

### CAR

Daily log returns come from adjusted close and stay in local currency.

\[
r_{i,t} = \alpha_i + \beta_m r_{m,t} + \beta_s r_{s,t} + \varepsilon_{i,t}
\]

- Market factor `m` is the local index (`^GSPC`, `^N225`, `^GDAXI`, `^FCHI`, `^KS11`, `000001.SS`).
- Sector factor `s` is `CARZ` for most auto names, `SOXX` for chip names, and `LIT` for battery / lithium names.
- `CARZ` starts on 2011-05-10, so the 2011 shocks fall back to `XLI`.
- A firm-event row is kept only when the estimation window is complete and does not overlap a SPAC shell.

### Anti-leakage guarantees

- Every graph edge carries `evidence_date`, `source_url`, a public citation, and `confidence`.
- Loaders enforce `assert edge.evidence_date < shock.event_date`. Same-day or later evidence is rejected.
- Snapshots do not use post-event supplier lists, post-event 10-Ks, or realized CARs.
- Model evaluation is chronological and **grouped by shock**. Random row splits are rejected if a shock id appears in more than one fold.
- The default `materiality_score` hook uses only point-in-time graph features. A custom scorer may be injected, but it must not read post-event text or prices.

### Features and baselines

For each `(firm, shock)` pair the extractor computes:

- `hop_distance` to the shocked supply node (supply and ownership edges only; `HQ_IN` and country nodes are excluded)
- `num_disjoint_paths`
- `sole_source_flag`
- `upstream_hhi`
- `hq_country_match` for headquarters-country exposure, kept separate from supply hops
- `ownership_link_flag`
- `materiality_score` (replaceable hook)
- tier indicators
- weighted supplier HHI, edge confidence, shocked-supplier exposure, substitutability/inventory hooks
- direct/signed exposure weight for route/policy/labor/port shocks
- failure-mode taxonomy and interactions with reachable/inverse-hop/HHI
- pre-event beta, volatility, mean absolute return, log price, estimation R²
- optional leverage/revenue-exposure/inventory hooks validated against evidence date

Baselines:

1. Zero CAR, training-mean CAR, and training-median CAR
2. Hop-distance Ridge using reachable flag, capped hop distance, and inverse hop distance
3. Ridge on the full graph feature set
4. ElasticNet with leave-one-event-out alpha selection
5. scikit-learn `HistGradientBoostingRegressor` with monotonic constraints
6. Quantile boosting (10/50/90) and Ridge shrinkage toward zero/median

The raw `hop_distance` column keeps 99 as an unreachable sentinel for inspection, but models do not train on that sentinel. `sole_source_flag` and `upstream_hhi` describe the *known public graph*, not a complete supplier census: a firm with one documented supplier is not proven to be sole-sourced.

Reported metrics: MAE, RMSE, Spearman, sign accuracy, downside top-k precision, downside MAE, and pinball loss, pooled and **per event**. `evaluation.py` adds shock-level bootstrap, sign/Wilcoxon tests, and placebo summaries.

## Quickstart

```bash
python -m pip install -e ".[dev]"

# Offline unit tests use synthetic fixtures and never call Yahoo Finance.
pytest

# Live download (writes Parquet/CSV under data/cache/, gitignored):
auto-shock-car fetch-prices

auto-shock-car validate-data
auto-shock-car graph-coverage
auto-shock-car fetch-prices --refresh-stale --max-workers 2

# Build the firm-event panel and train baselines. By default this uses only
# shocks with graph snapshots; add --all-shocks to include
# catalog shocks without graphs (their graph features are mostly unreachable).
auto-shock-car build-panel --out data/cache/panel.csv
auto-shock-car train-baseline --panel data/cache/panel.csv --out data/cache/baseline_metrics.csv
```

Offline / fixture mode:

```bash
auto-shock-car fetch-prices --offline --fixture-dir tests/fixtures/prices
auto-shock-car build-panel --offline --fixture-dir path/to/fixtures --shocks S03 S05 S10 S07
```

Yahoo Finance terms: the v8 chart endpoint is unofficial. This repository ships tickers, shock metadata, graph snapshots, and loader code only. Do not redistribute raw price files.

### SEC EDGAR insight collector

EDGAR access requires a declared User-Agent. Set it in the environment or pass it on the CLI. SEC EDGAR's Fair Access WAF rejects `noreply.github.com` User-Agents with HTTP 403 and requires a real contact email in `SEC_EDGAR_USER_AGENT`.

```bash
export SEC_EDGAR_USER_AGENT="auto-shock-car research contact@example.com"

# Candidate shock triggers (8-K / 6-K) and operational receipts (10-Q / 10-K / 20-F / 6-K)
auto-shock-car edgar-search --tickers F APTV --start 2018-01-01 --end 2024-12-31 \
  --out data/cache/edgar/insights.json

# Parse a local or cached filing without hitting the network
auto-shock-car edgar-parse tests/fixtures/edgar/sample_8k_plant_fire.html \
  --form-type 8-K --ticker NLC --cik 1234567 --accession 0001234567-21-000001 \
  --filing-date 2021-03-15 --report-date 2021-03-12 \
  --event-terms Riverton \
  --out data/cache/edgar/parsed_8k.json
```

The collector uses the official free endpoints:

- `https://www.sec.gov/files/company_tickers.json`
- `https://data.sec.gov/submissions/CIK##########.json`
- `https://efts.sec.gov/LATEST/search-index`
- `https://www.sec.gov/Archives/edgar/data/...`

Requests are cached under gitignored `data/cache/edgar/`, rate-limited to at most 5 requests/second, and retried on HTTP 429/503. A blank User-Agent fails immediately.

**Trigger vs ground truth.** 8-K and 6-K extracts become `EdgarShockCandidate` records: exogenous `t_0` events such as a plant fire, force majeure notice, or export-control disclosure. 10-Q, 10-K, 20-F, and 6-K extracts become `OperationalImpactReceipt` records with `role="evaluation_ground_truth"`. For 8-K and 6-K filings the collector also reads Exhibit 99 press releases and earnings releases, which is where foreign private issuers such as `TM`, `HMC`, `STLA`, and `MGA` typically disclose operational impact. Those receipts describe realized production cuts, downtime, shortages, or cost impacts after the fact. They are evaluation labels only and must never be joined into pre-event model features.

The default `DeterministicInsightExtractor` is keyword- and regex-based, including live-filing phrases such as `production disruption`, `restarting ... production`, `drop in automobile production`, `relocate production`, `key supplier`, and `supplier fire`. Optional `--event-terms` restricts matches to sentences that mention the shock. An LLM extractor can implement the same `InsightExtractor` protocol later without changing the pipeline.

## Layout

```
src/auto_shock_car/
  schemas.py    pydantic v2 records
  catalog.py    ticker and shock loaders
  prices.py     Yahoo v8 loader, cache, SPAC filter, offline fixtures
  calendar.py   exchange Day-0 alignment
  car.py        market + sector CAR engine
  graphs.py     point-in-time MultiDiGraph snapshots
  features.py   graph-structural features
  model.py      event-grouped baselines
  evaluation.py event bootstrap, sign/rank, placebo, shrinkage metrics
  validation.py catalog/graph validation and release manifest
  edgar.py      SEC EDGAR client, HTML cleaner, insight extractor
  cli.py        fetch-prices / build-panel / train-baseline / edgar-search / edgar-parse
data/
  tickers.csv
  shocks.csv
  graphs/
tests/
```

## License

MIT. See `LICENSE`.

## Current evidence limit

All seventeen shocks now have graph snapshots, but twelve are sparse exposure graphs whose firm breadth is limited to documented pre-event evidence and whose exposure weights are mostly judgmental. Training has ten graph events, validation three, and test four; pooled firm rows must not be read as independent observations, and sparse-graph reachability must not be read as a complete supplier census. No predictive skill has been demonstrated yet — zero/train-median baselines beat the graph models in the last live run — and no GNN or complex model is justified yet.
