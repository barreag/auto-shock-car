from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from auto_shock_car.catalog import load_shocks, load_tickers
from auto_shock_car.schemas import (
    CarObservation,
    GraphEdge,
    ModelEvalResult,
    ShockRecord,
    TickerRecord,
)


def test_ticker_catalog_counts_and_fixes(data_dir):
    rows = load_tickers(str(data_dir))
    firms = [r for r in rows if r.is_firm]
    benches = [r for r in rows if not r.is_firm]
    assert len(firms) == 58
    assert len(benches) == 11
    assert sum(r.group == "OEM" for r in firms) == 16
    tickers = {r.ticker for r in rows}
    gm = next(r for r in rows if r.ticker == "GM")
    assert gm.name == "General Motors Company"
    assert gm.group == "OEM"
    assert gm.exchange == "NYSE"
    assert gm.hq_country == "US"
    assert gm.listing_start == date(2010, 11, 18)
    assert "DCH" in tickers
    assert "AXL" not in tickers
    assert "SHA0.DE" in tickers
    assert "SHA.DE" not in tickers
    assert "FRVIA.PA" in tickers
    lcid = next(r for r in rows if r.ticker == "LCID")
    mp = next(r for r in rows if r.ticker == "MP")
    assert lcid.post_spac_start_date == date(2021, 7, 26)
    assert mp.post_spac_start_date == date(2020, 11, 17)


def test_shock_catalog_splits_and_overlaps(data_dir):
    shocks = load_shocks(str(data_dir))
    assert len(shocks) == 17
    by_split = {}
    for shock in shocks:
        by_split.setdefault(shock.split, []).append(shock.shock_id)
        assert shock.event_timestamp_utc.tzinfo is not None
        assert shock.source_url.startswith("http")
    assert by_split["train"] == ["S01", "S02", "S03", "S04", "S05", "S06", "S08", "S09", "S14", "S15"]
    assert by_split["val"] == ["S10", "S11", "S16"]
    assert by_split["test"] == ["S07", "S12", "S13", "S17"]
    overlap = {s.shock_id for s in shocks if s.overlap_flag}
    assert overlap == {"S05", "S06", "S08", "S15"}


def test_schema_rejects_lookahead_edge_shape():
    edge = GraphEdge(
        source="MERIDIAN",
        target="F",
        edge_type="SUPPLIES",
        evidence_date=date(2010, 12, 27),
        source_url="https://industrytoday.com/raising-the-metallic-bar/",
        citation="Industry Today 2010",
        confidence=0.8,
    )
    assert edge.edge_type == "SUPPLIES"
    with pytest.raises(ValidationError):
        GraphEdge(
            source="F",
            target="UnitedStates",
            edge_type="HQ_IN",
            evidence_date=date(2010, 1, 4),
            source_url="https://example.com",
            citation="bad country",
            confidence=0.5,
        )


def test_car_and_eval_schemas():
    obs = CarObservation(
        shock_id="S03",
        ticker="F",
        group="OEM",
        split="train",
        calendar="US",
        currency="USD",
        day0=date(2018, 5, 2),
        holiday_delayed=False,
        overlap_flag=False,
        market_benchmark="^GSPC",
        sector_benchmark="CARZ",
        sector_fallback=False,
        n_estimation=111,
        alpha=0.0,
        beta_market=1.0,
        beta_sector=0.2,
        car_0_1=-0.01,
        car_0_5=-0.02,
        car_0_20=-0.03,
        scar_0_20=-1.1,
    )
    assert obs.car_0_5 == -0.02
    result = ModelEvalResult(
        model_name="ridge",
        split="val",
        shock_id="S10",
        target="car_0_5",
        n=50,
        mae=0.01,
        rmse=0.02,
        spearman=0.3,
    )
    assert result.n == 50
    with pytest.raises(ValidationError):
        ShockRecord(
            shock_id="S99",
            event_date=date(2020, 1, 1),
            event_timestamp_utc=datetime(2020, 1, 1, 0, 0),
            name="naive timestamp",
            failure_mode="natural_disaster_plant_fire",
            primary_shocked_node="US",
            primary_shocked_country="US",
            split="train",
            overlap_flag=False,
            source_citation="x",
            source_url="https://example.com",
        )
    aware = ShockRecord(
        shock_id="S99",
        event_date=date(2020, 1, 1),
        event_timestamp_utc=datetime(2020, 1, 1, 0, 0, tzinfo=UTC),
        name="aware timestamp",
        failure_mode="natural_disaster_plant_fire",
        primary_shocked_node="US",
        primary_shocked_country="US",
        split="train",
        overlap_flag=False,
        source_citation="x",
        source_url="https://example.com",
    )
    assert aware.shock_id == "S99"


def test_ticker_record_empty_spac():
    row = TickerRecord(
        ticker="F",
        name="Ford Motor Company",
        group="OEM",
        exchange="NYSE",
        currency="USD",
        calendar="US",
        hq_country="US",
        market_benchmark="^GSPC",
        sector_benchmark="CARZ",
        listing_start="2010-01-04",
        post_spac_start_date="",
    )
    assert row.post_spac_start_date is None
