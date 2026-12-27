from datetime import date

import pandas as pd

from auto_shock_car.catalog import ticker_map
from auto_shock_car.prices import apply_spac_filter, load_prices, parse_chart_payload


def test_spac_filter_drops_shell_rows(data_dir):
    catalog = ticker_map(str(data_dir))
    frame = pd.DataFrame(
        {
            "date": [date(2021, 7, 23), date(2021, 7, 26), date(2021, 7, 27)],
            "adj_close": [10.0, 24.0, 25.0],
            "close": [10.0, 24.0, 25.0],
            "ticker": ["LCID", "LCID", "LCID"],
        }
    )
    filtered = apply_spac_filter(frame, catalog["LCID"])
    assert list(filtered["date"]) == [date(2021, 7, 26), date(2021, 7, 27)]

    mp = pd.DataFrame(
        {
            "date": [date(2020, 11, 16), date(2020, 11, 17), date(2020, 11, 18)],
            "adj_close": [11.0, 18.0, 19.0],
            "close": [11.0, 18.0, 19.0],
            "ticker": ["MP", "MP", "MP"],
        }
    )
    filtered_mp = apply_spac_filter(mp, catalog["MP"])
    assert filtered_mp["date"].min() == date(2020, 11, 17)


def test_offline_loader_reads_fixtures_and_applies_spac(data_dir, fixture_price_dir):
    store = load_prices(
        tickers=["LCID", "MP", "F", "^GSPC"],
        data_dir=data_dir,
        offline=True,
        fixture_dir=fixture_price_dir,
        apply_spac=True,
    )
    assert store.get("LCID")["date"].min() >= date(2021, 7, 26)
    assert store.get("MP")["date"].min() >= date(2020, 11, 17)
    assert store.get("F")["date"].min() <= date(2010, 1, 5)


def test_parse_chart_payload_rejects_empty_series():
    payload = {
        "chart": {
            "result": [{"timestamp": [], "indicators": {"quote": [{"close": []}], "adjclose": [{"adjclose": []}]}}],
            "error": None,
        }
    }
    try:
        parse_chart_payload(payload, ticker="DCH", calendar="US")
        raised = False
    except Exception:
        raised = True
    assert raised


def test_parse_chart_payload_aligns_exchange_local_dates():
    # 2018-05-02 20:00 UTC is still 2018-05-02 in New York and already 2018-05-03 in Tokyo.
    ts = 1525291200  # 2018-05-02 20:00:00 UTC
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [ts],
                    "indicators": {
                        "quote": [{"close": [10.5]}],
                        "adjclose": [{"adjclose": [10.4]}],
                    },
                }
            ],
            "error": None,
        }
    }
    us = parse_chart_payload(payload, ticker="F", calendar="US")
    jp = parse_chart_payload(payload, ticker="7201.T", calendar="JP")
    assert us.loc[0, "date"] == date(2018, 5, 2)
    assert jp.loc[0, "date"] == date(2018, 5, 3)
    assert us.loc[0, "adj_close"] == 10.4
