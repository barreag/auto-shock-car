from datetime import date, datetime, timezone

from auto_shock_car.calendar import resolve_day0
from auto_shock_car.catalog import shock_map


def test_noto_day0_japan_delayed_to_jan_4(data_dir):
    shock = shock_map(str(data_dir))["S07"]
    jp = resolve_day0("JP", shock.event_timestamp_utc)
    us = resolve_day0("US", shock.event_timestamp_utc)
    de = resolve_day0("DE", shock.event_timestamp_utc)
    assert jp.day0 == date(2024, 1, 4)
    assert jp.holiday_delayed is True
    assert us.day0 == date(2024, 1, 2)
    assert de.day0 == date(2024, 1, 2)


def test_texas_freeze_presidents_day_and_china_new_year(data_dir):
    shock = shock_map(str(data_dir))["S04"]
    us = resolve_day0("US", shock.event_timestamp_utc)
    jp = resolve_day0("JP", shock.event_timestamp_utc)
    cn = resolve_day0("CN", shock.event_timestamp_utc)
    assert us.day0 == date(2021, 2, 16)
    assert us.holiday_delayed is True
    assert jp.day0 == date(2021, 2, 15)
    assert cn.day0 == date(2021, 2, 18)
    assert cn.holiday_delayed is True


def test_ila_strike_korea_holiday_and_china_golden_week(data_dir):
    shock = shock_map(str(data_dir))["S17"]
    us = resolve_day0("US", shock.event_timestamp_utc)
    kr = resolve_day0("KR", shock.event_timestamp_utc)
    cn = resolve_day0("CN", shock.event_timestamp_utc)
    jp = resolve_day0("JP", shock.event_timestamp_utc)
    assert us.day0 == date(2024, 10, 1)
    assert jp.day0 == date(2024, 10, 1)
    assert kr.day0 == date(2024, 10, 2)
    assert kr.holiday_delayed is True
    assert cn.day0 == date(2024, 10, 8)
    assert cn.holiday_delayed is True


def test_reciprocal_tariffs_after_us_close_shift_day0(data_dir):
    shock = shock_map(str(data_dir))["S13"]
    for calendar in ("US", "JP", "DE", "FR", "KR", "CN"):
        result = resolve_day0(calendar, shock.event_timestamp_utc)
        assert result.day0 == date(2025, 4, 3)


def test_tohoku_tokyo_day0_is_event_day(data_dir):
    shock = shock_map(str(data_dir))["S01"]
    jp = resolve_day0("JP", shock.event_timestamp_utc)
    us = resolve_day0("US", shock.event_timestamp_utc)
    assert jp.day0 == date(2011, 3, 11)
    assert us.day0 == date(2011, 3, 11)


def test_session_must_close_after_event_timestamp():
    # 15:10 JST is after the Tokyo cash close, so Day 0 is the next Tokyo session.
    ts = datetime(2021, 3, 19, 6, 10, tzinfo=timezone.utc)  # 15:10 JST
    jp = resolve_day0("JP", ts)
    assert jp.day0 == date(2021, 3, 22)
