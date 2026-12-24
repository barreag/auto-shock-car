"""Exchange-aware Day-0 alignment from a UTC shock timestamp."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

# Close times are local to each cash equity session.
EXCHANGE_TZ: dict[str, str] = {
    "US": "America/New_York",
    "JP": "Asia/Tokyo",
    "DE": "Europe/Berlin",
    "FR": "Europe/Paris",
    "KR": "Asia/Seoul",
    "CN": "Asia/Shanghai",
}

EXCHANGE_CLOSE: dict[str, time] = {
    "US": time(16, 0),
    "JP": time(15, 0),
    "DE": time(17, 30),
    "FR": time(17, 30),
    "KR": time(15, 30),
    "CN": time(15, 0),
}

# Holiday closures that change Day 0 for catalog shocks, plus New Year / Golden Week
# windows used by the offline calendar. Live panels prefer dates observed in prices.
HOLIDAYS: dict[str, frozenset[date]] = {
    "US": frozenset(
        {
            date(2011, 1, 17),
            date(2011, 2, 21),
            date(2011, 4, 22),
            date(2011, 5, 30),
            date(2011, 7, 4),
            date(2011, 9, 5),
            date(2011, 11, 24),
            date(2011, 12, 26),
            date(2018, 1, 1),
            date(2018, 1, 15),
            date(2018, 2, 19),
            date(2018, 3, 30),
            date(2018, 5, 28),
            date(2018, 7, 4),
            date(2018, 9, 3),
            date(2018, 11, 22),
            date(2018, 12, 5),
            date(2018, 12, 25),
            date(2021, 1, 1),
            date(2021, 1, 18),
            date(2021, 2, 15),  # Presidents Day; Texas freeze Day 0 slips to Feb 16
            date(2021, 4, 2),
            date(2021, 5, 31),
            date(2021, 7, 5),
            date(2021, 9, 6),
            date(2021, 11, 25),
            date(2021, 12, 24),
            date(2022, 1, 17),
            date(2022, 2, 21),
            date(2022, 4, 15),
            date(2022, 5, 30),
            date(2022, 6, 20),
            date(2022, 7, 4),
            date(2022, 9, 5),
            date(2022, 11, 24),
            date(2022, 12, 26),
            date(2023, 1, 2),
            date(2023, 1, 16),
            date(2023, 2, 20),
            date(2023, 4, 7),
            date(2023, 5, 29),
            date(2023, 6, 19),
            date(2023, 7, 4),
            date(2023, 9, 4),
            date(2023, 11, 23),
            date(2023, 12, 25),
            date(2024, 1, 1),
            date(2024, 1, 15),
            date(2024, 2, 19),
            date(2024, 3, 29),
            date(2024, 5, 27),
            date(2024, 6, 19),
            date(2024, 7, 4),
            date(2024, 9, 2),
            date(2024, 11, 28),
            date(2024, 12, 25),
            date(2025, 1, 1),
            date(2025, 1, 9),
            date(2025, 1, 20),
            date(2025, 2, 17),
            date(2025, 4, 18),
            date(2025, 5, 26),
            date(2025, 6, 19),
            date(2025, 7, 4),
            date(2025, 9, 1),
            date(2025, 11, 27),
            date(2025, 12, 25),
        }
    ),
    "JP": frozenset(
        {
            date(2011, 1, 3),
            date(2011, 1, 10),
            date(2011, 2, 11),
            date(2011, 3, 21),
            date(2011, 4, 29),
            date(2011, 5, 3),
            date(2011, 5, 4),
            date(2011, 5, 5),
            date(2011, 7, 18),
            date(2011, 9, 19),
            date(2011, 9, 23),
            date(2011, 10, 10),
            date(2011, 11, 3),
            date(2011, 11, 23),
            date(2011, 12, 23),
            date(2018, 1, 1),
            date(2018, 1, 2),
            date(2018, 1, 3),
            date(2018, 1, 8),
            date(2018, 2, 12),
            date(2018, 3, 21),
            date(2018, 4, 30),
            date(2018, 5, 3),
            date(2018, 5, 4),
            date(2018, 5, 5),
            date(2021, 1, 1),
            date(2021, 1, 11),
            date(2021, 2, 11),
            date(2021, 2, 23),
            date(2021, 3, 20),
            date(2021, 4, 29),
            date(2021, 5, 3),
            date(2021, 5, 4),
            date(2021, 5, 5),
            date(2022, 1, 3),
            date(2022, 1, 10),
            date(2022, 2, 11),
            date(2022, 2, 23),
            date(2022, 3, 21),
            date(2023, 1, 2),
            date(2023, 1, 3),
            date(2023, 1, 9),
            date(2024, 1, 1),
            date(2024, 1, 2),
            date(2024, 1, 3),  # Noto: Tokyo reopens Jan 4
            date(2024, 1, 8),
            date(2024, 2, 12),
            date(2024, 2, 23),
            date(2024, 3, 20),
            date(2024, 4, 29),
            date(2024, 5, 3),
            date(2024, 5, 6),
            date(2024, 10, 14),
            date(2024, 11, 4),
            date(2025, 1, 1),
            date(2025, 1, 2),
            date(2025, 1, 3),
            date(2025, 1, 13),
        }
    ),
    "DE": frozenset(
        {
            date(2011, 4, 22),
            date(2011, 4, 25),
            date(2011, 6, 2),
            date(2011, 6, 13),
            date(2011, 12, 26),
            date(2018, 1, 1),
            date(2018, 3, 30),
            date(2018, 4, 2),
            date(2018, 5, 1),
            date(2018, 5, 21),
            date(2018, 12, 24),
            date(2018, 12, 25),
            date(2018, 12, 26),
            date(2021, 1, 1),
            date(2021, 4, 2),
            date(2021, 4, 5),
            date(2021, 5, 24),
            date(2021, 12, 24),
            date(2021, 12, 31),
            date(2022, 4, 15),
            date(2022, 4, 18),
            date(2022, 12, 26),
            date(2023, 1, 1),
            date(2023, 4, 7),
            date(2023, 4, 10),
            date(2023, 5, 1),
            date(2023, 12, 25),
            date(2023, 12, 26),
            date(2024, 1, 1),
            date(2024, 3, 29),
            date(2024, 4, 1),
            date(2024, 5, 1),
            date(2024, 12, 24),
            date(2024, 12, 25),
            date(2024, 12, 26),
            date(2025, 1, 1),
            date(2025, 4, 18),
            date(2025, 4, 21),
            date(2025, 5, 1),
            date(2025, 12, 24),
            date(2025, 12, 25),
            date(2025, 12, 26),
        }
    ),
    "FR": frozenset(
        {
            date(2011, 4, 22),
            date(2011, 4, 25),
            date(2011, 6, 2),
            date(2011, 6, 13),
            date(2011, 12, 26),
            date(2018, 1, 1),
            date(2018, 3, 30),
            date(2018, 4, 2),
            date(2018, 5, 1),
            date(2018, 5, 10),
            date(2018, 5, 21),
            date(2018, 12, 25),
            date(2018, 12, 26),
            date(2021, 1, 1),
            date(2021, 4, 2),
            date(2021, 4, 5),
            date(2021, 5, 24),
            date(2021, 12, 24),
            date(2022, 4, 15),
            date(2022, 4, 18),
            date(2023, 4, 7),
            date(2023, 4, 10),
            date(2023, 5, 1),
            date(2023, 12, 25),
            date(2023, 12, 26),
            date(2024, 1, 1),
            date(2024, 3, 29),
            date(2024, 4, 1),
            date(2024, 5, 1),
            date(2024, 12, 25),
            date(2024, 12, 26),
            date(2025, 1, 1),
            date(2025, 4, 18),
            date(2025, 4, 21),
            date(2025, 5, 1),
            date(2025, 12, 25),
            date(2025, 12, 26),
        }
    ),
    "KR": frozenset(
        {
            date(2011, 1, 1),
            date(2011, 2, 2),
            date(2011, 2, 3),
            date(2011, 2, 4),
            date(2018, 1, 1),
            date(2018, 2, 15),
            date(2018, 2, 16),
            date(2018, 3, 1),
            date(2018, 5, 1),
            date(2018, 5, 7),
            date(2018, 5, 22),
            date(2018, 6, 6),
            date(2018, 6, 13),
            date(2018, 8, 15),
            date(2018, 9, 24),
            date(2018, 9, 25),
            date(2018, 9, 26),
            date(2018, 10, 3),
            date(2018, 10, 9),
            date(2018, 12, 25),
            date(2021, 1, 1),
            date(2021, 2, 11),
            date(2021, 2, 12),
            date(2021, 3, 1),
            date(2021, 5, 5),
            date(2021, 5, 19),
            date(2022, 1, 31),
            date(2022, 2, 1),
            date(2022, 2, 2),
            date(2022, 3, 1),
            date(2022, 3, 9),
            date(2023, 1, 23),
            date(2023, 1, 24),
            date(2023, 5, 5),
            date(2023, 10, 2),
            date(2023, 10, 3),
            date(2024, 1, 1),
            date(2024, 2, 9),
            date(2024, 2, 12),
            date(2024, 3, 1),
            date(2024, 4, 10),
            date(2024, 5, 6),
            date(2024, 5, 15),
            date(2024, 6, 6),
            date(2024, 8, 15),
            date(2024, 9, 16),
            date(2024, 9, 17),
            date(2024, 9, 18),
            date(2024, 10, 1),  # temporary Armed Forces Day close
            date(2024, 10, 3),
            date(2024, 10, 9),
            date(2024, 12, 25),
            date(2024, 12, 31),
            date(2025, 1, 1),
            date(2025, 1, 28),
            date(2025, 1, 29),
            date(2025, 1, 30),
        }
    ),
    "CN": frozenset(
        {
            date(2011, 1, 3),
            date(2011, 2, 2),
            date(2011, 2, 3),
            date(2011, 2, 4),
            date(2011, 2, 7),
            date(2011, 2, 8),
            date(2011, 4, 4),
            date(2011, 4, 5),
            date(2011, 5, 2),
            date(2011, 6, 6),
            date(2011, 9, 12),
            date(2011, 10, 3),
            date(2011, 10, 4),
            date(2011, 10, 5),
            date(2011, 10, 6),
            date(2011, 10, 7),
            date(2018, 1, 1),
            date(2018, 2, 15),
            date(2018, 2, 16),
            date(2018, 2, 19),
            date(2018, 2, 20),
            date(2018, 2, 21),
            date(2018, 4, 5),
            date(2018, 4, 6),
            date(2018, 4, 30),
            date(2018, 5, 1),
            date(2018, 6, 18),
            date(2018, 9, 24),
            date(2018, 10, 1),
            date(2018, 10, 2),
            date(2018, 10, 3),
            date(2018, 10, 4),
            date(2018, 10, 5),
            date(2021, 1, 1),
            date(2021, 2, 11),
            date(2021, 2, 12),
            date(2021, 2, 15),
            date(2021, 2, 16),
            date(2021, 2, 17),  # China New Year; Texas freeze Day 0 is Feb 18
            date(2021, 4, 5),
            date(2021, 5, 3),
            date(2021, 5, 4),
            date(2021, 5, 5),
            date(2021, 6, 14),
            date(2021, 9, 20),
            date(2021, 9, 21),
            date(2021, 10, 1),
            date(2021, 10, 4),
            date(2021, 10, 5),
            date(2021, 10, 6),
            date(2021, 10, 7),
            date(2022, 1, 3),
            date(2022, 1, 31),
            date(2022, 2, 1),
            date(2022, 2, 2),
            date(2022, 2, 3),
            date(2022, 2, 4),
            date(2022, 4, 4),
            date(2022, 4, 5),
            date(2022, 5, 2),
            date(2022, 5, 3),
            date(2022, 5, 4),
            date(2022, 10, 3),
            date(2022, 10, 4),
            date(2022, 10, 5),
            date(2022, 10, 6),
            date(2022, 10, 7),
            date(2023, 1, 2),
            date(2023, 1, 23),
            date(2023, 1, 24),
            date(2023, 1, 25),
            date(2023, 1, 26),
            date(2023, 1, 27),
            date(2023, 10, 2),
            date(2023, 10, 3),
            date(2023, 10, 4),
            date(2023, 10, 5),
            date(2023, 10, 6),
            date(2024, 1, 1),
            date(2024, 2, 9),
            date(2024, 2, 12),
            date(2024, 2, 13),
            date(2024, 2, 14),
            date(2024, 2, 15),
            date(2024, 2, 16),
            date(2024, 4, 4),
            date(2024, 4, 5),
            date(2024, 5, 1),
            date(2024, 5, 2),
            date(2024, 5, 3),
            date(2024, 6, 10),
            date(2024, 9, 16),
            date(2024, 9, 17),
            date(2024, 10, 1),
            date(2024, 10, 2),
            date(2024, 10, 3),
            date(2024, 10, 4),
            date(2024, 10, 7),  # Golden Week; ILA strike Day 0 is Oct 8
            date(2025, 1, 1),
            date(2025, 1, 28),
            date(2025, 1, 29),
            date(2025, 1, 30),
            date(2025, 1, 31),
            date(2025, 2, 3),
            date(2025, 2, 4),
            date(2025, 4, 4),
            date(2025, 5, 1),
            date(2025, 5, 2),
            date(2025, 5, 5),
            date(2025, 10, 1),
            date(2025, 10, 2),
            date(2025, 10, 3),
            date(2025, 10, 6),
            date(2025, 10, 7),
            date(2025, 10, 8),
        }
    ),
}


@dataclass(frozen=True)
class Day0Result:
    calendar: str
    day0: date
    holiday_delayed: bool
    session_close_utc: datetime
    naive_day0: date


def session_close_utc(calendar: str, session_date: date) -> datetime:
    tz = ZoneInfo(EXCHANGE_TZ[calendar])
    local_close = datetime.combine(session_date, EXCHANGE_CLOSE[calendar], tzinfo=tz)
    return local_close.astimezone(timezone.utc)


def is_weekend(session_date: date) -> bool:
    return session_date.weekday() >= 5


def is_holiday(calendar: str, session_date: date) -> bool:
    return session_date in HOLIDAYS.get(calendar, frozenset())


def is_open_session(calendar: str, session_date: date, trading_dates: set[date] | None = None) -> bool:
    if trading_dates is not None:
        return session_date in trading_dates
    return (not is_weekend(session_date)) and (not is_holiday(calendar, session_date))


def iter_candidate_dates(start: date, horizon_days: int = 21) -> list[date]:
    return [start + timedelta(days=offset) for offset in range(horizon_days)]


def naive_day0(calendar: str, event_timestamp_utc: datetime) -> date:
    """First weekday session whose close is after the event, ignoring holidays."""
    ts = event_timestamp_utc.astimezone(timezone.utc)
    local_date = ts.astimezone(ZoneInfo(EXCHANGE_TZ[calendar])).date()
    for candidate in iter_candidate_dates(local_date - timedelta(days=1), horizon_days=14):
        if is_weekend(candidate):
            continue
        if session_close_utc(calendar, candidate) > ts:
            return candidate
    raise RuntimeError(f"Could not find naive Day 0 for {calendar} at {ts.isoformat()}")


def resolve_day0(
    calendar: str,
    event_timestamp_utc: datetime,
    trading_dates: set[date] | None = None,
    max_calendar_days: int = 14,
) -> Day0Result:
    """Day 0 is the first session on `calendar` that closes after the UTC event timestamp."""
    if calendar not in EXCHANGE_TZ:
        raise KeyError(f"Unknown calendar {calendar}")
    ts = event_timestamp_utc.astimezone(timezone.utc)
    local_date = ts.astimezone(ZoneInfo(EXCHANGE_TZ[calendar])).date()
    start = local_date - timedelta(days=1)
    chosen: date | None = None
    for candidate in iter_candidate_dates(start, horizon_days=max_calendar_days + 2):
        if not is_open_session(calendar, candidate, trading_dates=trading_dates):
            continue
        close_utc = session_close_utc(calendar, candidate)
        if close_utc > ts:
            chosen = candidate
            break
    if chosen is None:
        raise RuntimeError(
            f"No Day-0 session for calendar={calendar} after {ts.isoformat()} "
            f"within {max_calendar_days} days"
        )
    naive = naive_day0(calendar, ts)
    delayed = chosen > naive
    return Day0Result(
        calendar=calendar,
        day0=chosen,
        holiday_delayed=delayed,
        session_close_utc=session_close_utc(calendar, chosen),
        naive_day0=naive,
    )


def trading_dates_from_index(index) -> set[date]:
    dates: set[date] = set()
    for value in index:
        if hasattr(value, "date"):
            dates.add(value.date())
        else:
            dates.add(date.fromisoformat(str(value)[:10]))
    return dates
