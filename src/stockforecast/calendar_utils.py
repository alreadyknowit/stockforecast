"""Weekly date grid helpers for forecast windows."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from stockforecast.store import Store


@dataclass(frozen=True)
class GridWeek:
    """A Friday in the grid and its warmup/window phase."""

    date: date
    phase: str


def grid_as_of(friday: date) -> datetime:
    """Return the point-in-time cutoff for a Friday grid row."""
    if friday.weekday() != 4:
        raise ValueError("grid_as_of requires a Friday")
    return datetime.combine(friday, time(21), tzinfo=timezone.utc)


def last_complete_friday(today: date) -> date:
    """Return the most recent Friday on or before today."""
    days_since_friday = (today.weekday() - 4) % 7
    return today - timedelta(days=days_since_friday)


def weekly_grid(today: date, warmup_weeks: int, window_weeks: int) -> list[GridWeek]:
    """Return Friday dates oldest first, labeled as warmup or forecast window."""
    if warmup_weeks < 0 or window_weeks < 0:
        raise ValueError("warmup_weeks and window_weeks must be non-negative")

    # This grid uses calendar Fridays and does not adjust for market holidays.
    count = warmup_weeks + window_weeks
    last_friday = last_complete_friday(today)
    first_friday = last_friday - timedelta(weeks=count - 1) if count else last_friday
    return [
        GridWeek(
            date=first_friday + timedelta(weeks=index),
            phase="warmup" if index < warmup_weeks else "window",
        )
        for index in range(count)
    ]


def grid_lengths(settings: object, today: date) -> tuple[int, int]:
    """(warmup weeks, window weeks) of the configured grid on ``today``.

    rolling (or settings without ``grid_mode``): the configured warmup_weeks and
    window_weeks. expanding: every Friday from ``grid_start`` to the latest
    completed Friday; the first warmup_weeks are warmup, the rest window.
    """
    mode = getattr(settings, "grid_mode", "rolling")
    warmup = int(settings.warmup_weeks)
    if mode == "rolling":
        return warmup, int(settings.window_weeks)
    if mode != "expanding":
        raise ValueError(f"unknown grid_mode {mode!r}")
    start = settings.grid_start
    if start is None:
        raise ValueError("grid_mode expanding needs grid_start")
    last_friday = last_complete_friday(today)
    total = (last_friday - start).days // 7 + 1 if last_friday >= start else 0
    first = min(warmup, total)
    return first, total - first


def project_grid(settings: object, today: date) -> list[GridWeek]:
    """The configured weekly grid (``grid_mode``) on ``today``."""
    warmup, window = grid_lengths(settings, today)
    return weekly_grid(today, warmup, window)


def gradeable_until(today: date, horizon_weeks: int) -> date:
    """Return the latest Friday with a target date no later than the last complete Friday."""
    if horizon_weeks < 0:
        raise ValueError("horizon_weeks must be non-negative")
    return last_complete_friday(today) - timedelta(weeks=horizon_weeks)


def trading_days(store: Store, start: date, end: date) -> list[date]:
    """Return covered SPY trading dates for an inclusive range."""
    missing = store.missing_ranges(
        "global", "price_daily", "SPY", start, end, retry_missing=True
    )
    if missing:
        ranges = ", ".join(
            f"{range_start} through {range_end}" for range_start, range_end in missing
        )
        raise ValueError(
            f"SPY price_daily is not fully covered for {start} through {end} ({ranges}); "
            "run `stockforecast fetch prices` first."
        )
    observations = store.query_observations(
        scope="global",
        dataset="price_daily",
        key="SPY",
        field="close",
        event_from=start,
        event_to=end,
    )
    return sorted({pd.Timestamp(value).date() for value in observations["event_time"]})


def grid_trading_date(friday: date, trading_dates: list[date]) -> date:
    """Map a Friday to the latest stored trading date on or before it."""
    ordered_dates = sorted(trading_dates)
    index = bisect_right(ordered_dates, friday) - 1
    if index < 0:
        raise ValueError(f"No trading date on or before {friday}")
    return ordered_dates[index]


def session_close_utc(
    day: date, close_time: str = "16:00", market_timezone: str = "America/New_York"
) -> datetime:
    """Return a session's closing time in UTC, honoring the exchange's DST rules.

    16:00 America/New_York is 21:00 UTC in winter (EST) and 20:00 UTC in summer (EDT).
    """
    hour, minute = (int(part) for part in close_time.split(":"))
    local = datetime.combine(day, time(hour, minute), tzinfo=ZoneInfo(market_timezone))
    return local.astimezone(timezone.utc)


def next_weekday(day: date) -> date:
    """Return the next Monday-to-Friday date after a day (holidays are not known here)."""
    candidate = day + timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate
