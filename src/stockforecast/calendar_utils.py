"""Weekly date grid helpers for forecast windows."""

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class GridWeek:
    """A Friday in the grid and its warmup/window phase."""

    date: date
    phase: str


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


def gradeable_until(today: date, horizon_weeks: int) -> date:
    """Return the latest Friday with a target date no later than the last complete Friday."""
    if horizon_weeks < 0:
        raise ValueError("horizon_weeks must be non-negative")
    return last_complete_friday(today) - timedelta(weeks=horizon_weeks)
