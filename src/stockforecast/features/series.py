"""Small read-only views over visible (as-of) observation rows of one series."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Obs:
    """One visible observation: its period, value, and when it became known."""

    event: date
    value: float
    available: datetime
    age_days: float

    def describe(self) -> dict[str, Any]:
        return {
            "event_time": self.event.isoformat(),
            "value": self.value,
            "available_time": self.available.isoformat(sep=" "),
            "age_days": round(self.age_days, 3),
        }


def utc_naive(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


class SeriesView:
    """Visible observations of one field, sorted by event date.

    Observations describing periods after as_of are dropped unless
    ``future_events`` is set (forecasts such as SEP projections legitimately
    describe future years; they are still only visible by available_time).
    """

    def __init__(
        self,
        name: str,
        rows: pd.DataFrame,
        as_of: datetime,
        field: str | None = None,
        future_events: bool = False,
    ):
        self.name = name
        cutoff = utc_naive(as_of)
        self.as_of = cutoff
        observations: list[Obs] = []
        if not rows.empty:
            selected = rows
            if field is not None:
                selected = selected.loc[selected["field"].astype(str) == field]
            for row in selected.itertuples(index=False):
                value = row.value_num
                if value is None or pd.isna(value):
                    continue
                available = pd.Timestamp(row.available_time).to_pydatetime()
                if available > cutoff:
                    # Defensive: visible rows never exceed the cutoff.
                    continue
                observations.append(
                    Obs(
                        event=pd.Timestamp(row.event_time).date(),
                        value=float(value),
                        available=available,
                        age_days=(cutoff - available).total_seconds() / 86400.0,
                    )
                )
        observations.sort(key=lambda item: item.event)
        self.observations = [
            item for item in observations if future_events or item.event <= cutoff.date()
        ]
        self._events = [item.event for item in self.observations]
        self._by_event = {item.event: item for item in self.observations}

    def __len__(self) -> int:
        return len(self.observations)

    def latest(self) -> Obs | None:
        return self.observations[-1] if self.observations else None

    def on_or_before(self, day: date) -> Obs | None:
        index = bisect_right(self._events, day) - 1
        return self.observations[index] if index >= 0 else None

    def exact(self, day: date) -> Obs | None:
        return self._by_event.get(day)

    def window(self, start_exclusive: date, end_inclusive: date) -> list[Obs]:
        return [item for item in self.observations if start_exclusive < item.event <= end_inclusive]

    def last_n(self, count: int, end_inclusive: date) -> list[Obs]:
        index = bisect_right(self._events, end_inclusive)
        return self.observations[max(0, index - count) : index]


def months_before(day: date, months: int) -> date:
    """Return the same day-of-month ``months`` earlier (used for month-start events)."""
    total = day.year * 12 + (day.month - 1) - months
    return date(total // 12, total % 12 + 1, day.day)


__all__ = ["Obs", "SeriesView", "months_before", "utc_naive"]
