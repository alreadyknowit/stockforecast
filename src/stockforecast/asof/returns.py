"""Fetch-independent total-return index built from visible raw price rows.

Definition (one symbol, days d_0 < d_1 < ... with a visible close):

  close_b(d)    = close(d) x B(d)        one split basis for every row
  dividend_b(d) = dividend(d) x B(d)     cash dividend with ex-date d, same basis
  f(d_i)        = (close_b(d_i) + dividend_b(d_i)) / close_b(d_{i-1})
  I(d_0) = 1,   I(d_i) = I(d_{i-1}) x f(d_i)

B(d) undoes the provider's split rescaling with the same reconstruction used
for market cap: a stored close is split-adjusted to its own fetch date, so
``close x product of split ratios with ex-date in (d, fetch date]`` is the
quote actually traded on d. Dividing by the split ratios with ex-date in
(d, reference] then puts every row on the share basis of the reference date
(the index's end date). Only close, dividend and split_ratio rows are read;
the provider's adj_close (rescaled by every dividend up to the fetch date) is
never used, so the index does not depend on when or in how many fetches the
rows were stored.

The index is a ratio tool only: its level has no meaning and must never be
used as a feature. A missing trading day breaks the chain: the next day
starts a new segment, and every ratio across segments is NULL with the gap
named in the reason. Nothing is filled.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from stockforecast.asof.ledger import LedgerView
    from stockforecast.store import Store

INDEX_COLUMNS = ("tr_index", "tr_segment", "tr_gap")


@dataclass(frozen=True)
class IndexGap:
    """A stretch of days that breaks the chain (no usable close)."""

    start: date
    end: date
    reason: str

    def describe(self) -> str:
        span = str(self.start) if self.start == self.end else f"{self.start}..{self.end}"
        return f"{span}: {self.reason}"


@dataclass(frozen=True)
class IndexRatio:
    """A ratio of index levels, or NULL with the reason."""

    value: float | None
    reason: str | None = None


@dataclass(frozen=True)
class IndexDay:
    """One day of the index together with the raw inputs that produced it."""

    day: date
    level: float
    segment: int
    factor: float | None
    gap: str | None
    close: float | None = None
    dividend: float | None = None
    split_ratio: float | None = None
    basis_date: date | None = None
    basis_factor: float | None = None


class TotalReturnIndex:
    """Daily total-return index levels split into gap-free segments."""

    def __init__(self, symbol: str, days: list[IndexDay], gaps: list[IndexGap]) -> None:
        self.symbol = symbol
        self.rows = sorted(days, key=lambda item: item.day)
        self.gaps = sorted(gaps, key=lambda item: (item.start, item.end))
        self.days = [item.day for item in self.rows]
        self._by_day = {item.day: item for item in self.rows}

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_frame(cls, symbol: str, frame: pd.DataFrame) -> TotalReturnIndex:
        """Rebuild from a frame carrying ``event_time``, ``tr_index``, ``tr_segment``, ``tr_gap``.

        Rows with a NULL ``tr_index`` are ignored; a ``tr_gap`` text on a row
        marks the gap that started its segment.
        """
        if frame.empty or "tr_index" not in frame:
            return cls(symbol, [], [])
        days: list[IndexDay] = []
        gaps: list[IndexGap] = []
        previous: date | None = None
        segments = frame["tr_segment"] if "tr_segment" in frame else pd.Series(0, frame.index)
        reasons = frame["tr_gap"] if "tr_gap" in frame else pd.Series(None, frame.index)
        for event, level, segment, gap in zip(
            frame["event_time"], frame["tr_index"], segments, reasons
        ):
            if level is None or pd.isna(level):
                continue
            day = pd.Timestamp(event).date()
            text = None if gap is None or (isinstance(gap, float) and pd.isna(gap)) else str(gap)
            if text and previous is not None:
                gaps.append(IndexGap(previous, day, text))
            days.append(
                IndexDay(
                    day=day,
                    level=float(level),
                    segment=int(segment) if pd.notna(segment) else 0,
                    factor=None,
                    gap=text,
                )
            )
            previous = day
        return cls(symbol, days, gaps)

    # ------------------------------------------------------------------ lookups

    def __len__(self) -> int:
        return len(self.rows)

    def level(self, day: date) -> float | None:
        item = self._by_day.get(day)
        return None if item is None else item.level

    def segment(self, day: date) -> int | None:
        item = self._by_day.get(day)
        return None if item is None else item.segment

    def on_or_before(self, day: date) -> date | None:
        candidates = [value for value in self.days if value <= day]
        return candidates[-1] if candidates else None

    def gap_reason(self, start: date, end: date) -> str | None:
        """None when ``start`` and ``end`` are linked by an unbroken chain."""
        for day in (start, end):
            if day not in self._by_day:
                return f"{self.symbol} total-return index has no value on {day}"
        if self._by_day[start].segment == self._by_day[end].segment:
            return None
        crossed = [
            item.describe()
            for item in self.gaps
            if item.end > min(start, end) and item.start < max(start, end)
        ]
        detail = "; ".join(crossed) if crossed else "chain break"
        return (
            f"{self.symbol} total-return chain broken between {min(start, end)} and "
            f"{max(start, end)} ({detail})"
        )

    def ratio(self, start: date, end: date) -> IndexRatio:
        """I(end) / I(start), or NULL with a reason."""
        reason = self.gap_reason(start, end)
        if reason:
            return IndexRatio(None, reason)
        return IndexRatio(self._by_day[end].level / self._by_day[start].level)

    def mean_ratio(self, base: date, days: Iterable[date]) -> IndexRatio:
        """mean(I(day) for days) / I(base); every day must share the base's segment."""
        days = list(days)
        if not days:
            return IndexRatio(None, "no days to average")
        for day in days:
            reason = self.gap_reason(base, day)
            if reason:
                return IndexRatio(None, reason)
        average = sum(self._by_day[day].level for day in days) / len(days)
        return IndexRatio(average / self._by_day[base].level)

    def last_window(self, count: int, end: date) -> tuple[list[date], list[float], str | None]:
        """The last ``count`` index days on or before ``end`` and a reason if unusable."""
        days = [value for value in self.days if value <= end][-count:]
        levels = [self._by_day[day].level for day in days]
        if len(days) < count:
            return days, levels, f"need {count} trading days, have {len(days)}"
        reason = self.gap_reason(days[0], days[-1])
        return days, levels, reason

    def log_returns(self, end: date | None = None) -> list[tuple[date, float | None, str | None]]:
        """Daily log returns ln(I(d_i) / I(d_{i-1})); NULL with reason across a gap."""
        result: list[tuple[date, float | None, str | None]] = []
        for previous, current in zip(self.rows, self.rows[1:]):
            if end is not None and current.day > end:
                break
            if previous.segment != current.segment:
                result.append((current.day, None, self.gap_reason(previous.day, current.day)))
            else:
                result.append((current.day, math.log(current.level / previous.level), None))
        return result

    def frame(self) -> pd.DataFrame:
        """Human-inspectable table: raw inputs, basis factor, daily factor, level, segment."""
        return pd.DataFrame(
            [
                {
                    "event_time": item.day,
                    "close": item.close,
                    "dividend": item.dividend,
                    "split_ratio": item.split_ratio,
                    "basis_date": item.basis_date,
                    "basis_factor": item.basis_factor,
                    "factor": item.factor,
                    "tr_index": item.level,
                    "tr_segment": item.segment,
                    "tr_gap": item.gap,
                }
                for item in self.rows
            ],
            columns=[
                "event_time", "close", "dividend", "split_ratio", "basis_date",
                "basis_factor", "factor", *INDEX_COLUMNS,
            ],
        )


# ---------------------------------------------------------------------- builder


def _date(value: object) -> date:
    return pd.Timestamp(value).date()


def _fetch_day(value: object) -> date | None:
    if value is None or (not isinstance(value, datetime) and pd.isna(value)):
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(timezone.utc).tz_localize(None)
    return stamp.date()


def _split_product(splits: dict[date, float], after: date, through: date) -> float:
    """Product of split ratios with ex-date in (after, through]; 1 when none."""
    product = 1.0
    for day, ratio in splits.items():
        if after < day <= through:
            product *= ratio
    return product


def build_total_return_index(
    symbol: str,
    rows: pd.DataFrame,
    start: date,
    end: date,
    split_rows: pd.DataFrame | None = None,
    calendar: Iterable[date] | None = None,
    ledger: LedgerView | None = None,
) -> TotalReturnIndex:
    """Build the index for [start, end] from visible long-format price rows.

    ``rows``: visible price_daily rows (``AsOfPanel.at`` output); only the
    ``close``, ``dividend`` and ``split_ratio`` fields are read, with each
    row's ``fetched_at`` as its split basis date. ``split_rows``: extra split
    rows (future ex-dates) used only to undo the provider's rescaling, as for
    market cap. ``calendar``: expected trading days (for example SPY's
    visible sessions); a calendar day between two closes without a usable
    close of its own breaks the chain. ``ledger``: non-OK coverage segments
    break the chain too.
    """
    symbol = symbol.upper()
    if start > end:
        raise ValueError("start must be on or before end")
    closes: dict[date, tuple[float, date | None]] = {}
    dividends: dict[date, tuple[float, date | None]] = {}
    bad_days: dict[date, str] = {}
    splits: dict[date, float] = {}
    frames = [rows] + ([split_rows] if split_rows is not None else [])
    for frame in frames:
        if frame is None or frame.empty:
            continue
        for row in frame.loc[frame["field"].eq("split_ratio")].itertuples(index=False):
            if row.value_num is not None and not pd.isna(row.value_num) and row.value_num > 0:
                splits[_date(row.event_time)] = float(row.value_num)
    if not rows.empty:
        selected = rows.loc[rows["field"].isin(["close", "dividend"])]
        has_fetch = "fetched_at" in selected
        for row in selected.itertuples(index=False):
            day = _date(row.event_time)
            if not start <= day <= end:
                continue
            fetched = _fetch_day(row.fetched_at) if has_fetch else None
            value = row.value_num
            missing = value is None or pd.isna(value)
            if row.field == "close":
                if missing:
                    bad_days[day] = f"{symbol} close stored as NULL"
                elif float(value) <= 0:
                    bad_days[day] = f"{symbol} close is not positive ({float(value)})"
                else:
                    closes[day] = (float(value), fetched)
            elif not missing and float(value) != 0:
                dividends[day] = (float(value), fetched)

    gaps: list[IndexGap] = []
    if ledger is not None:
        for segment in ledger.gaps(start, end):
            inside = [day for day in closes if segment.start <= day <= segment.end]
            if segment.status == "NEVER_ATTEMPTED" and inside:
                # Stored rows prove the range was fetched (for example by an older
                # run without ledger rows); missing days are caught by the calendar.
                continue
            detail = f" ({segment.reason})" if segment.reason else ""
            gaps.append(
                IndexGap(
                    segment.start,
                    segment.end,
                    f"{symbol} price ledger {segment.status}{detail}",
                )
            )
            for day in list(closes):
                if segment.start <= day <= segment.end:
                    del closes[day]
    for day, reason in bad_days.items():
        gaps.append(IndexGap(day, day, reason))
    if calendar is not None:
        for day in calendar:
            if start <= day <= end and day not in closes and day not in bad_days:
                if not any(item.start <= day <= item.end for item in gaps):
                    gaps.append(IndexGap(day, day, f"{symbol} close missing on trading day"))
    gaps.sort(key=lambda item: (item.start, item.end))

    days: list[IndexDay] = []
    segment = 0
    previous: tuple[date, float] | None = None
    level = 1.0
    for day in sorted(closes):
        close, fetched = closes[day]
        basis_date = fetched or end
        # Undo the fetch's split rescaling, then restate on the end-date basis.
        basis_factor = _split_product(splits, day, basis_date) / _split_product(
            splits, day, end
        )
        close_b = close * basis_factor
        dividend_raw = dividends.get(day)
        dividend_b = 0.0
        if dividend_raw is not None:
            value, dividend_fetch = dividend_raw
            dividend_b = value * (
                _split_product(splits, day, dividend_fetch or end)
                / _split_product(splits, day, end)
            )
        crossed = (
            [item for item in gaps if previous[0] < item.end and item.start < day]
            if previous is not None
            else []
        )
        factor: float | None = None
        gap_text: str | None = None
        if previous is None:
            level = 1.0
        elif crossed:
            segment += 1
            level = 1.0
            gap_text = "; ".join(item.describe() for item in crossed)
        else:
            factor = (close_b + dividend_b) / previous[1]
            level *= factor
        days.append(
            IndexDay(
                day=day,
                level=level,
                segment=segment,
                factor=factor,
                gap=gap_text,
                close=close,
                dividend=None if dividend_raw is None else dividend_raw[0],
                split_ratio=splits.get(day),
                basis_date=basis_date,
                basis_factor=basis_factor,
            )
        )
        previous = (day, close_b)
    return TotalReturnIndex(symbol, days, gaps)


def visible_calendar(rows: pd.DataFrame) -> list[date]:
    """Trading days with a visible non-NULL close (used as the session calendar)."""
    if rows.empty:
        return []
    closes = rows.loc[rows["field"].eq("close") & rows["value_num"].notna()]
    return sorted({_date(value) for value in closes["event_time"]})


def total_return_index(
    store: Store,
    scope: str,
    key: str,
    as_of: datetime,
    start: date,
    end: date,
    calendar_key: str | None = "SPY",
) -> TotalReturnIndex:
    """The total-return index of one price_daily identity as visible at ``as_of``.

    Only rows with available_time <= as_of are read, plus split rows used solely
    to undo the provider's rescaling of those rows. ``calendar_key`` names the
    global price_daily symbol whose visible sessions define the trading days
    (None: only the symbol's own rows and its coverage ledger).
    """
    from stockforecast.asof.ledger import LedgerView
    from stockforecast.asof.panel import AsOfPanel

    panel = AsOfPanel(store, scope, "price_daily", key.upper())
    calendar = None
    if calendar_key is not None:
        calendar = visible_calendar(
            AsOfPanel(store, "global", "price_daily", calendar_key.upper()).at(as_of)
        )
    return panel.total_return_index(
        as_of,
        start,
        end,
        calendar=calendar,
        ledger=LedgerView(store, scope, "price_daily", key.upper()),
    )


def attach_index(frame: pd.DataFrame, index: TotalReturnIndex) -> pd.DataFrame:
    """Add ``tr_index``/``tr_segment``/``tr_gap`` columns to a wide price frame."""
    columns = index.frame()[["event_time", *INDEX_COLUMNS]]
    if frame.empty:
        return columns.copy() if len(columns) else frame
    base = frame.drop(columns=[name for name in INDEX_COLUMNS if name in frame])
    base = base.assign(event_time=[_date(value) for value in base["event_time"]])
    merged = base.merge(columns, on="event_time", how="outer")
    return merged.sort_values("event_time").reset_index(drop=True)


__all__ = [
    "INDEX_COLUMNS",
    "IndexDay",
    "IndexGap",
    "IndexRatio",
    "TotalReturnIndex",
    "attach_index",
    "build_total_return_index",
    "total_return_index",
    "visible_calendar",
]
