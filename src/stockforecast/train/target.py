"""12-week average-price targets from stored daily prices (never averaged over partial weeks).

For grid Friday t and horizon h:
  base_day      = latest SPY trading date on or before t
  target week   = Monday..Friday week ending on Friday t + h weeks
  target_days   = SPY trading days in that week
  avg           = mean adj_close over target_days (every day required)
  y             = ln(avg / adj_close on base_day)

adj_close is only used as a ratio of dates that come from the same fetch, so a
later provider rescaling (dividends, splits) cancels. The target is therefore a
total-return target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from stockforecast.asof import LedgerView
from stockforecast.calendar_utils import grid_as_of, grid_trading_date

OK = "OK"
MISSING = "MISSING"
PENDING = "PENDING"
TARGET_COLUMNS = ("y_total", "y_spy", "y_sector", "y_excess", "y_sector_excess")


@dataclass
class PriceSeries:
    """One symbol's visible daily prices, keyed by trading date."""

    symbol: str
    adj_close: dict[date, float] = field(default_factory=dict)
    close: dict[date, float] = field(default_factory=dict)
    fetched_at: dict[date, datetime] = field(default_factory=dict)

    @classmethod
    def from_rows(cls, symbol: str, rows: pd.DataFrame) -> PriceSeries:
        """Build from as-of visible price_daily rows (``AsOfPanel.at`` output)."""
        series = cls(symbol.upper())
        if rows.empty:
            return series
        for row in rows.itertuples(index=False):
            if row.field not in {"adj_close", "close"}:
                continue
            value = row.value_num
            if value is None or pd.isna(value):
                continue
            day = pd.Timestamp(row.event_time).date()
            if row.field == "adj_close":
                series.adj_close[day] = float(value)
                series.fetched_at[day] = pd.Timestamp(row.fetched_at).to_pydatetime()
            else:
                series.close[day] = float(value)
        return series

    def trading_days(self) -> list[date]:
        return sorted(set(self.close) | set(self.adj_close))


@dataclass
class Ratio:
    value: float | None
    reason: str | None
    average: float | None = None
    base: float | None = None


def week_bounds(friday: date) -> tuple[date, date]:
    return friday - timedelta(days=4), friday


def log_ratio(series: PriceSeries, base_day: date, target_days: list[date]) -> Ratio:
    """ln(mean adj_close over target_days / adj_close on base_day), all days required."""
    if not series.adj_close:
        return Ratio(None, f"no stored adj_close for {series.symbol}")
    if base_day not in series.adj_close:
        return Ratio(None, f"{series.symbol} adj_close missing on base day {base_day}")
    missing = [day for day in target_days if day not in series.adj_close]
    if missing:
        days = ", ".join(str(day) for day in missing)
        return Ratio(None, f"{series.symbol} adj_close missing on target day(s) {days}")
    used = [base_day, *target_days]
    fetches = {series.fetched_at[day] for day in used}
    if len(fetches) > 1:
        return Ratio(
            None,
            f"{series.symbol} adj_close for base and target days comes from "
            f"{len(fetches)} different fetches; the ratio basis is not guaranteed",
        )
    values = [series.adj_close[day] for day in target_days]
    base = series.adj_close[base_day]
    if base <= 0 or any(value <= 0 for value in values):
        return Ratio(None, f"{series.symbol} adj_close must be positive")
    average = sum(values) / len(values)
    return Ratio(math.log(average / base), None, average=average, base=base)


def compute_target(
    grid_date: date,
    horizon_weeks: int,
    stock: PriceSeries,
    spy: PriceSeries,
    sector: PriceSeries | None,
    latest_price_time: datetime,
    spy_ledger: LedgerView | None = None,
) -> dict[str, object]:
    """Return target columns for one (ticker, grid Friday) row."""
    as_of = grid_as_of(grid_date)
    target_friday = grid_date + timedelta(weeks=horizon_weeks)
    label_time = grid_as_of(target_friday)
    week_start, week_end = week_bounds(target_friday)
    spy_days = spy.trading_days()
    row: dict[str, object] = {
        "as_of": as_of,
        "base_day": None,
        "base_close": None,
        "base_adj_close": None,
        "target_week_start": week_start,
        "target_week_end": week_end,
        "target_days": None,
        "target_adj_close": None,
        "avg_adj_close": None,
        **{name: None for name in TARGET_COLUMNS},
        "label_available_time": label_time,
        "label_status": MISSING,
        "label_reason": None,
        "sector_label_status": MISSING,
        "sector_label_reason": None,
    }
    try:
        base_day = grid_trading_date(grid_date, spy_days)
    except ValueError:
        base_day = None
    if base_day is not None:
        row["base_day"] = base_day
        row["base_close"] = stock.close.get(base_day)
        row["base_adj_close"] = stock.adj_close.get(base_day)

    if label_time > latest_price_time:
        reason = (
            f"label available {label_time:%Y-%m-%d %H:%M} UTC is after the latest "
            f"stored SPY price ({latest_price_time:%Y-%m-%d %H:%M} UTC)"
        )
        row.update(
            label_status=PENDING,
            label_reason=reason,
            sector_label_status=PENDING,
            sector_label_reason=reason,
        )
        return row

    def fail(reason: str) -> dict[str, object]:
        row.update(label_reason=reason, sector_label_reason=reason)
        return row

    if base_day is None:
        return fail(f"no SPY trading day on or before {grid_date}")
    if spy_ledger is not None:
        gap = spy_ledger.window_reason(week_start, week_end)
        if gap is not None:
            return fail(f"SPY calendar unknown for target week: {gap}")
    target_days = [day for day in spy_days if week_start <= day <= week_end]
    if not target_days:
        return fail(f"target week {week_start}..{week_end} has no SPY trading days")
    row["target_days"] = target_days
    row["target_adj_close"] = [stock.adj_close.get(day) for day in target_days]

    total = log_ratio(stock, base_day, target_days)
    if total.value is None:
        return fail(str(total.reason))
    market = log_ratio(spy, base_day, target_days)
    if market.value is None:
        return fail(str(market.reason))
    row.update(
        avg_adj_close=total.average,
        y_total=total.value,
        y_spy=market.value,
        y_excess=total.value - market.value,
        label_status=OK,
    )
    if sector is None:
        row["sector_label_reason"] = "no sector ETF configured"
        return row
    relative = log_ratio(sector, base_day, target_days)
    if relative.value is None:
        row["sector_label_reason"] = relative.reason
        return row
    row.update(
        y_sector=relative.value,
        y_sector_excess=total.value - relative.value,
        sector_label_status=OK,
    )
    return row


__all__ = [
    "MISSING",
    "OK",
    "PENDING",
    "TARGET_COLUMNS",
    "PriceSeries",
    "compute_target",
    "log_ratio",
    "week_bounds",
]
