"""12-week average-price targets from stored daily prices (never averaged over partial weeks).

For grid Friday t and horizon h:
  base_day      = latest SPY trading date on or before t
  target week   = Monday..Friday week ending on Friday t + h weeks
  target_days   = SPY trading days in that week
  I             = total-return index (``asof.returns``): raw close and cash
                  dividends on one split basis, chained daily
  avg           = mean I over target_days (every day required)
  y             = ln(avg / I on base_day)

The index is built only from close, dividend and split_ratio rows, so it does
not depend on the fetch that stored each row: rows from different fetches
chain together. A missing trading day between base and target breaks the
chain and the label is MISSING with the gap named. The target is a
total-return target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from stockforecast.asof import AsOfPanel, LedgerView, TotalReturnIndex, build_total_return_index
from stockforecast.calendar_utils import grid_as_of, grid_trading_date

OK = "OK"
MISSING = "MISSING"
PENDING = "PENDING"
TARGET_COLUMNS = ("y_total", "y_spy", "y_sector", "y_excess", "y_sector_excess")


@dataclass
class PriceSeries:
    """One symbol's visible total-return index and raw closes, keyed by trading date."""

    symbol: str
    index: TotalReturnIndex
    close: dict[date, float] = field(default_factory=dict)

    @classmethod
    def from_rows(
        cls,
        symbol: str,
        rows: pd.DataFrame,
        split_rows: pd.DataFrame | None = None,
        calendar: list[date] | None = None,
        ledger: LedgerView | None = None,
    ) -> PriceSeries:
        """Build from as-of visible price_daily rows (``AsOfPanel.at`` output)."""
        closes: dict[date, float] = {}
        if not rows.empty:
            for row in rows.loc[rows["field"].eq("close")].itertuples(index=False):
                if row.value_num is not None and not pd.isna(row.value_num):
                    closes[pd.Timestamp(row.event_time).date()] = float(row.value_num)
        if closes:
            start, end = min(closes), max(closes)
            index = build_total_return_index(
                symbol, rows, start, end, split_rows=split_rows, calendar=calendar, ledger=ledger
            )
        else:
            index = TotalReturnIndex(symbol.upper(), [], [])
        return cls(symbol.upper(), index, closes)

    @classmethod
    def from_panel(
        cls,
        panel: AsOfPanel,
        as_of: datetime,
        calendar: list[date] | None = None,
        ledger: LedgerView | None = None,
    ) -> PriceSeries:
        """Build from an ``AsOfPanel`` at ``as_of`` (split rescaling rows included)."""
        rows = panel.at(as_of)
        cutoff = pd.Timestamp(as_of).tz_convert("UTC").date()
        return cls.from_rows(
            panel.key, rows, panel.split_rescaling_rows(cutoff), calendar, ledger
        )

    def trading_days(self) -> list[date]:
        return sorted(self.close)


@dataclass
class Ratio:
    value: float | None
    reason: str | None
    average: float | None = None
    base: float | None = None


def week_bounds(friday: date) -> tuple[date, date]:
    return friday - timedelta(days=4), friday


def log_ratio(series: PriceSeries, base_day: date, target_days: list[date]) -> Ratio:
    """ln(mean I over target_days / I on base_day), all days required, no gap between."""
    index = series.index
    if not len(index):
        return Ratio(None, f"no stored close for {series.symbol}")
    if index.level(base_day) is None:
        return Ratio(None, f"{series.symbol} close missing on base day {base_day}")
    missing = [day for day in target_days if index.level(day) is None]
    if missing:
        days = ", ".join(str(day) for day in missing)
        return Ratio(None, f"{series.symbol} close missing on target day(s) {days}")
    ratio = index.mean_ratio(base_day, target_days)
    if ratio.value is None:
        return Ratio(None, ratio.reason)
    if ratio.value <= 0:
        return Ratio(None, f"{series.symbol} total-return ratio must be positive")
    base = index.level(base_day)
    return Ratio(math.log(ratio.value), None, average=ratio.value * base, base=base)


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
        "base_tr_index": None,
        "target_week_start": week_start,
        "target_week_end": week_end,
        "target_days": None,
        "target_tr_index": None,
        "avg_tr_index": None,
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
        row["base_tr_index"] = stock.index.level(base_day)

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
    row["target_tr_index"] = [stock.index.level(day) for day in target_days]

    total = log_ratio(stock, base_day, target_days)
    if total.value is None:
        return fail(str(total.reason))
    market = log_ratio(spy, base_day, target_days)
    if market.value is None:
        return fail(str(market.reason))
    row.update(
        avg_tr_index=total.average,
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
