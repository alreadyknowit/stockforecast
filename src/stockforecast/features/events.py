"""SEC 8-K item and Form 4 filing-activity features from stored edgar_filing rows.

Every filing is placed in time by its available_time (SEC acceptance time),
never by its event_time (report or transaction date). Amendments (8-K/A, 4/A)
are excluded from every count and from the earnings events. A count is 0 only
when the coverage ledger is OK over the whole window; otherwise it is NULL.
Form 4 features measure filing activity only: transaction detail (buy or sell,
shares, price) is not stored, so they say nothing about net insider buying.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from stockforecast.asof import LedgerView, TotalReturnIndex
from stockforecast.calendar_utils import next_weekday, session_close_utc
from stockforecast.features.types import FeatureSpec, FeatureValue


@dataclass(frozen=True)
class Filing:
    form: str
    accession: str
    available_time: datetime  # timezone-aware UTC
    event_time: date
    items: tuple[str, ...]
    items_known: bool
    amended: bool
    groups: tuple[str, ...]

    def describe(self) -> dict[str, Any]:
        return {
            "form": self.form,
            "accession": self.accession,
            "available_time": self.available_time.isoformat(),
            "items": list(self.items),
        }


def _aware(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC").to_pydatetime()


def item_groups(items: tuple[str, ...], config: dict[str, Any]) -> tuple[str, ...]:
    present = set(items)
    return tuple(
        name
        for name, members in config["item_groups"].items()
        if present & {str(member) for member in members}
    )


def parse_filings(rows: pd.DataFrame, config: dict[str, Any]) -> list[Filing]:
    """Parse visible edgar_filing rows into 8-K and Form 4 filings (earliest vintage each)."""
    forms_8k = {str(config["form_8k"]), f"{config['form_8k']}/A"}
    forms_4 = {str(config["form_4"]), f"{config['form_4']}/A"}
    amendments = {str(form) for form in config["amendment_forms"]}
    filings: dict[tuple[str, str], Filing] = {}
    if rows.empty:
        return []
    for field, available, event, text in zip(
        rows["field"], rows["available_time"], rows["event_time"], rows["value_text"]
    ):
        form, _, accession = str(field).partition(":")
        if form not in forms_8k | forms_4:
            continue
        items: tuple[str, ...] = ()
        items_known = form in forms_4
        if form in forms_8k:
            try:
                payload = json.loads(text) if isinstance(text, str) else None
            except ValueError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("items"), list):
                items = tuple(str(item).strip() for item in payload["items"] if str(item).strip())
                items_known = True
        filing = Filing(
            form=form,
            accession=accession,
            available_time=_aware(available),
            event_time=pd.Timestamp(event).date(),
            items=items,
            items_known=items_known,
            amended=form in amendments,
            groups=item_groups(items, config),
        )
        identity = (form, accession)
        if identity not in filings or filing.available_time < filings[identity].available_time:
            filings[identity] = filing
    return sorted(filings.values(), key=lambda item: (item.available_time, item.accession))


def _index(label: str, frame: pd.DataFrame) -> TotalReturnIndex:
    if frame.empty or "tr_index" not in frame:
        return TotalReturnIndex(label, [], [])
    return TotalReturnIndex.from_frame(label, frame)


class EventsCalculator:
    """Compute the events module for one ticker at one as_of."""

    def __init__(
        self,
        ticker: str,
        as_of: datetime,
        filing_rows: pd.DataFrame,
        ledger: LedgerView,
        prices: pd.DataFrame,
        spy: pd.DataFrame,
        spy_ledger: LedgerView,
        settings: dict[str, Any],
    ) -> None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        self.ticker = ticker.upper()
        self.as_of = as_of.astimezone(timezone.utc)
        self.config = settings["events"]
        self.filings = [
            item for item in parse_filings(filing_rows, self.config)
            if item.available_time <= self.as_of
        ]
        self.ledger = ledger
        self.stock_index = _index(self.ticker, prices)
        self.spy_index = _index(str(self.config["benchmark"]), spy)
        self.spy_ledger = spy_ledger
        self.form_8k = str(self.config["form_8k"])
        self.form_4 = str(self.config["form_4"])

    # ------------------------------------------------------------------ windows

    def window(self, days: int) -> tuple[datetime, date, date]:
        start = self.as_of - timedelta(days=days)
        return start, start.date(), self.as_of.date()

    def in_window(self, filing: Filing, days: int) -> bool:
        return self.as_of - timedelta(days=days) < filing.available_time <= self.as_of

    def counted(self, form: str, days: int) -> list[Filing]:
        return [
            item for item in self.filings
            if item.form == form and not item.amended and self.in_window(item, days)
        ]

    def count(
        self, form: str, days: int, predicate: Callable[[Filing], bool] | None = None
    ) -> FeatureValue:
        start, first_day, last_day = self.window(days)
        details = {"window": f"({start.isoformat()}, {self.as_of.isoformat()}]"}
        reason = self.ledger.window_reason(first_day, last_day)
        if reason:
            return FeatureValue.missing(reason, **details)
        selected = self.counted(form, days)
        if predicate is not None:
            unknown = [item.accession for item in selected if not item.items_known]
            if unknown:
                return FeatureValue.missing(
                    f"items unreadable for {len(unknown)} {form} filing(s): {', '.join(unknown)}",
                    **details,
                )
            selected = [item for item in selected if predicate(item)]
        return FeatureValue.ok(
            len(selected), **details, filings=[item.describe() for item in selected]
        )

    def ratio(self, form: str) -> FeatureValue:
        short_days = int(self.config["windows_days"]["activity_short"])
        long_days = int(self.config["windows_days"]["activity_long"])
        divisor = float(self.config["activity_long_to_short"])
        short = self.count(form, short_days)
        long = self.count(form, long_days)
        for value in (long, short):
            if value.status != "OK" or value.value is None:
                return FeatureValue.missing(str(value.reason))
        if long.value == 0:
            return FeatureValue.missing(
                f"no {form} filings in the last {long_days} days (ratio undefined)"
            )
        return FeatureValue.ok(
            short.value / (long.value / divisor),
            short_count=short.value,
            long_count=long.value,
            short_days=short_days,
            long_days=long_days,
        )

    # ------------------------------------------------------------------ earnings

    def earnings_events(self) -> list[Filing]:
        """Non-amended 8-Ks with an earnings-group item, newest first."""
        return sorted(
            (
                item for item in self.filings
                if item.form == self.form_8k and not item.amended and "earnings" in item.groups
            ),
            key=lambda item: item.available_time,
            reverse=True,
        )

    def _newer_ledger_reason(self, event: Filing) -> str | None:
        """A later earnings 8-K could hide in an uncovered range after this one."""
        return self.ledger.window_reason(event.available_time.date(), self.as_of.date())

    def days_since_earnings(self) -> FeatureValue:
        lookback = int(self.config["earnings_lookback_days"])
        events = [item for item in self.earnings_events() if self.in_window(item, lookback)]
        if not events:
            _, first_day, last_day = self.window(lookback)
            reason = self.ledger.window_reason(first_day, last_day)
            return FeatureValue.missing(
                reason or f"no visible earnings 8-K (item 2.02) in the last {lookback} days"
            )
        latest = events[0]
        reason = self._newer_ledger_reason(latest)
        if reason:
            return FeatureValue.missing(reason, event=latest.describe())
        return FeatureValue.ok(
            (self.as_of.date() - latest.available_time.date()).days, event=latest.describe()
        )

    def _close_utc(self, day: date) -> datetime:
        return session_close_utc(
            day, str(self.config["market_close_time"]), str(self.config["market_timezone"])
        )

    def earnings_reaction(self) -> FeatureValue:
        sessions = list(self.spy_index.days)
        max_age = int(self.config["earnings_reaction_max_age_days"])
        benchmark = str(self.config["benchmark"])
        skipped: list[dict[str, Any]] = []
        for event in self.earnings_events():
            d1_index = next(
                (
                    index for index, day in enumerate(sessions)
                    if self._close_utc(day) > event.available_time
                ),
                None,
            )
            if d1_index is None:
                skipped.append(
                    {**event.describe(), "skipped": "no visible session closed after it"}
                )
                continue
            d1 = sessions[d1_index]
            if d1_index + 1 < len(sessions):
                d2 = sessions[d1_index + 1]
            else:
                expected = next_weekday(d1)
                if self._close_utc(expected) > self.as_of:
                    skipped.append(
                        {
                            **event.describe(),
                            "d1": d1.isoformat(),
                            "skipped": f"close of d2 (>= {expected}) is after as_of",
                        }
                    )
                    continue
                return FeatureValue.missing(
                    f"{benchmark} price for the session after {d1} is not visible "
                    f"(event {event.accession})",
                    event=event.describe(),
                    skipped_events=skipped,
                )
            if self._close_utc(d2) > self.as_of:
                skipped.append(
                    {**event.describe(), "d2": d2.isoformat(), "skipped": "d2 close after as_of"}
                )
                continue
            details: dict[str, Any] = {
                "accession": event.accession,
                "available_time": event.available_time.isoformat(),
                "event": event.describe(),
                "d1": d1.isoformat(),
                "d1_close_utc": self._close_utc(d1).isoformat(),
                "d2": d2.isoformat(),
                "skipped_events": skipped,
            }
            age_days = (self.as_of - event.available_time).total_seconds() / 86400.0
            details["event_age_days"] = age_days
            if age_days > max_age:
                return FeatureValue.missing(
                    f"latest usable earnings 8-K {event.accession} is {age_days:.1f} days old "
                    f"(> {max_age})",
                    **details,
                )
            if d1_index == 0:
                return FeatureValue.missing(
                    f"no visible {benchmark} session before {d1}", **details
                )
            d0 = sessions[d1_index - 1]
            details["d0"] = d0.isoformat()
            reason = self._newer_ledger_reason(event)
            if reason:
                return FeatureValue.missing(reason, **details)
            reason = self.spy_ledger.window_reason(d0, d2)
            if reason:
                return FeatureValue.missing(reason, **details)
            levels = {
                f"{self.ticker}_tr_index_d0": self.stock_index.level(d0),
                f"{self.ticker}_tr_index_d2": self.stock_index.level(d2),
                f"{benchmark}_tr_index_d0": self.spy_index.level(d0),
                f"{benchmark}_tr_index_d2": self.spy_index.level(d2),
            }
            details["tr_index"] = levels
            absent = [name for name, value in levels.items() if value is None]
            if absent:
                return FeatureValue.missing(
                    f"price not visible: {', '.join(absent)}", **details
                )
            stock_ratio = self.stock_index.ratio(d0, d2)
            market_ratio = self.spy_index.ratio(d0, d2)
            for ratio in (stock_ratio, market_ratio):
                if ratio.value is None:
                    return FeatureValue.missing(str(ratio.reason), **details)
                if ratio.value <= 0:
                    return FeatureValue.missing("total-return ratio must be positive", **details)
            stock = math.log(float(stock_ratio.value))
            market = math.log(float(market_ratio.value))
            details["stock_log_return"] = stock
            details["benchmark_log_return"] = market
            return FeatureValue.ok(stock - market, **details)
        if skipped:
            return FeatureValue.missing(
                "no visible earnings 8-K whose reaction window closed by as_of",
                skipped_events=skipped,
            )
        return FeatureValue.missing("no visible earnings 8-K (item 2.02)")


def compute_events(
    ticker: str,
    as_of: datetime,
    filing_rows: pd.DataFrame,
    ledger: LedgerView,
    prices: pd.DataFrame,
    spy: pd.DataFrame,
    spy_ledger: LedgerView,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    calc = EventsCalculator(ticker, as_of, filing_rows, ledger, prices, spy, spy_ledger, settings)
    windows = calc.config["windows_days"]
    form_8k, form_4 = calc.form_8k, calc.form_4
    values = {
        "days_since_earnings_8k": calc.days_since_earnings(),
        "earnings_reaction_abn": calc.earnings_reaction(),
        "count_8k_material_13w": calc.count(
            form_8k, int(windows["count_8k_material_13w"]), lambda f: "material" in f.groups
        ),
        "exec_change_26w": calc.count(
            form_8k, int(windows["exec_change_26w"]), lambda f: "leadership" in f.groups
        ),
        "red_flag_8k_52w": calc.count(
            form_8k, int(windows["red_flag_8k_52w"]), lambda f: "red_flag" in f.groups
        ),
        "filing_8k_activity_ratio": calc.ratio(form_8k),
        "form4_count_13w": calc.count(form_4, int(windows["activity_short"])),
        "form4_activity_ratio": calc.ratio(form_4),
    }
    expected = {name for name, spec in registry.items() if spec.module == "events"}
    if set(values) != expected:
        raise KeyError(f"events feature mismatch: {sorted(set(values) ^ expected)}")
    return values


__all__ = ["EventsCalculator", "Filing", "compute_events", "item_groups", "parse_filings"]
