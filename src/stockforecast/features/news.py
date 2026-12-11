"""News attention and FinBERT headline-tone features from stored news_company rows.

Items are placed in time by their available_time (publish time). Rules:

* Dedupe: identical headlines (lowercased, whitespace collapsed) for the same
  ticker within ``dedupe_days`` of the earliest kept copy count once.
* Relevance: the headline names the ticker or one of its configured aliases as
  a whole word (case-insensitive).
* News history start: the ledger can be OK before the first stored article
  (the provider returns empty windows), so a window that starts before the
  earliest visible article is NULL instead of a misleading low count.
* Zero versus NULL: a window must also be ledger OK end to end.
* Truncation: a TRUNCATED ledger day holds the provider's per-request maximum,
  so the day is incomplete. Count and share features (news_count_1w,
  news_volume_ratio_1w_13w, news_relevant_share_4w) are NULL when their window
  contains a TRUNCATED day; tone features stay computed (they average a sample)
  and their explain output names the truncated days.
* Tone uses s = p_positive - p_negative from the derived news_sentiment table,
  joined to items already selected by available_time; an unscored item makes
  tone NULL rather than being skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from stockforecast.asof import LedgerView, NewsSentimentLookup, news_items
from stockforecast.features.types import FeatureSpec, FeatureValue


def normalize_headline(text: str) -> str:
    return " ".join(str(text).lower().split())


def relevance_pattern(ticker: str, aliases: list[str] | tuple[str, ...] | None) -> re.Pattern:
    """Ticker: uppercase whole word, optional ``$`` prefix (case-sensitive, so "de" in
    "Banco de Chile" is not DE). Aliases: whole words, case-insensitive."""
    symbol = re.escape(ticker.strip().upper())
    names = [name.strip() for name in (aliases or []) if name.strip()]
    parts = [rf"\$?{symbol}"]
    if names:
        alias_alternatives = "|".join(
            re.escape(name) for name in sorted(names, key=len, reverse=True)
        )
        parts.append(rf"(?i:{alias_alternatives})")
    return re.compile(rf"(?<![A-Za-z0-9$])(?:{'|'.join(parts)})(?![A-Za-z0-9])")


def dedupe_items(items: pd.DataFrame, days: float) -> pd.DataFrame:
    """Keep the earliest copy of each normalized headline; drop copies within ``days`` of it."""
    if items.empty:
        return items.assign(normalized=pd.Series(dtype=str))
    ordered = items.sort_values(["available_time", "news_id"], kind="mergesort")
    window = pd.Timedelta(days=days)
    last_kept: dict[str, pd.Timestamp] = {}
    keep: list[bool] = []
    normalized = [normalize_headline(text) for text in ordered["headline"]]
    for norm, when in zip(normalized, ordered["available_time"]):
        previous = last_kept.get(norm)
        if previous is not None and when - previous <= window:
            keep.append(False)
            continue
        last_kept[norm] = when
        keep.append(True)
    ordered = ordered.assign(normalized=normalized)
    return ordered.loc[keep].reset_index(drop=True)


@dataclass
class WindowData:
    days: int
    start: datetime
    raw: int
    deduped: pd.DataFrame
    relevant: pd.DataFrame


class NewsCalculator:
    """Compute the news module for one ticker at one as_of."""

    def __init__(
        self,
        ticker: str,
        as_of: datetime,
        news_rows: pd.DataFrame,
        ledger: LedgerView,
        sentiment: NewsSentimentLookup,
        aliases: list[str] | tuple[str, ...] | None,
        settings: dict[str, Any],
    ) -> None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        self.ticker = ticker.upper()
        self.as_of = as_of.astimezone(timezone.utc)
        self.cutoff = pd.Timestamp(self.as_of.replace(tzinfo=None))
        self.config = settings["news"]
        self.ledger = ledger
        self.sentiment = sentiment
        self.pattern = relevance_pattern(self.ticker, aliases)
        items = news_items(news_rows)
        if not items.empty:
            items = items.loc[items["available_time"] <= self.cutoff].reset_index(drop=True)
        self.items = items
        self.history_start = items["available_time"].min() if not items.empty else None
        deduped = dedupe_items(items, float(self.config["dedupe_days"]))
        if not deduped.empty:
            deduped["relevant"] = [bool(self.pattern.search(text)) for text in deduped["headline"]]
        self.deduped = deduped
        self._windows: dict[int, WindowData] = {}

    def window(self, days: int) -> WindowData:
        if days not in self._windows:
            start = self.cutoff - pd.Timedelta(days=days)
            raw = (
                int(((self.items["available_time"] > start)
                     & (self.items["available_time"] <= self.cutoff)).sum())
                if not self.items.empty else 0
            )
            if self.deduped.empty:
                deduped = self.deduped.assign(relevant=pd.Series(dtype=bool))
            else:
                deduped = self.deduped.loc[
                    (self.deduped["available_time"] > start)
                    & (self.deduped["available_time"] <= self.cutoff)
                ].reset_index(drop=True)
            relevant = deduped.loc[deduped["relevant"]].reset_index(drop=True)
            self._windows[days] = WindowData(
                days, start.to_pydatetime().replace(tzinfo=timezone.utc), raw, deduped, relevant
            )
        return self._windows[days]

    def _score_rows(self, frame: pd.DataFrame) -> list[tuple[str, str, float | None, str | None]]:
        rows = []
        for news_id, headline in zip(frame["news_id"], frame["headline"]):
            score = self.sentiment.get(news_id)
            rows.append(
                (str(news_id), str(headline), None if score is None else score.tone,
                 None if score is None else score.label)
            )
        return rows

    def details(self, days: int) -> dict[str, Any]:
        data = self.window(days)
        scored = [row for row in self._score_rows(data.relevant) if row[2] is not None]
        extreme = sorted(scored, key=lambda row: abs(row[2]), reverse=True)[
            : int(self.config["explain_extreme_headlines"])
        ]
        truncation = self.truncation_note(days)
        extra = {} if truncation is None else {"truncation": truncation}
        return {
            **extra,
            "window": f"({data.start.isoformat()}, {self.as_of.isoformat()}]",
            "news_history_start": (
                None if self.history_start is None else self.history_start.isoformat() + "+00:00"
            ),
            "ledger_status": self.ledger.summary(data.start.date(), self.as_of.date()),
            "items_in_window": data.raw,
            "after_dedupe": len(data.deduped),
            "relevant_after_dedupe": len(data.relevant),
            "most_extreme_relevant_headlines": [
                {"s": round(row[2], 4), "label": row[3], "headline": row[1]} for row in extreme
            ],
        }

    def truncation_note(self, days: int) -> str | None:
        """Name the TRUNCATED ledger days inside the window, or None."""
        start = self.cutoff - pd.Timedelta(days=days)
        segments = self.ledger.truncated(start.date(), self.as_of.date())
        if not segments:
            return None
        parts = []
        for item in segments:
            span = str(item.start) if item.start == item.end else f"{item.start}..{item.end}"
            detail = f" ({item.reason})" if item.reason else ""
            parts.append(f"{span}{detail}")
        return f"window contains TRUNCATED day(s) for {self.ticker}: " + "; ".join(parts)

    def count_gate(self, days: int) -> FeatureValue | None:
        """Gate for counts and shares: the common gate, then no TRUNCATED day in the window."""
        blocked = self.gate(days)
        if blocked is not None:
            return blocked
        note = self.truncation_note(days)
        if note is not None:
            return FeatureValue.missing(note, **self.details(days))
        return None

    def gate(self, days: int) -> FeatureValue | None:
        """NULL reasons that apply before any counting: history start, then ledger."""
        start = self.cutoff - pd.Timedelta(days=days)
        if self.history_start is None:
            return FeatureValue.missing("no news history visible", **self.details(days))
        if start < self.history_start:
            return FeatureValue.missing(
                f"window starts {start.date()}, news history starts {self.history_start.date()}",
                **self.details(days),
            )
        reason = self.ledger.window_reason(start.date(), self.as_of.date())
        if reason:
            return FeatureValue.missing(reason, **self.details(days))
        return None

    def count(self, days: int) -> FeatureValue:
        blocked = self.count_gate(days)
        if blocked is not None:
            return blocked
        return FeatureValue.ok(len(self.window(days).deduped), **self.details(days))

    def volume_ratio(self, short_days: int, long_days: int) -> FeatureValue:
        blocked = self.count_gate(long_days)
        if blocked is not None:
            return blocked
        long = len(self.window(long_days).deduped)
        short = len(self.window(short_days).deduped)
        if long == 0:
            return FeatureValue.missing(
                f"no news items in the last {long_days} days (ratio undefined)",
                **self.details(long_days),
            )
        divisor = float(self.config["long_to_short_windows"])
        return FeatureValue.ok(
            short / (long / divisor),
            short_count=short,
            long_count=long,
            **self.details(long_days),
        )

    def relevant_share(self, days: int) -> FeatureValue:
        blocked = self.count_gate(days)
        if blocked is not None:
            return blocked
        data = self.window(days)
        if data.deduped.empty:
            return FeatureValue.missing(
                f"no news items in the last {days} days (share undefined)", **self.details(days)
            )
        return FeatureValue.ok(len(data.relevant) / len(data.deduped), **self.details(days))

    def _scored_relevant(self, days: int, minimum: int) -> tuple[list, FeatureValue | None]:
        blocked = self.gate(days)
        if blocked is not None:
            return [], blocked
        rows = self._score_rows(self.window(days).relevant)
        unscored = sum(1 for row in rows if row[2] is None)
        if unscored:
            return [], FeatureValue.missing(
                f"{unscored} headlines not scored; run features score-news",
                **self.details(days),
            )
        if len(rows) < minimum:
            return [], FeatureValue.missing(
                f"need {minimum} relevant headlines in {days} days, have {len(rows)}",
                **self.details(days),
            )
        return rows, None

    def tone(self, days: int, minimum: int) -> FeatureValue:
        rows, blocked = self._scored_relevant(days, minimum)
        if blocked is not None:
            return blocked
        return FeatureValue.ok(
            sum(row[2] for row in rows) / len(rows), **self.details(days)
        )

    def tone_change(self, short_days: int, long_days: int) -> FeatureValue:
        minimum = self.config["min_relevant"]
        short = self.tone(short_days, int(minimum["news_tone_1w"]))
        if short.status != "OK" or short.value is None:
            return FeatureValue.missing(f"news_tone_1w: {short.reason}", **self.details(long_days))
        long = self.tone(long_days, int(minimum["news_tone_long"]))
        if long.status != "OK" or long.value is None:
            return FeatureValue.missing(str(long.reason), **self.details(long_days))
        return FeatureValue.ok(
            short.value - long.value,
            tone_short=short.value,
            tone_long=long.value,
            **self.details(long_days),
        )

    def negative_share(self, days: int, minimum: int) -> FeatureValue:
        rows, blocked = self._scored_relevant(days, minimum)
        if blocked is not None:
            return blocked
        negative = str(self.config["negative_label"])
        return FeatureValue.ok(
            sum(1 for row in rows if row[3] == negative) / len(rows), **self.details(days)
        )


def compute_news(
    ticker: str,
    as_of: datetime,
    news_rows: pd.DataFrame,
    ledger: LedgerView,
    sentiment: NewsSentimentLookup,
    aliases: list[str] | tuple[str, ...] | None,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    calc = NewsCalculator(ticker, as_of, news_rows, ledger, sentiment, aliases, settings)
    windows = calc.config["windows_days"]
    short, medium, long = int(windows["short"]), int(windows["medium"]), int(windows["long"])
    minimum = calc.config["min_relevant"]
    values = {
        "news_count_1w": calc.count(short),
        "news_volume_ratio_1w_13w": calc.volume_ratio(short, long),
        "news_relevant_share_4w": calc.relevant_share(medium),
        "news_tone_1w": calc.tone(short, int(minimum["news_tone_1w"])),
        "news_tone_4w": calc.tone(medium, int(minimum["news_tone_4w"])),
        "news_tone_chg_1w_13w": calc.tone_change(short, long),
        "news_neg_share_4w": calc.negative_share(medium, int(minimum["news_neg_share_4w"])),
    }
    expected = {name for name, spec in registry.items() if spec.module == "news"}
    if set(values) != expected:
        raise KeyError(f"news feature mismatch: {sorted(set(values) ^ expected)}")
    return values


__all__ = [
    "NewsCalculator",
    "compute_news",
    "dedupe_items",
    "normalize_headline",
    "relevance_pattern",
]
