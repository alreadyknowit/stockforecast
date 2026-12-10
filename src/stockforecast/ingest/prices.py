"""Fetch and store daily prices from Yahoo Finance with optional Tiingo fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as datetime_time
from typing import Any, Callable

import pandas as pd
import requests

from stockforecast.store import Store

DATASET = "price_daily"
PRICE_FIELDS = ("open", "high", "low", "close", "adj_close", "volume")
NORMALIZED_COLUMNS = ("event_time", *PRICE_FIELDS, "dividend", "split_ratio")
RETRY_COUNT = 3
RETRY_BASE_DELAY_SECONDS = 0.5


class TiingoRateLimitError(RuntimeError):
    """Raised when Tiingo reports its request limit for the current run."""


class YahooPriceClient:
    """Small Yahoo Finance adapter returning daily bars in a shared schema."""

    def fetch_daily(
        self, symbol: str, start: date, end: date
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch daily prices for an inclusive date range from Yahoo Finance."""
        import yfinance as yf

        history = yf.Ticker(symbol).history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            actions=True,
        )
        if isinstance(history.columns, pd.MultiIndex):
            for level in range(history.columns.nlevels):
                names = {
                    str(value).lower().replace(" ", "_")
                    for value in history.columns.get_level_values(level)
                }
                if {"open", "high", "low", "close", "volume"}.issubset(names):
                    history.columns = history.columns.get_level_values(level)
                    break
        frame = _normalize_frame(history, yahoo=True)
        return frame, {"source": "yfinance"}


class TiingoPriceClient:
    """Small Tiingo daily-prices adapter, enabled only with an API token."""

    def __init__(self, api_key: str, session: Any = requests):
        if not api_key.strip():
            raise ValueError("Tiingo API key must not be empty")
        self.api_key = api_key
        self.session = session

    def fetch_daily(
        self, symbol: str, start: date, end: date
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch inclusive daily prices from the Tiingo REST endpoint."""
        response = self.session.get(
            f"https://api.tiingo.com/tiingo/daily/{symbol}/prices",
            params={"startDate": start.isoformat(), "endDate": end.isoformat()},
            headers={"Authorization": f"Token {self.api_key}"},
            timeout=30,
        )
        response_text = getattr(response, "text", "") or ""
        if response.status_code == 429 or _looks_like_tiingo_limit(response_text):
            raise TiingoRateLimitError(
                f"Tiingo rate limit reached (HTTP {response.status_code}): "
                f"{response_text.strip() or 'request limit exceeded'}"
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"Tiingo returned an unexpected response: {payload!r}")
        frame = _normalize_frame(pd.DataFrame(payload), yahoo=False)
        return frame, {"source": "tiingo"}


def _looks_like_tiingo_limit(message: str) -> bool:
    normalized = message.lower()
    return any(term in normalized for term in ("limit", "too many requests"))


def _normalize_frame(raw: pd.DataFrame, yahoo: bool) -> pd.DataFrame:
    """Normalize provider columns and retain event dates for dividends and splits."""
    if raw.empty:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    normalized_names = {str(column).lower().replace(" ", "_"): column for column in frame.columns}
    aliases = {
        "open": ("open",),
        "high": ("high",),
        "low": ("low",),
        "close": ("close",),
        "adj_close": ("adj_close", "adjclose", "adj_close_price"),
        "volume": ("volume",),
        "dividend": ("dividends", "div_cash", "divcash", "dividend"),
        "split_ratio": ("stock_splits", "split_factor", "splitfactor", "split_ratio"),
    }
    result = pd.DataFrame(index=frame.index)
    for target, candidates in aliases.items():
        match = next(
            (normalized_names[name] for name in candidates if name in normalized_names), None
        )
        result[target] = frame[match] if match is not None else pd.NA

    if "event_time" in normalized_names:
        dates = frame[normalized_names["event_time"]]
    elif "date" in normalized_names:
        dates = frame[normalized_names["date"]]
    else:
        dates = frame.index
    result["event_time"] = [pd.Timestamp(value).date() for value in dates]
    result = result.loc[:, list(NORMALIZED_COLUMNS)]
    if not yahoo:
        # Tiingo returns raw OHLCV plus an adjusted close and a split factor.
        # Restate pre-split OHLCV into the share units of the end of this range;
        # adj_close remains the provider's split-and-dividend-adjusted value.
        factors = pd.to_numeric(result["split_ratio"], errors="coerce")
        factors = factors.where(factors.notna(), 1.0)
        factors = factors.where(factors != 0, 1.0)
        future_factors = factors.iloc[::-1].cumprod().iloc[::-1].div(factors)
        for field_name in ("open", "high", "low", "close"):
            result[field_name] = pd.to_numeric(result[field_name], errors="coerce").div(
                future_factors
            )
        result["volume"] = pd.to_numeric(result["volume"], errors="coerce").mul(
            future_factors
        )
        result["adj_close"] = pd.to_numeric(result["adj_close"], errors="coerce")
        result["split_ratio"] = result["split_ratio"].map(
            lambda value: pd.NA if pd.isna(value) or float(value) == 1 else value
        )
    return result.sort_values("event_time").reset_index(drop=True)


def _fetch_with_retries(
    client: Any,
    symbol: str,
    start: date,
    end: date,
    sleep: Callable[[float], None],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    for attempt in range(RETRY_COUNT + 1):
        try:
            return client.fetch_daily(symbol, start, end)
        except TiingoRateLimitError:
            raise
        except Exception:
            if attempt == RETRY_COUNT:
                raise
            sleep(RETRY_BASE_DELAY_SECONDS * (2**attempt))
    raise RuntimeError("unreachable retry state")


@dataclass
class SymbolFetchSummary:
    """Human-inspectable outcome for one scope/key pair."""

    scope: str
    key: str
    ranges_fetched: list[str] = field(default_factory=list)
    rows_written: int = 0
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    nothing_to_fetch: bool = False


def fetch_prices(
    store: Store,
    symbols: list[tuple[str, str]],
    start: date,
    end: date,
    *,
    tiingo_api_key: str | None = None,
    retry_missing: bool = False,
    symbol_delay_seconds: float = 0.25,
    yahoo_client: Any | None = None,
    tiingo_client: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[str, int], None] | None = None,
) -> list[SymbolFetchSummary]:
    """Fetch uncovered daily ranges and record observations plus coverage.

    ``progress(symbol, rows_written)`` is called once per symbol when it is done.
    """
    if start > end:
        raise ValueError("start must be on or before end")
    yahoo = yahoo_client or YahooPriceClient()
    token = tiingo_api_key.strip() if tiingo_api_key else ""
    tiingo = tiingo_client or (TiingoPriceClient(token) if token else None)
    tiingo_stopped_reason: str | None = None
    run_id = store.begin_run("fetch prices")
    summaries: list[SymbolFetchSummary] = []
    try:
        for symbol_index, (scope, symbol) in enumerate(symbols):
            summary = SymbolFetchSummary(scope=scope, key=symbol)
            summaries.append(summary)
            missing_ranges = store.missing_ranges(
                scope,
                DATASET,
                symbol,
                start,
                end,
                retry_missing=retry_missing,
            )
            if not missing_ranges:
                summary.nothing_to_fetch = True
                if progress is not None:
                    progress(symbol, 0)
                continue
            for range_start, range_end in missing_ranges:
                summary.ranges_fetched.append(f"{range_start} through {range_end}")
                source = "yfinance"
                try:
                    daily, metadata = _fetch_with_retries(
                        yahoo, symbol, range_start, range_end, sleep
                    )
                    source = str(metadata.get("source", "yfinance"))
                except Exception as yahoo_error:
                    if tiingo is None or tiingo_stopped_reason is not None:
                        suffix = (
                            f"; Tiingo unavailable: {tiingo_stopped_reason}"
                            if tiingo_stopped_reason
                            else ""
                        )
                        reason = f"yfinance: {yahoo_error}{suffix}"
                        _record_coverage(
                            store, scope, symbol, source, range_start, range_end,
                            "ERROR", reason, 0, run_id
                        )
                        summary.errors.append(f"{range_start} through {range_end}: {reason}")
                        continue
                    try:
                        daily, metadata = _fetch_with_retries(
                            tiingo, symbol, range_start, range_end, sleep
                        )
                        source = str(metadata.get("source", "tiingo"))
                    except TiingoRateLimitError as limit_error:
                        tiingo_stopped_reason = str(limit_error)
                        reason = f"yfinance: {yahoo_error}; tiingo: {limit_error}"
                        _record_coverage(
                            store, scope, symbol, "tiingo", range_start, range_end,
                            "ERROR", reason, 0, run_id
                        )
                        summary.errors.append(f"{range_start} through {range_end}: {reason}")
                        continue
                    except Exception as tiingo_error:
                        reason = f"yfinance: {yahoo_error}; tiingo: {tiingo_error}"
                        _record_coverage(
                            store, scope, symbol, "tiingo", range_start, range_end,
                            "ERROR", reason, 0, run_id
                        )
                        summary.errors.append(f"{range_start} through {range_end}: {reason}")
                        continue

                if daily.empty:
                    reason = "provider returned no data"
                    _record_coverage(
                        store, scope, symbol, source, range_start, range_end,
                        "MISSING", reason, 0, run_id
                    )
                    summary.missing.append(f"{range_start} through {range_end}: {reason}")
                    continue

                normalized = daily.copy()
                fetched_at = datetime.now(timezone.utc)
                normalized["event_time"] = normalized["event_time"].map(
                    lambda value: pd.Timestamp(value).date()
                )
                normalized = normalized.loc[
                    normalized["event_time"].between(range_start, range_end)
                ].sort_values("event_time")
                if normalized.empty:
                    reason = "provider returned no data"
                    _record_coverage(
                        store, scope, symbol, source, range_start, range_end,
                        "MISSING", reason, 0, run_id
                    )
                    summary.missing.append(f"{range_start} through {range_end}: {reason}")
                    continue

                null_mask = normalized.loc[:, list(PRICE_FIELDS)].isna().any(axis=1)
                null_dates = set(normalized.loc[null_mask, "event_time"])
                valid = normalized.loc[~null_mask].copy()
                first_valid = min(valid["event_time"]) if not valid.empty else None
                if first_valid is None:
                    _record_coverage(
                        store, scope, symbol, source, range_start, range_end,
                        "MISSING", "provider returned null values", 0, run_id
                    )
                    summary.missing.append(
                        f"{range_start} through {range_end}: provider returned null values"
                    )
                    continue

                if first_valid > range_start:
                    early_end = first_valid - timedelta(days=1)
                    reason = f"no price history before {first_valid}"
                    _record_coverage(
                        store, scope, symbol, source, range_start, early_end,
                        "MISSING", reason, 0, run_id
                    )
                    summary.missing.append(f"{range_start} through {early_end}: {reason}")

                filtered_nulls = sorted(
                    value for value in null_dates if first_valid <= value <= range_end
                )
                segment_start = first_valid
                for null_date in filtered_nulls:
                    if segment_start < null_date:
                        segment_end = null_date - timedelta(days=1)
                        segment_rows = valid[
                            valid["event_time"].between(segment_start, segment_end)
                        ]
                        self_written = _store_price_rows(
                            store, segment_rows, scope, symbol, source, fetched_at, run_id
                        )
                        summary.rows_written += self_written
                        _record_coverage(
                            store, scope, symbol, source, segment_start, segment_end,
                            "OK", None, len(segment_rows), run_id
                        )
                    _record_coverage(
                        store, scope, symbol, source, null_date, null_date,
                        "MISSING", "provider returned null values", 0, run_id
                    )
                    summary.missing.append(
                        f"{null_date} through {null_date}: provider returned null values"
                    )
                    segment_start = null_date + timedelta(days=1)
                if segment_start <= range_end:
                    segment_rows = valid[valid["event_time"].between(segment_start, range_end)]
                    self_written = _store_price_rows(
                        store, segment_rows, scope, symbol, source, fetched_at, run_id
                    )
                    summary.rows_written += self_written
                    _record_coverage(
                        store, scope, symbol, source, segment_start, range_end,
                        "OK", None, len(segment_rows), run_id
                    )
            if progress is not None:
                progress(symbol, summary.rows_written)
            if symbol_delay_seconds and symbol_index < len(symbols) - 1:
                sleep(symbol_delay_seconds)
    finally:
        store.end_run(run_id)
    return summaries


def _record_coverage(
    store: Store,
    scope: str,
    symbol: str,
    source: str,
    range_start: date,
    range_end: date,
    status: str,
    reason: str | None,
    row_count: int,
    run_id: str,
) -> None:
    store.record_coverage(
        scope=scope,
        dataset=DATASET,
        key=symbol,
        source=source,
        range_start=range_start,
        range_end=range_end,
        status=status,
        reason=reason,
        row_count=row_count,
        run_id=run_id,
    )


def _store_price_rows(
    store: Store,
    daily: pd.DataFrame,
    scope: str,
    symbol: str,
    source: str,
    fetched_at: datetime,
    run_id: str,
) -> int:
    if daily.empty:
        return 0
    records: list[dict[str, Any]] = []
    for row in daily.itertuples(index=False):
        event_day = pd.Timestamp(row.event_time).date()
        available_at = datetime.combine(
            event_day, datetime_time(hour=21), tzinfo=timezone.utc
        )
        if available_at > fetched_at:
            continue
        values = row._asdict()
        for field_name in PRICE_FIELDS:
            records.append(
                _observation(scope, symbol, field_name, event_day, available_at,
                             values[field_name], source, fetched_at)
            )
        dividend = values.get("dividend")
        if not pd.isna(dividend) and float(dividend) != 0:
            records.append(
                _observation(scope, symbol, "dividend", event_day, available_at,
                             dividend, source, fetched_at)
            )
        split_ratio = values.get("split_ratio")
        if not pd.isna(split_ratio) and float(split_ratio) != 0 and float(split_ratio) != 1:
            records.append(
                _observation(scope, symbol, "split_ratio", event_day, available_at,
                             split_ratio, source, fetched_at)
            )
    if not records:
        return 0
    result = store.write_observations(pd.DataFrame.from_records(records), run_id)
    return result["inserted"]


def _observation(
    scope: str,
    symbol: str,
    field_name: str,
    event_day: date,
    available_at: datetime,
    value: Any,
    source: str,
    fetched_at: datetime,
) -> dict[str, Any]:
    return {
        "scope": scope,
        "dataset": DATASET,
        "key": symbol,
        "field": field_name,
        "event_time": event_day,
        "available_time": available_at,
        "value_num": value,
        "value_text": None,
        "source": source,
        "fetched_at": fetched_at,
    }


__all__ = [
    "NORMALIZED_COLUMNS",
    "PRICE_FIELDS",
    "SymbolFetchSummary",
    "TiingoPriceClient",
    "TiingoRateLimitError",
    "YahooPriceClient",
    "fetch_prices",
]
