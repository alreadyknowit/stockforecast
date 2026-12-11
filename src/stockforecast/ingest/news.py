"""Fetch and inspect point-in-time Finnhub company news."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import pandas as pd
import requests

from stockforecast.calendar_utils import last_complete_friday, weekly_grid
from stockforecast.store import OBSERVATION_COLUMNS, Store

FINNHUB_COMPANY_NEWS_URL = "https://finnhub.io/api/v1/company-news"
NEWS_DATASET = "news_company"
NEWS_SOURCE = "finnhub"
EMPTY_WINDOW_REASON = "provider returned no articles in window (no news or history limit)"
TRANSIENT_RETRIES = 3
# Finnhub company-news returns at most this many items per request. Found from
# the stored one-day window counts (`store mark-news-truncated` prints them).
DEFAULT_PER_REQUEST_CAP = 250
TRUNCATED = "TRUNCATED"


def truncated_reason(item_count: int) -> str:
    """Ledger reason of a one-day window that hit the provider's per-request cap."""
    return (
        f"provider returned {item_count} items, the per-request maximum; "
        "the day is incomplete"
    )


def history_limit_reason(max_history_days: int) -> str:
    """Ledger reason for windows the free plan cannot serve (no request is made)."""
    return f"older than provider free history (news_max_history_days={max_history_days})"


def beyond_history_limit(window_end: date, today: date, max_history_days: int | None) -> bool:
    """True when a window ends more than ``max_history_days`` before ``today``."""
    return max_history_days is not None and (today - window_end).days > max_history_days


class FinnhubRequestError(RuntimeError):
    """Finnhub request failed or returned an invalid response."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_body: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class FinnhubRateLimitError(FinnhubRequestError):
    """The one allowed retry after HTTP 429 also failed."""


class FinnhubRateLimiter:
    """Serialize request starts to a configured per-minute maximum."""

    def __init__(
        self,
        max_requests_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_requests_per_minute <= 0 or max_requests_per_minute > 60:
            raise ValueError("Finnhub request rate must be greater than 0 and at most 60/minute")
        self.interval = 60.0 / max_requests_per_minute
        self.clock = clock
        self.sleep = sleep
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Wait until one request can start without exceeding the configured rate."""
        with self._lock:
            now = self.clock()
            if self._last_request_at is not None:
                delay = self.interval - (now - self._last_request_at) + 1e-9
                if delay > 0:
                    self.sleep(delay)
                    now = self.clock()
            self._last_request_at = now


class FinnhubClient:
    """Small mockable HTTP client for Finnhub's company-news endpoint."""

    def __init__(
        self,
        api_key: str,
        max_requests_per_minute: int = 30,
        session: Any = requests,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retry_base_delay_seconds: float = 0.5,
    ):
        key = api_key.strip()
        if not key:
            raise ValueError("FINNHUB_API_KEY is required for news commands")
        self.api_key = key
        self.session = session
        self.rate_limiter = FinnhubRateLimiter(max_requests_per_minute, clock, sleep)
        self.sleep = sleep
        self.retry_base_delay_seconds = retry_base_delay_seconds

    def get_company_news(self, ticker: str, start: date, end: date) -> list[dict[str, Any]]:
        """Fetch one inclusive company-news date range."""
        params = {
            "symbol": ticker,
            "from": start.isoformat(),
            "to": end.isoformat(),
            "token": self.api_key,
        }
        transient_retries = 0
        rate_limit_retried = False

        while True:
            self.rate_limiter.acquire()
            try:
                response = self.session.get(
                    FINNHUB_COMPANY_NEWS_URL,
                    params=params,
                    timeout=30,
                )
            except requests.RequestException as error:
                if transient_retries >= TRANSIENT_RETRIES:
                    raise FinnhubRequestError(
                        f"network request failed after {TRANSIENT_RETRIES} retries "
                        f"({type(error).__name__})"
                    ) from error
                self._wait_for_transient_retry(transient_retries)
                transient_retries += 1
                continue

            status = int(response.status_code)
            if status == 429:
                if rate_limit_retried:
                    raise FinnhubRateLimitError("HTTP 429 after one 60-second retry", status)
                rate_limit_retried = True
                self.sleep(60)
                continue
            if 500 <= status <= 599:
                if transient_retries >= TRANSIENT_RETRIES:
                    raise FinnhubRequestError(
                        f"HTTP {status} after {TRANSIENT_RETRIES} retries", status
                    )
                self._wait_for_transient_retry(transient_retries)
                transient_retries += 1
                continue
            if status >= 400:
                response_body = str(getattr(response, "text", "") or "")
                response_body = response_body.replace(self.api_key, "[REDACTED]")
                raise FinnhubRequestError(f"HTTP {status}", status, response_body=response_body)

            try:
                payload = response.json()
            except (ValueError, json.JSONDecodeError) as error:
                if transient_retries >= TRANSIENT_RETRIES:
                    raise FinnhubRequestError(
                        f"invalid JSON response after {TRANSIENT_RETRIES} retries"
                    ) from error
                self._wait_for_transient_retry(transient_retries)
                transient_retries += 1
                continue
            if not isinstance(payload, list):
                raise FinnhubRequestError("company-news response must be a JSON array")
            if any(not isinstance(item, dict) for item in payload):
                raise FinnhubRequestError("company-news response contains a non-object item")
            return payload

    def _wait_for_transient_retry(self, retry_number: int) -> None:
        self.sleep(self.retry_base_delay_seconds * (2**retry_number))


@dataclass
class NewsTickerSummary:
    """Human-readable outcomes for one ticker's news fetch."""

    ticker: str
    windows_fetched: int = 0
    articles_written: int = 0
    windows_missing: int = 0
    windows_error: int = 0
    windows_truncated: int = 0
    skipped_items: int = 0
    earliest_article_date: date | None = None
    latest_article_date: date | None = None
    key_conflicts: int = 0
    nothing_to_fetch: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def news_wanted_range(
    today: date,
    warmup_weeks: int,
    window_weeks: int,
    lookback_days_before_grid: int,
) -> tuple[date, date]:
    """Return the inclusive company-news range from grid history through today."""
    grid = weekly_grid(today, warmup_weeks, window_weeks)
    first_grid_date = grid[0].date if grid else last_complete_friday(today)
    return first_grid_date - timedelta(days=lookback_days_before_grid), today


def _base_windows(start: date, end: date, window_days: int) -> list[tuple[date, date]]:
    windows: list[tuple[date, date]] = []
    current = start
    while current <= end:
        window_end = min(end, current + timedelta(days=window_days - 1))
        windows.append((current, window_end))
        current = window_end + timedelta(days=1)
    return list(reversed(windows))


def missing_news_windows(
    store: Store | None,
    ticker: str,
    start: date,
    end: date,
    window_days: int,
    retry_missing: bool = False,
) -> list[tuple[date, date]]:
    """List uncovered subwindows in newest-first order, optionally consulting the ledger."""
    if window_days <= 0:
        raise ValueError("window_days must be greater than zero")
    if start > end:
        raise ValueError("start must be on or before end")

    latest_status_by_day: dict[date, str] = {}
    if store is not None and not retry_missing:
        coverage_rows = store.connection.execute(
            """
            SELECT range_start, range_end, status, fetched_at
            FROM coverage
            WHERE scope = 'ticker' AND dataset = ? AND key = ?
              AND range_start <= ? AND range_end >= ?
            ORDER BY fetched_at
            """,
            [NEWS_DATASET, ticker.upper(), end, start],
        ).fetchall()
        for covered_start, covered_end, status, _fetched_at in coverage_rows:
            current = max(start, covered_start)
            clipped_end = min(end, covered_end)
            while current <= clipped_end:
                latest_status_by_day[current] = status
                current += timedelta(days=1)

    result: list[tuple[date, date]] = []
    for window_start, window_end in _base_windows(start, end, window_days):
        missing = (
            store.missing_ranges(
                "ticker",
                NEWS_DATASET,
                ticker.upper(),
                window_start,
                window_end,
                retry_missing=retry_missing,
            )
            if store is not None
            else [(window_start, window_end)]
        )
        if latest_status_by_day:
            filtered: list[tuple[date, date]] = []
            for missing_start, missing_end in missing:
                current = missing_start
                segment_start: date | None = None
                while current <= missing_end:
                    latest_status = latest_status_by_day.get(current)
                    should_fetch = latest_status not in {"OK", "MISSING", TRUNCATED}
                    if should_fetch and segment_start is None:
                        segment_start = current
                    elif not should_fetch and segment_start is not None:
                        filtered.append((segment_start, current - timedelta(days=1)))
                        segment_start = None
                    current += timedelta(days=1)
                if segment_start is not None:
                    filtered.append((segment_start, missing_end))
            missing = filtered
        result.extend(reversed(missing))
    return result


def article_observations(
    ticker: str,
    items: list[dict[str, Any]],
    fetched_at: datetime,
) -> tuple[list[dict[str, Any]], int]:
    """Map valid Finnhub entries to append-only news observations."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    for item in items:
        article_id = item.get("id")
        headline = item.get("headline")
        raw_datetime = item.get("datetime")
        if article_id is None or not str(article_id).strip() or not isinstance(headline, str):
            skipped += 1
            continue
        if not headline.strip() or isinstance(raw_datetime, bool) or raw_datetime is None:
            skipped += 1
            continue
        try:
            available_time = datetime.fromtimestamp(float(raw_datetime), tz=timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            skipped += 1
            continue

        stored_fields = {
            "headline": headline,
            "source": item.get("source"),
            "url": item.get("url"),
            "related": item.get("related"),
            "category": item.get("category"),
            "id": article_id,
        }
        rows.append(
            {
                "scope": "ticker",
                "dataset": NEWS_DATASET,
                "key": ticker.upper(),
                "field": f"headline:{article_id}",
                "event_time": available_time.date(),
                "available_time": available_time,
                "value_num": 1,
                "value_text": json.dumps(stored_fields, separators=(",", ":"), ensure_ascii=False),
                "source": NEWS_SOURCE,
                "fetched_at": fetched_at,
            }
        )
    return rows, skipped


def fetch_news(
    store: Store,
    tickers: list[str],
    wanted_start: date,
    wanted_end: date,
    client: FinnhubClient,
    *,
    window_days: int = 14,
    retry_missing: bool = False,
    max_history_days: int | None = None,
    today: date | None = None,
    progress: Callable[[str, int], None] | None = None,
    per_request_cap: int = DEFAULT_PER_REQUEST_CAP,
) -> list[NewsTickerSummary]:
    """Fetch uncovered ticker news windows, newest first, recording every outcome.

    A one-day window that returns ``per_request_cap`` items or more is stored but
    recorded TRUNCATED (the provider's maximum; the day is incomplete).

    Windows ending more than ``max_history_days`` before ``today`` are recorded MISSING
    without a request (the free plan cannot serve them). ``progress(ticker, articles)``
    is called once per ticker when its last window is done.
    """
    if window_days <= 0:
        raise ValueError("window_days must be greater than zero")
    if wanted_start > wanted_end:
        raise ValueError("wanted_start must be on or before wanted_end")

    run_id = store.begin_run("fetch news")
    reference_day = today or date.today()
    summaries = {ticker.upper(): NewsTickerSummary(ticker.upper()) for ticker in tickers}
    pending: deque[tuple[str, date, date]] = deque()
    too_old: list[tuple[str, date, date]] = []

    for ticker in summaries:
        _annotate_prior_history_limited_windows(store, run_id, ticker)
        for missing_start, missing_end in missing_news_windows(
            store,
            ticker,
            wanted_start,
            wanted_end,
            window_days,
            retry_missing,
        ):
            if beyond_history_limit(missing_end, reference_day, max_history_days):
                too_old.append((ticker, missing_start, missing_end))
            else:
                pending.append((ticker, missing_start, missing_end))
        if not any(task[0] == ticker for task in pending) and not any(
            task[0] == ticker for task in too_old
        ):
            summaries[ticker].nothing_to_fetch = True

    for ticker, range_start, range_end in too_old:
        _record_coverage(
            store,
            run_id,
            ticker,
            range_start,
            range_end,
            "MISSING",
            history_limit_reason(int(max_history_days or 0)),
            0,
        )
        summaries[ticker].windows_missing += 1

    order = list(summaries)
    reported = 0

    def report_done() -> None:
        # Report finished tickers in input order; stop at the first one with work left.
        nonlocal reported
        if progress is None:
            return
        while reported < len(order):
            name = order[reported]
            if any(task[0] == name for task in pending):
                return
            progress(name, summaries[name].articles_written)
            reported += 1

    try:
        while pending:
            report_done()
            ticker, range_start, range_end = pending.popleft()
            summary = summaries[ticker]
            try:
                items = client.get_company_news(ticker, range_start, range_end)
            except FinnhubRateLimitError:
                unfinished = [(ticker, range_start, range_end), *pending]
                for unfinished_ticker, unfinished_start, unfinished_end in unfinished:
                    unfinished_summary = summaries[unfinished_ticker]
                    reason = "rate limit"
                    _record_coverage(
                        store,
                        run_id,
                        unfinished_ticker,
                        unfinished_start,
                        unfinished_end,
                        "ERROR",
                        reason,
                        0,
                    )
                    unfinished_summary.windows_error += 1
                    unfinished_summary.errors.append(reason)
                pending.clear()
                break
            except FinnhubRequestError as error:
                reason = None
                if error.status_code in {401, 403}:
                    reason = _provider_history_reason(
                        store,
                        ticker,
                        range_end,
                        error.status_code,
                        error.response_body or "",
                    )
                if reason is not None:
                    _record_coverage(
                        store,
                        run_id,
                        ticker,
                        range_start,
                        range_end,
                        "MISSING",
                        reason,
                        0,
                    )
                    summary.windows_missing += 1
                    continue
                reason = str(error) or type(error).__name__
                _record_coverage(
                    store,
                    run_id,
                    ticker,
                    range_start,
                    range_end,
                    "ERROR",
                    reason,
                    0,
                )
                summary.windows_error += 1
                summary.errors.append(reason)
                continue
            except Exception as error:
                reason = str(error) or type(error).__name__
                _record_coverage(
                    store,
                    run_id,
                    ticker,
                    range_start,
                    range_end,
                    "ERROR",
                    reason,
                    0,
                )
                summary.windows_error += 1
                summary.errors.append(reason)
                continue

            summary.windows_fetched += 1
            if len(items) >= 200 and range_start < range_end:
                midpoint = range_start + timedelta(days=(range_end - range_start).days // 2)
                newer_half = (midpoint + timedelta(days=1), range_end)
                older_half = (range_start, midpoint)
                pending.appendleft((ticker, *older_half))
                pending.appendleft((ticker, *newer_half))
                continue
            if len(items) >= 200:
                summary.warnings.append(
                    f"{range_start} through {range_end} returned {len(items)} articles "
                    "for a one-day window"
                )

            fetched_at = datetime.now(timezone.utc)
            rows, skipped = article_observations(ticker, items, fetched_at)
            summary.skipped_items += skipped
            if rows:
                frame = pd.DataFrame(rows, columns=list(OBSERVATION_COLUMNS))
                write_result = store.write_observations(frame, run_id)
                summary.articles_written += write_result["inserted"]
                event_dates = [row["event_time"] for row in rows]
                earliest = min(event_dates)
                latest = max(event_dates)
                summary.earliest_article_date = min(
                    filter(None, (summary.earliest_article_date, earliest))
                )
                summary.latest_article_date = max(
                    filter(None, (summary.latest_article_date, latest))
                )
                capped = range_start == range_end and len(items) >= per_request_cap
                _record_coverage(
                    store,
                    run_id,
                    ticker,
                    range_start,
                    range_end,
                    TRUNCATED if capped else "OK",
                    truncated_reason(len(items)) if capped else None,
                    len(rows),
                )
                if capped:
                    summary.windows_truncated += 1
            elif items:
                _record_coverage(
                    store,
                    run_id,
                    ticker,
                    range_start,
                    range_end,
                    "OK",
                    None,
                    0,
                )
            else:
                history_reason = _provider_history_reason(store, ticker, range_end, 200, "[]")
                _record_coverage(
                    store,
                    run_id,
                    ticker,
                    range_start,
                    range_end,
                    "MISSING",
                    history_reason or EMPTY_WINDOW_REASON,
                    0,
                )
                summary.windows_missing += 1

        report_done()
        for summary in summaries.values():
            summary.key_conflicts = len(store.key_conflicts.get(run_id, []))
        store.end_run(run_id)
        return list(summaries.values())
    except Exception as error:
        store.end_run(run_id, str(error))
        raise


def _record_coverage(
    store: Store,
    run_id: str,
    ticker: str,
    range_start: date,
    range_end: date,
    status: str,
    reason: str | None,
    row_count: int,
) -> None:
    store.record_coverage(
        scope="ticker",
        dataset=NEWS_DATASET,
        key=ticker,
        source=NEWS_SOURCE,
        range_start=range_start,
        range_end=range_end,
        status=status,
        reason=reason,
        row_count=row_count,
        run_id=run_id,
    )


def _provider_history_reason(
    store: Store,
    ticker: str,
    range_end: date,
    status_code: int,
    response_body: str,
) -> str | None:
    """Explain an old range as provider-limited only before observed history."""
    earliest = store.connection.execute(
        """
        SELECT MIN(event_time) FROM observations
        WHERE scope = 'ticker' AND dataset = ? AND key = ?
        """,
        [NEWS_DATASET, ticker.upper()],
    ).fetchone()[0]
    if earliest is None or range_end >= earliest:
        return None
    short_body = " ".join(response_body.split()) or "<empty body>"
    if len(short_body) > 120:
        short_body = short_body[:117] + "..."
    return (
        f"provider free plan serves no history before {earliest.isoformat()} "
        f"(HTTP {status_code}: {short_body})"
    )


def _annotate_prior_history_limited_windows(store: Store, run_id: str, ticker: str) -> None:
    """Append precise reasons to prior empty windows before observed history."""
    earliest = store.connection.execute(
        """
        SELECT MIN(event_time) FROM observations
        WHERE scope = 'ticker' AND dataset = ? AND key = ?
        """,
        [NEWS_DATASET, ticker.upper()],
    ).fetchone()[0]
    if earliest is None:
        return
    rows = store.connection.execute(
        """
        SELECT DISTINCT range_start, range_end
        FROM coverage
        WHERE scope = 'ticker' AND dataset = ? AND key = ?
          AND status = 'MISSING' AND reason = ? AND range_end < ?
        ORDER BY range_start, range_end
        """,
        [NEWS_DATASET, ticker.upper(), EMPTY_WINDOW_REASON, earliest],
    ).fetchall()
    for range_start, range_end in rows:
        reason = _provider_history_reason(store, ticker, range_end, 200, "[]")
        if reason is None:
            continue
        already_recorded = store.connection.execute(
            """
            SELECT 1 FROM coverage
            WHERE scope = 'ticker' AND dataset = ? AND key = ?
              AND range_start = ? AND range_end = ? AND status = 'MISSING' AND reason = ?
            LIMIT 1
            """,
            [NEWS_DATASET, ticker.upper(), range_start, range_end, reason],
        ).fetchone()
        if already_recorded:
            continue
        _record_coverage(
            store,
            run_id,
            ticker,
            range_start,
            range_end,
            "MISSING",
            reason,
            0,
        )


@dataclass
class TruncationMark:
    """Result of marking capped one-day news windows TRUNCATED."""

    max_count: int | None
    max_frequency: int
    cap: int
    candidates: int
    added: int
    already: int
    days: list[tuple[str, date, int]] = field(default_factory=list)


def one_day_window_counts(store: Store) -> pd.DataFrame:
    """Stored item counts of one-day news windows that were recorded OK.

    Columns: key, day, row_count (the largest count recorded for that day).
    """
    return store.connection.execute(
        """
        SELECT key, range_start AS day, MAX(row_count) AS row_count
        FROM coverage
        WHERE scope = 'ticker' AND dataset = ? AND status = 'OK'
          AND range_start = range_end
        GROUP BY key, range_start
        ORDER BY key, range_start
        """,
        [NEWS_DATASET],
    ).fetchdf()


def mark_truncated_news_days(store: Store, cap: int, *, apply: bool) -> TruncationMark:
    """Add TRUNCATED ledger rows for one-day OK windows whose stored count is >= cap.

    Only coverage rows are added; observations and existing ledger rows are untouched.
    With ``apply`` False nothing is written (the result lists what would be added).
    """
    if cap <= 0:
        raise ValueError("cap must be greater than zero")
    counts = one_day_window_counts(store)
    max_count = None if counts.empty else int(counts["row_count"].max())
    max_frequency = 0 if counts.empty else int((counts["row_count"] == max_count).sum())
    capped = counts.loc[counts["row_count"] >= cap]
    existing = {
        (str(key), day)
        for key, day in store.connection.execute(
            """
            SELECT key, range_start FROM coverage
            WHERE scope = 'ticker' AND dataset = ? AND status = ? AND range_start = range_end
            """,
            [NEWS_DATASET, TRUNCATED],
        ).fetchall()
    }
    result = TruncationMark(max_count, max_frequency, cap, len(capped), 0, 0)
    run_id = store.begin_run("store mark-news-truncated") if apply else None
    try:
        for key, day, count in capped.itertuples(index=False):
            day = pd.Timestamp(day).date()
            result.days.append((str(key), day, int(count)))
            if (str(key), day) in existing:
                result.already += 1
                continue
            if run_id is not None:
                _record_coverage(
                    store, run_id, str(key), day, day, TRUNCATED, truncated_reason(int(count)),
                    int(count),
                )
            result.added += 1
    finally:
        if run_id is not None:
            store.end_run(run_id)
    return result


def month_starts(start: date, end: date) -> list[date]:
    """Return each calendar month's first day within an inclusive date range."""
    months: list[date] = []
    current = date(start.year, start.month, 1)
    while current <= end:
        months.append(current)
        current = date(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return months


def monthly_article_counts(
    store: Store,
    ticker: str,
    start: date,
    end: date,
) -> list[tuple[str, int]]:
    """Count stored article observations for every month in the wanted range."""
    observations = store.query_observations(
        scope="ticker",
        dataset=NEWS_DATASET,
        key=ticker.upper(),
        event_from=start,
        event_to=end,
    )
    counts: dict[str, int] = {}
    for event_time in observations["event_time"]:
        month = pd.Timestamp(event_time).strftime("%Y-%m")
        counts[month] = counts.get(month, 0) + 1
    return [
        (month.strftime("%Y-%m"), counts.get(month.strftime("%Y-%m"), 0))
        for month in month_starts(start, end)
    ]


def stored_articles(
    store: Store,
    ticker: str,
    start: date | None = None,
    end: date | None = None,
) -> list[dict[str, Any]]:
    """Return stored article display fields ordered newest first."""
    observations = store.query_observations(
        scope="ticker",
        dataset=NEWS_DATASET,
        key=ticker.upper(),
        event_from=start,
        event_to=end,
    )
    articles: list[dict[str, Any]] = []
    for row in observations.itertuples(index=False):
        try:
            payload = json.loads(row.value_text)
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        articles.append(
            {
                "available_time": pd.Timestamp(row.available_time),
                "source": row.source,
                "headline": payload.get("headline", ""),
                "url": payload.get("url") or "",
            }
        )
    return sorted(articles, key=lambda article: article["available_time"], reverse=True)


__all__ = [
    "DEFAULT_PER_REQUEST_CAP",
    "EMPTY_WINDOW_REASON",
    "TRUNCATED",
    "TruncationMark",
    "mark_truncated_news_days",
    "one_day_window_counts",
    "truncated_reason",
    "FinnhubClient",
    "FinnhubRateLimitError",
    "FinnhubRateLimiter",
    "FinnhubRequestError",
    "NEWS_DATASET",
    "NEWS_SOURCE",
    "NewsTickerSummary",
    "article_observations",
    "fetch_news",
    "month_starts",
    "missing_news_windows",
    "monthly_article_counts",
    "news_wanted_range",
    "stored_articles",
]
