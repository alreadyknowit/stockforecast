"""Fetch FRED observations with append-only real-time vintage history."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as datetime_time
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml

from stockforecast.calendar_utils import last_complete_friday, weekly_grid
from stockforecast.settings import PROJECT_ROOT
from stockforecast.store import OBSERVATION_COLUMNS, Store

FRED_BASE_URL = "https://api.stlouisfed.org/fred"
FRED_SERIES_URL = f"{FRED_BASE_URL}/series"
FRED_OBSERVATIONS_URL = f"{FRED_BASE_URL}/series/observations"
FRED_DATASET = "fred_series"
FRED_META_DATASET = "fred_meta"
FRED_SOURCE = "fred"
# FRED rejects realtime_end / observation_end after its own "today", which is the
# date in St. Louis (US Central time), not the caller's local date.
FRED_TIMEZONE = ZoneInfo("America/Chicago")
PAGE_SIZE = 100_000
RETRY_COUNT = 4
RETRYABLE_STATUS_CODES = {429}


class FredRequestError(RuntimeError):
    """FRED request or response decoding failed."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class _RateLimiter:
    """Keep request starts within the configured maximum rate."""

    def __init__(
        self,
        max_requests_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_requests_per_second <= 0:
            raise ValueError("FRED request rate must be greater than zero")
        self.interval = 1.0 / max_requests_per_second
        self.clock = clock
        self.sleep = sleep
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self.clock()
            if self._last_request_at is not None:
                delay = self.interval - (now - self._last_request_at) + 1e-9
                if delay > 0:
                    self.sleep(delay)
                    now = self.clock()
            self._last_request_at = now


class FredClient:
    """Small mockable HTTP client for the FRED series endpoints."""

    def __init__(
        self,
        api_key: str,
        max_requests_per_second: float = 2,
        session: Any = requests,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retry_base_delay_seconds: float = 0.5,
    ):
        key = api_key.strip()
        if not key:
            raise ValueError("FRED_API_KEY is required for FRED commands")
        self.api_key = key
        self.session = session
        self.rate_limiter = _RateLimiter(max_requests_per_second, clock, sleep)
        self.sleep = sleep
        self.retry_base_delay_seconds = retry_base_delay_seconds

    def _get_json(self, url: str, params: dict[str, Any]) -> Any:
        request_params = {**params, "api_key": self.api_key, "file_type": "json"}
        last_error: Exception | None = None
        for attempt in range(RETRY_COUNT):
            self.rate_limiter.acquire()
            try:
                response = self.session.get(url, params=request_params, timeout=30)
            except requests.RequestException as error:
                last_error = FredRequestError(
                    f"network request failed: {type(error).__name__}"
                )
                if attempt + 1 == RETRY_COUNT:
                    break
                self.sleep(self.retry_base_delay_seconds * (2**attempt))
                continue

            status = int(response.status_code)
            if status in RETRYABLE_STATUS_CODES or 500 <= status <= 599:
                last_error = FredRequestError(f"HTTP {status} for {url}", status)
                if attempt + 1 == RETRY_COUNT:
                    break
                self.sleep(self.retry_base_delay_seconds * (2**attempt))
                continue

            try:
                payload = response.json()
            except (ValueError, json.JSONDecodeError) as error:
                if status >= 400:
                    raise FredRequestError(
                        f"HTTP {status} for {url}: invalid JSON", status
                    ) from error
                raise FredRequestError(f"Invalid JSON from {url}: {error}", status) from error

            if status >= 400:
                message = payload.get("error_message") if isinstance(payload, dict) else None
                detail = str(message or f"HTTP {status}")
                raise FredRequestError(detail, status)
            if not isinstance(payload, dict):
                raise FredRequestError(f"Invalid JSON object from {url}", status)
            return payload

        raise FredRequestError(
            f"{last_error or 'FRED request failed'} after {RETRY_COUNT} tries",
            last_error.status_code if isinstance(last_error, FredRequestError) else None,
        )

    def get_series(self, series_id: str) -> dict[str, Any]:
        """Fetch series metadata."""
        payload = self._get_json(FRED_SERIES_URL, {"series_id": series_id})
        series = payload.get("seriess")
        if isinstance(series, list) and not series:
            raise FredRequestError("series not found", status_code=400)
        if not isinstance(series, list) or not isinstance(series[0], dict):
            raise FredRequestError(f"Invalid series metadata response for {series_id}")
        if str(series[0].get("id", "")).upper() != series_id.upper():
            raise FredRequestError(f"Invalid series metadata response for {series_id}")
        return series[0]

    def get_observations_page(
        self,
        series_id: str,
        offset: int,
        *,
        start: date,
        end: date,
        mode: str,
    ) -> dict[str, Any]:
        """Fetch one page of daily values or vintage validity periods."""
        params: dict[str, Any] = {
            "series_id": series_id,
            "limit": PAGE_SIZE,
            "offset": offset,
            "output_type": 1,
        }
        if mode == "daily":
            params.update(
                {"observation_start": start.isoformat(), "observation_end": end.isoformat()}
            )
        else:
            params.update({"realtime_start": start.isoformat(), "realtime_end": end.isoformat()})
        return self._get_json(FRED_OBSERVATIONS_URL, params)


@dataclass(frozen=True)
class MacroSeries:
    """One configured FRED series."""

    id: str
    name: str
    mode: str
    lag_days: int = 1


@dataclass
class MacroSeriesSummary:
    """Human-readable outcome for one series fetch."""

    series_id: str
    rows_written: int = 0
    meta_rows_written: int = 0
    dropped_missing_values: int = 0
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    ranges_fetched: list[str] = field(default_factory=list)
    nothing_to_fetch: bool = False


def load_macro_series(path: Path | str | None = None) -> list[MacroSeries]:
    """Load and validate the configured series list."""
    config_path = Path(path) if path is not None else PROJECT_ROOT / "configs" / "macro_series.yaml"
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError(f"{config_path} must contain a list of macro series")
    result: list[MacroSeries] = []
    seen: set[str] = set()
    for entry in values:
        if not isinstance(entry, dict):
            raise ValueError(f"{config_path} entries must be mappings")
        series_id = entry.get("id")
        name = entry.get("name")
        mode = entry.get("mode")
        lag_days = entry.get("lag_days", 1)
        if not isinstance(series_id, str) or not series_id.strip():
            raise ValueError(f"{config_path} series id must not be empty")
        series_id = series_id.strip().upper()
        if series_id in seen:
            raise ValueError(f"duplicate series id in {config_path}: {series_id}")
        if series_id.startswith("USREC"):
            raise ValueError(f"recession series are not allowed in {config_path}: {series_id}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{config_path} series {series_id} needs a name")
        if mode not in {"daily", "vintage"}:
            raise ValueError(f"{config_path} series {series_id} mode must be daily or vintage")
        if isinstance(lag_days, bool) or not isinstance(lag_days, int) or lag_days < 0:
            raise ValueError(f"{config_path} series {series_id} lag_days must be non-negative")
        if mode == "vintage" and "lag_days" in entry:
            raise ValueError(f"{config_path} vintage series {series_id} cannot set lag_days")
        seen.add(series_id)
        result.append(MacroSeries(series_id, name.strip(), mode, lag_days))
    return result


def macro_range(
    today: date,
    warmup_weeks: int,
    window_weeks: int,
    history_days_before_grid: int,
) -> tuple[date, date]:
    """Return the requested FRED observation/realtime range."""
    grid = weekly_grid(today, warmup_weeks=warmup_weeks, window_weeks=window_weeks)
    first_grid = grid[0].date if grid else last_complete_friday(today)
    return first_grid - timedelta(days=history_days_before_grid), today


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def fred_today(now: Callable[[], datetime] = _utc_now) -> date:
    """FRED's current date: today in America/Chicago, never the local date."""
    current = now()
    if current.tzinfo is None:
        raise ValueError("fred_today needs a timezone-aware clock")
    return current.astimezone(FRED_TIMEZONE).date()


def _metadata_row(
    series: MacroSeries,
    metadata: dict[str, Any],
    fetched_at: datetime,
) -> dict[str, Any]:
    data = {
        name: metadata.get(name)
        for name in (
            "title",
            "units",
            "frequency",
            "seasonal_adjustment",
            "observation_start",
            "observation_end",
            "last_updated",
        )
    }
    return {
        "scope": "global",
        "dataset": FRED_META_DATASET,
        "key": series.id,
        "field": "meta",
        "event_time": fetched_at.date(),
        "available_time": fetched_at,
        "value_num": 1,
        "value_text": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        "source": FRED_SOURCE,
        "fetched_at": fetched_at,
    }


def _iter_observation_pages(
    client: FredClient,
    series: MacroSeries,
    start: date,
    end: date,
):
    offset = 0
    while True:
        page = client.get_observations_page(
            series.id, offset, start=start, end=end, mode=series.mode
        )
        observations = page.get("observations")
        if not isinstance(observations, list):
            raise FredRequestError(f"Invalid observations response for {series.id}")
        yield observations
        count = page.get("count")
        try:
            total = int(count) if count is not None else None
        except (TypeError, ValueError) as error:
            raise FredRequestError(f"Invalid observations count for {series.id}") from error
        if total is not None:
            offset += len(observations)
            if offset >= total or not observations:
                break
        elif len(observations) < PAGE_SIZE:
            break
        else:
            offset += len(observations)


def _observation_row(
    series: MacroSeries,
    item: dict[str, Any],
    fetched_at: datetime,
    requested_start: date,
) -> dict[str, Any] | None:
    raw_value = item.get("value")
    if raw_value == ".":
        return None
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as error:
        raise FredRequestError(
            f"Invalid observation value for {series.id}: {raw_value!r}"
        ) from error
    try:
        event_day = date.fromisoformat(str(item["date"]))
        if series.mode == "daily":
            available = datetime.combine(
                event_day + timedelta(days=series.lag_days),
                datetime_time(23, 59, 59),
                tzinfo=timezone.utc,
            )
            value_text = None
        else:
            realtime_start = date.fromisoformat(str(item["realtime_start"]))
            realtime_end = str(item["realtime_end"])
            available = datetime.combine(
                realtime_start,
                datetime_time(23, 59, 59),
                tzinfo=timezone.utc,
            )
            text_value: dict[str, Any] = {"realtime_end": realtime_end}
            if realtime_start == requested_start:
                text_value["clipped"] = True
            value_text = json.dumps(text_value, separators=(",", ":"))
    except (KeyError, TypeError, ValueError) as error:
        raise FredRequestError(f"Invalid observation dates for {series.id}: {error}") from error

    return {
        "scope": "global",
        "dataset": FRED_DATASET,
        "key": series.id,
        "field": series.id,
        "event_time": event_day,
        "available_time": available,
        "value_num": value,
        "value_text": value_text,
        "source": FRED_SOURCE,
        "fetched_at": fetched_at,
    }


def _is_series_not_found(error: FredRequestError) -> bool:
    message = str(error).lower()
    return error.status_code == 404 or (
        error.status_code == 400
        and "series" in message
        and any(term in message for term in ("not exist", "not found", "invalid"))
    )


def _record_coverage(
    store: Store,
    series: MacroSeries,
    start: date,
    end: date,
    status: str,
    reason: str | None,
    row_count: int,
    run_id: str,
) -> None:
    store.record_coverage(
        scope="global",
        dataset=FRED_DATASET,
        key=series.id,
        source=FRED_SOURCE,
        range_start=start,
        range_end=end,
        status=status,
        reason=reason,
        row_count=row_count,
        run_id=run_id,
    )


def fetch_macro(
    store: Store,
    series_list: list[MacroSeries],
    start: date,
    end: date,
    client: FredClient,
    *,
    retry_missing: bool = False,
    now: Callable[[], datetime] = _utc_now,
) -> list[MacroSeriesSummary]:
    """Fetch configured FRED data into the store and update its coverage ledger.

    ``end`` is capped at ``fred_today(now)`` so no request asks for a date after
    FRED's own today, and ledger ranges end there too.
    """
    end = min(end, fred_today(now))
    if start > end:
        raise ValueError("start must be on or before end")
    run_id = store.begin_run("fetch macro")
    summaries: list[MacroSeriesSummary] = []
    try:
        for series in series_list:
            summary = MacroSeriesSummary(series.id)
            summaries.append(summary)
            ranges = store.missing_ranges(
                "global",
                FRED_DATASET,
                series.id,
                start,
                end,
                retry_missing=retry_missing,
            )
            summary.nothing_to_fetch = not ranges
            if ranges:
                summary.ranges_fetched.extend(f"{left} through {right}" for left, right in ranges)

            try:
                metadata = client.get_series(series.id)
                fetched_at = now()
                meta_row = _metadata_row(series, metadata, fetched_at)
                meta_frame = pd.DataFrame([meta_row], columns=OBSERVATION_COLUMNS)
                summary.meta_rows_written = store.write_observations(meta_frame, run_id)["inserted"]
            except FredRequestError as error:
                if _is_series_not_found(error):
                    reason = "series not found"
                    summary.errors.append(reason)
                    for range_start, range_end in ranges:
                        _record_coverage(
                            store, series, range_start, range_end, "ERROR", reason, 0, run_id
                        )
                    continue
                summary.errors.append(str(error))
                for range_start, range_end in ranges:
                    _record_coverage(
                        store, series, range_start, range_end, "ERROR", str(error), 0, run_id
                    )
                continue

            for range_start, range_end in ranges:
                try:
                    rows: list[dict[str, Any]] = []
                    for page in _iter_observation_pages(
                        client, series, range_start, range_end
                    ):
                        for item in page:
                            if not isinstance(item, dict):
                                raise FredRequestError(f"Invalid observation row for {series.id}")
                            if series.mode == "daily" and item.get("value") == ".":
                                summary.dropped_missing_values += 1
                                continue
                            row = _observation_row(series, item, now(), range_start)
                            if row is not None:
                                rows.append(row)
                    if not rows:
                        reason = "series has no observations in range"
                        summary.missing.append(reason)
                        _record_coverage(
                            store, series, range_start, range_end, "MISSING", reason, 0, run_id
                        )
                        continue

                    observation_frame = pd.DataFrame(rows, columns=OBSERVATION_COLUMNS)
                    written = store.write_observations(observation_frame, run_id)
                    summary.rows_written += written["inserted"]
                    earliest = min(row["event_time"] for row in rows)
                    if series.mode == "daily" and earliest > range_start:
                        reason = f"series has no observations before {earliest.isoformat()}"
                        summary.missing.append(reason)
                        _record_coverage(
                            store,
                            series,
                            range_start,
                            earliest - timedelta(days=1),
                            "MISSING",
                            reason,
                            0,
                            run_id,
                        )
                        _record_coverage(
                            store,
                            series,
                            earliest,
                            range_end,
                            "OK",
                            None,
                            len(rows),
                            run_id,
                        )
                    else:
                        _record_coverage(
                            store,
                            series,
                            range_start,
                            range_end,
                            "OK",
                            None,
                            len(rows),
                            run_id,
                        )
                except FredRequestError as error:
                    reason = str(error)
                    summary.errors.append(reason)
                    _record_coverage(
                        store, series, range_start, range_end, "ERROR", reason, 0, run_id
                    )
        store.end_run(run_id)
    except Exception as error:
        store.end_run(run_id, note=str(error))
        raise
    return summaries


def macro_list(store: Store, series_list: list[MacroSeries]) -> pd.DataFrame:
    """Summarize stored rows and coverage by configured series."""
    rows: list[dict[str, Any]] = []
    for series in series_list:
        result = store.connection.execute(
            """
            SELECT COUNT(*), MIN(event_time), MAX(event_time)
            FROM observations
            WHERE scope = 'global' AND dataset = ? AND key = ? AND field = ?
            """,
            [FRED_DATASET, series.id, series.id],
        ).fetchone()
        coverage = store.coverage_report(scope="global", dataset=FRED_DATASET, key=series.id)
        statuses = []
        for status in ("OK", "MISSING", "ERROR"):
            matched = coverage.loc[coverage["status"] == status]
            if not matched.empty:
                reasons = sorted(
                    {
                        reason
                        for value in matched["reasons"].tolist()
                        for reason in (str(value) if pd.notna(value) else "").split("; ")
                        if reason
                    }
                )
                suffix = f" ({'; '.join(reasons)})" if reasons else ""
                statuses.append(f"{status}{suffix}")
        rows.append(
            {
                "id": series.id,
                "name": series.name,
                "mode": series.mode,
                "rows_stored": int(result[0]),
                "first_event_time": result[1],
                "last_event_time": result[2],
                "coverage": "; ".join(statuses) if statuses else "no coverage",
            }
        )
    return pd.DataFrame(rows)


def macro_timeline(
    store: Store,
    series_id: str,
    *,
    as_of: date | None = None,
    last: int | None = None,
) -> pd.DataFrame:
    """Return a raw vintage timeline or the latest vintages available as of a date."""
    if last is not None and last < 1:
        raise ValueError("last must be at least one")
    frame = store.query_observations(scope="global", dataset=FRED_DATASET, key=series_id.upper())
    if frame.empty:
        return pd.DataFrame(columns=["event_time", "value", "available_time", "clipped"])

    if as_of is not None:
        cutoff = datetime.combine(as_of, datetime_time(23, 59, 59))
        frame = frame.loc[frame["available_time"] <= cutoff].copy()
        frame = frame.sort_values(["event_time", "available_time", "fetched_at"])
        frame = frame.drop_duplicates(subset=["event_time"], keep="last")

    def clipped_flag(value: Any) -> bool:
        if not isinstance(value, str) or not value:
            return False
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return False
        return bool(decoded.get("clipped", False)) if isinstance(decoded, dict) else False

    result = pd.DataFrame(
        {
            "event_time": frame["event_time"],
            "value": frame["value_num"],
            "available_time": frame["available_time"],
            "clipped": frame["value_text"].map(clipped_flag),
        }
    )
    result = result.sort_values(["event_time", "available_time"])
    if last is not None:
        result = result.tail(last)
    return result.reset_index(drop=True)


__all__ = [
    "FRED_DATASET",
    "FRED_META_DATASET",
    "FRED_OBSERVATIONS_URL",
    "FRED_SERIES_URL",
    "FredClient",
    "FredRequestError",
    "MacroSeries",
    "MacroSeriesSummary",
    "fetch_macro",
    "load_macro_series",
    "macro_list",
    "fred_today",
    "macro_range",
    "macro_timeline",
]
