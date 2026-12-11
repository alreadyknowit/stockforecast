"""Fetch point-in-time SEC filing and XBRL company-facts observations."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as datetime_time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests
import yaml

from stockforecast.settings import PROJECT_ROOT
from stockforecast.store import OBSERVATION_COLUMNS, Store

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_SUBMISSION_FILE_URL = "https://data.sec.gov/submissions/{name}"
SEC_COMPANYCONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{tag}.json"
)
TICKER_CACHE_NAME = "company_tickers.json"
TICKER_CACHE_MAX_AGE = timedelta(days=7)
FACT_DATASET = "edgar_fact"
FILING_DATASET = "edgar_filing"
ALLOWED_FACT_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}
ALLOWED_FILING_FORMS = {"8-K", "8-K/A", "10-K", "10-K/A", "10-Q", "10-Q/A", "4", "4/A"}
RETRYABLE_STATUS_CODES = {403, 429}
RETRY_COUNT = 4


class EdgarRequestError(RuntimeError):
    """Raised when the SEC request fails after its retry budget."""


class RateLimiter:
    """Serialize request starts to a configurable maximum rate."""

    def __init__(
        self,
        max_requests_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_requests_per_second <= 0 or max_requests_per_second > 5:
            raise ValueError("SEC request rate must be greater than 0 and at most 5 per second")
        self.interval = 1.0 / max_requests_per_second
        self.clock = clock
        self.sleep = sleep
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Wait until one request may start without exceeding the configured rate."""
        with self._lock:
            now = self.clock()
            if self._last_request_at is not None:
                delay = self.interval - (now - self._last_request_at) + 1e-9
                if delay > 0:
                    self.sleep(delay)
                    now = self.clock()
            self._last_request_at = now


class EdgarClient:
    """Thin mockable adapter for SEC JSON endpoints with SEC-compliant throttling."""

    def __init__(
        self,
        user_agent_email: str,
        max_requests_per_second: float = 5,
        session: Any = requests,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retry_base_delay_seconds: float = 0.5,
    ):
        email = user_agent_email.strip()
        if not email:
            raise ValueError("SEC_USER_AGENT_EMAIL is required for SEC EDGAR commands")
        self.headers = {"User-Agent": f"stockforecast {email}"}
        self.session = session
        self.rate_limiter = RateLimiter(max_requests_per_second, clock, sleep)
        self.sleep = sleep
        self.retry_base_delay_seconds = retry_base_delay_seconds

    def get_json(self, url: str) -> Any:
        """GET and decode one SEC JSON resource, retrying required status codes."""
        last_error: Exception | None = None
        for attempt in range(RETRY_COUNT):
            self.rate_limiter.acquire()
            try:
                response = self.session.get(url, headers=self.headers, timeout=30)
            except requests.RequestException as error:
                last_error = error
                if attempt + 1 == RETRY_COUNT:
                    break
                self.sleep(self.retry_base_delay_seconds * (2**attempt))
                continue

            status_code = int(response.status_code)
            if status_code in RETRYABLE_STATUS_CODES or 500 <= status_code <= 599:
                last_error = EdgarRequestError(f"HTTP {status_code} for {url}")
                if attempt + 1 == RETRY_COUNT:
                    break
                self.sleep(self.retry_base_delay_seconds * (2**attempt))
                continue
            if status_code >= 400:
                response.raise_for_status()
            try:
                return response.json()
            except (ValueError, json.JSONDecodeError) as error:
                raise EdgarRequestError(f"Invalid JSON from {url}: {error}") from error

        raise EdgarRequestError(f"{last_error or 'SEC request failed'} after {RETRY_COUNT} tries")

    def get_company_tickers(self) -> Any:
        return self.get_json(SEC_TICKERS_URL)

    def get_submissions(self, cik: str) -> Any:
        return self.get_json(SEC_SUBMISSIONS_URL.format(cik=cik))

    def get_submissions_file(self, name: str) -> Any:
        return self.get_json(SEC_SUBMISSION_FILE_URL.format(name=Path(name).name))

    def get_company_facts(self, cik: str) -> Any:
        return self.get_json(SEC_COMPANYFACTS_URL.format(cik=cik))

    def get_company_concept(self, cik: str, taxonomy: str, tag: str) -> Any | None:
        """One XBRL concept for one issuer (a small slice of companyfacts); None on 404."""
        try:
            return self.get_json(
                SEC_COMPANYCONCEPT_URL.format(cik=cik, taxonomy=taxonomy, tag=tag)
            )
        except requests.HTTPError as error:
            response = getattr(error, "response", None)
            if response is not None and int(response.status_code) == 404:
                return None
            raise


@dataclass
class EdgarTickerSummary:
    """Human-readable outcomes for one ticker fetch."""

    ticker: str
    facts_written: int = 0
    filings_written: int = 0
    key_conflicts: int = 0
    distinct_tags: int = 0
    configured_tag_count: int = 0
    filings_by_form: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    nothing_to_fetch: bool = False
    ciks: list[str] = field(default_factory=list)


def load_concepts(path: Path | str | None = None) -> list[str]:
    """Load the configured taxonomy:tag list."""
    concepts_path = (
        Path(path) if path is not None else PROJECT_ROOT / "configs" / "edgar_concepts.yaml"
    )
    values = yaml.safe_load(concepts_path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or any(
        not isinstance(value, str) or ":" not in value for value in values
    ):
        raise ValueError(f"{concepts_path} must contain a list of taxonomy:tag strings")
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def _ticker_map_from_payload(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("SEC company ticker list must be a JSON object")
    result: dict[str, str] = {}
    for record in payload.values():
        if not isinstance(record, dict) or "ticker" not in record or "cik_str" not in record:
            continue
        ticker = str(record["ticker"]).strip().upper()
        if ticker:
            result[ticker] = str(record["cik_str"]).zfill(10)
    return result


def read_ticker_cache(data_dir: Path | str, now: datetime | None = None) -> dict[str, str] | None:
    """Read the company ticker cache only when it is no more than seven days old."""
    path = Path(data_dir) / "cache" / TICKER_CACHE_NAME
    if not path.is_file():
        return None
    reference = now or datetime.now(timezone.utc)
    age = reference.timestamp() - path.stat().st_mtime
    if age < 0 or age > TICKER_CACHE_MAX_AGE.total_seconds():
        return None
    try:
        return _ticker_map_from_payload(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _write_ticker_cache(data_dir: Path | str, payload: Any) -> dict[str, str]:
    resolved_tickers = _ticker_map_from_payload(payload)
    cache_dir = Path(data_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / TICKER_CACHE_NAME
    temporary_path = cache_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary_path.replace(cache_path)
    return resolved_tickers


def ticker_map(
    data_dir: Path | str,
    client: EdgarClient,
    now: datetime | None = None,
) -> dict[str, str]:
    """Return a seven-day cached SEC ticker map, refreshing it when needed."""
    cached = read_ticker_cache(data_dir, now)
    return (
        cached
        if cached is not None
        else _write_ticker_cache(data_dir, client.get_company_tickers())
    )


def parse_utc(value: str | datetime) -> datetime:
    """Parse SEC timestamps and return a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        timestamp = value
    else:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _filed_fallback(value: str) -> datetime:
    filed_date = date.fromisoformat(value[:10])
    return datetime.combine(filed_date, datetime_time(23, 59, 59), tzinfo=timezone.utc)


def _duration(start: str | None, end: str) -> str:
    if not start:
        return "instant"
    days = (date.fromisoformat(end[:10]) - date.fromisoformat(start[:10])).days + 1
    for low, high, code in (
        (80, 100, "P3M"),
        (170, 200, "P6M"),
        (260, 290, "P9M"),
        (350, 380, "P12M"),
    ):
        if low <= days <= high:
            return code
    return f"P{days}D"


def _parallel_rows(block: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(block, dict):
        return []
    columns = {name: value for name, value in block.items() if isinstance(value, list)}
    row_count = max((len(values) for values in columns.values()), default=0)
    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        rows.append(
            {
                name: values[index] if index < len(values) else None
                for name, values in columns.items()
            }
        )
    return rows


def _filing_items(value: Any) -> list[str]:
    if not value:
        return []
    result = []
    for part in re.split(r"[;,]", str(value)):
        item = part.strip()
        if item:
            result.append(item)
    return result


def submissions_filings(
    payload: Any,
    client: EdgarClient,
    wanted_start: date,
) -> list[dict[str, Any]]:
    """Read the recent submissions and older pages that overlap the wanted start date."""
    if not isinstance(payload, dict) or not isinstance(payload.get("filings"), dict):
        raise ValueError("SEC submissions response has no filings object")
    filings = payload["filings"]
    pages = [filings.get("recent", {})]
    older_files = filings.get("files", [])
    if not isinstance(older_files, list):
        raise ValueError("SEC submissions filings.files must be a list")
    relevant_files = []
    for page in older_files:
        if not isinstance(page, dict) or not page.get("name"):
            continue
        filing_to = page.get("filingTo")
        if filing_to is None or date.fromisoformat(str(filing_to)[:10]) >= wanted_start:
            relevant_files.append(page)
    relevant_files.sort(key=lambda page: str(page.get("filingTo", "9999-12-31")), reverse=True)
    for page in relevant_files:
        older = client.get_submissions_file(str(page["name"]))
        if not isinstance(older, dict):
            raise ValueError(f"SEC submissions page {page['name']} is not a JSON object")
        pages.append(older)

    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for block in pages:
        for raw in _parallel_rows(block):
            form = str(raw.get("form") or "")
            accession = str(raw.get("accessionNumber") or "")
            filing_date = str(raw.get("filingDate") or "")
            if form not in ALLOWED_FILING_FORMS or not accession or not filing_date:
                continue
            available_time = (
                parse_utc(str(raw["acceptanceDateTime"]))
                if raw.get("acceptanceDateTime")
                else _filed_fallback(filing_date)
            )
            identity = (accession, form)
            if identity in seen:
                continue
            seen.add(identity)
            result.append(
                {
                    "form": form,
                    "accession": accession,
                    "filing_date": filing_date,
                    "report_date": raw.get("reportDate"),
                    "event_time": str(raw.get("reportDate") or filing_date)[:10],
                    "available_time": available_time,
                    "items": _filing_items(raw.get("items")) if form.startswith("8-K") else [],
                    "primary_document": raw.get("primaryDocument"),
                }
            )
    return result


def _fact_observations(
    payload: Any,
    ticker: str,
    concepts: list[str],
    acceptance_by_accession: dict[str, datetime],
    fetched_at: datetime,
) -> tuple[list[dict[str, Any]], set[str]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("facts"), dict):
        raise ValueError("SEC companyfacts response has no facts object")
    matched: list[dict[str, Any]] = []
    found_tags: set[str] = set()
    for concept in concepts:
        taxonomy, tag = concept.split(":", 1)
        tax_facts = payload["facts"].get(taxonomy, {})
        fact = tax_facts.get(tag) if isinstance(tax_facts, dict) else None
        if not isinstance(fact, dict):
            continue
        units = fact.get("units", {})
        if not isinstance(units, dict):
            continue
        for unit, entries in units.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("form") not in ALLOWED_FACT_FORMS:
                    continue
                if not entry.get("end") or "val" not in entry:
                    continue
                filed = str(entry.get("filed") or "")
                accession = str(entry.get("accn") or "")
                if not filed:
                    continue
                available_time = acceptance_by_accession.get(accession)
                if available_time is None:
                    available_time = _filed_fallback(filed)
                if available_time > fetched_at:
                    raise ValueError(
                        f"SEC acceptance time is in the future for accession {accession}"
                    )
                metadata = {
                    "unit": unit,
                    "fy": entry.get("fy"),
                    "fp": entry.get("fp"),
                    "form": entry.get("form"),
                    "accn": entry.get("accn"),
                    "filed": entry.get("filed"),
                    "frame": entry.get("frame"),
                }
                if entry.get("start") is not None:
                    metadata["start"] = entry["start"]
                matched.append(
                    {
                        "scope": "ticker",
                        "dataset": FACT_DATASET,
                        "key": ticker,
                        "field": (
                            f"{concept}|{unit}|{_duration(entry.get('start'), str(entry['end']))}"
                        ),
                        "event_time": date.fromisoformat(str(entry["end"])[:10]),
                        "available_time": available_time,
                        "value_num": entry["val"],
                        "value_text": json.dumps(
                            metadata, ensure_ascii=False, separators=(",", ":")
                        ),
                        "source": "sec_edgar_companyfacts",
                        "fetched_at": fetched_at,
                    }
                )
                found_tags.add(concept)
    return matched, found_tags


def _filing_observations(
    filings: list[dict[str, Any]],
    ticker: str,
    fetched_at: datetime,
) -> list[dict[str, Any]]:
    rows = []
    for filing in filings:
        metadata = {
            "accession": filing["accession"],
            "filing_date": filing["filing_date"],
            "items": filing["items"],
            "primary_document": filing["primary_document"],
        }
        rows.append(
            {
                "scope": "ticker",
                "dataset": FILING_DATASET,
                "key": ticker,
                "field": f"{filing['form']}:{filing['accession']}",
                "event_time": date.fromisoformat(filing["event_time"][:10]),
                "available_time": filing["available_time"],
                "value_num": 1,
                "value_text": json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
                "source": "sec_edgar_submissions",
                "fetched_at": fetched_at,
            }
        )
    return rows


def _is_not_found(error: Exception) -> bool:
    response = getattr(error, "response", None)
    return response is not None and int(getattr(response, "status_code", 0)) == 404


def _label(cik: str, several: bool, message: str) -> str:
    return f"CIK {cik}: {message}" if several else message


def ticker_ciks(
    ticker: str, ciks: dict[str, str], cik_lists: dict[str, list[str]] | None
) -> list[str]:
    """CIKs to read for a ticker: its configured ``ciks`` list, else the SEC map entry."""
    listed = (cik_lists or {}).get(ticker)
    if listed:
        return [str(cik).zfill(10) for cik in listed]
    return [ciks[ticker]] if ticker in ciks else []


def _within_ranges(row: dict[str, Any], ranges: list[tuple[date, date]]) -> bool:
    available_day = row["available_time"].date()
    return any(start <= available_day <= end for start, end in ranges)


def _record_coverage(
    store: Store,
    dataset: str,
    ticker: str,
    ranges: list[tuple[date, date]],
    source: str,
    run_id: str,
    rows: list[dict[str, Any]] | None = None,
    missing_reason: str | None = None,
    error_reason: str | None = None,
) -> tuple[int, list[str], list[str]]:
    inserted_total = 0
    missing_reasons: list[str] = []
    errors: list[str] = []
    for start, end in ranges:
        range_rows = [row for row in (rows or []) if start <= row["available_time"].date() <= end]
        if error_reason:
            status, reason, count = "ERROR", error_reason, 0
            errors.append(error_reason)
        elif not range_rows:
            reason = missing_reason or "no records in range"
            status, count = "MISSING", 0
            missing_reasons.append(reason)
        else:
            status, reason, count = "OK", None, len(range_rows)
            frame = pd.DataFrame(range_rows, columns=OBSERVATION_COLUMNS)
            inserted_total += store.write_observations(frame, run_id)["inserted"]
        store.record_coverage(
            scope="ticker",
            dataset=dataset,
            key=ticker,
            source=source,
            range_start=start,
            range_end=end,
            status=status,
            reason=reason,
            row_count=count,
            run_id=run_id,
        )
    return inserted_total, missing_reasons, errors


def fetch_edgar(
    store: Store,
    tickers: list[str],
    wanted_start: date,
    wanted_end: date,
    data_dir: Path | str,
    concepts: list[str],
    client: EdgarClient,
    retry_missing: bool = False,
    progress: Callable[[str, int], None] | None = None,
    cik_lists: dict[str, list[str]] | None = None,
) -> list[EdgarTickerSummary]:
    """Fetch submissions before companyfacts for every ticker with uncovered dates.

    ``cik_lists`` maps a ticker to its configured CIKs (current first, then
    predecessors after a change of SEC registrant). Facts and filings of every
    listed CIK are stored under the ticker with their own available_time; the
    same fact under two CIKs keeps both rows when their keys differ, and the
    as-of rules pick the visible one. ``progress(ticker, facts + filings
    written)`` is called once per ticker.
    """

    def report(summary: EdgarTickerSummary) -> None:
        if progress is not None:
            progress(summary.ticker, summary.facts_written + summary.filings_written)

    run_id = store.begin_run("fetch edgar")
    summaries: list[EdgarTickerSummary] = []
    try:
        if not any(
            store.missing_ranges("ticker", dataset, ticker, wanted_start, wanted_end, retry_missing)
            for ticker in tickers
            for dataset in (FACT_DATASET, FILING_DATASET)
        ):
            summaries = [
                EdgarTickerSummary(
                    ticker=ticker,
                    configured_tag_count=len(concepts),
                    nothing_to_fetch=True,
                )
                for ticker in tickers
            ]
            for summary in summaries:
                report(summary)
            store.end_run(run_id, "nothing to fetch")
            return summaries
        try:
            ciks = ticker_map(data_dir, client)
        except Exception as error:
            for ticker in tickers:
                summary = EdgarTickerSummary(ticker, configured_tag_count=len(concepts))
                reason = str(error)
                summary.errors.append(reason)
                for dataset, source in (
                    (FACT_DATASET, "sec_edgar_companyfacts"),
                    (FILING_DATASET, "sec_edgar_submissions"),
                ):
                    ranges = store.missing_ranges(
                        "ticker", dataset, ticker, wanted_start, wanted_end, retry_missing
                    )
                    _record_coverage(
                        store, dataset, ticker, ranges, source, run_id, error_reason=reason
                    )
                summaries.append(summary)
                report(summary)
            store.end_run(run_id, "issuer ticker list failed")
            return summaries

        for ticker in tickers:
            summary = EdgarTickerSummary(ticker, configured_tag_count=len(concepts))
            fact_ranges = store.missing_ranges(
                "ticker", FACT_DATASET, ticker, wanted_start, wanted_end, retry_missing
            )
            filing_ranges = store.missing_ranges(
                "ticker", FILING_DATASET, ticker, wanted_start, wanted_end, retry_missing
            )
            if not fact_ranges and not filing_ranges:
                summary.nothing_to_fetch = True
                summaries.append(summary)
                report(summary)
                continue
            cik_list = ticker_ciks(ticker, ciks, cik_lists)
            summary.ciks = cik_list
            if not cik_list:
                reason = "ticker not found in SEC company list"
                summary.missing.append(reason)
                for dataset, ranges, source in (
                    (FACT_DATASET, fact_ranges, "sec_edgar_companyfacts"),
                    (FILING_DATASET, filing_ranges, "sec_edgar_submissions"),
                ):
                    _record_coverage(
                        store,
                        dataset,
                        ticker,
                        ranges,
                        source,
                        run_id,
                        missing_reason=reason,
                    )
                summaries.append(summary)
                report(summary)
                continue

            several = len(cik_list) > 1
            submissions: list[dict[str, Any]] = []
            submission_errors: list[str] = []
            seen_filings: set[tuple[str, str]] = set()
            for cik in cik_list:
                try:
                    submission_payload = client.get_submissions(cik)
                    for filing in submissions_filings(submission_payload, client, wanted_start):
                        identity = (filing["accession"], filing["form"])
                        if identity not in seen_filings:
                            seen_filings.add(identity)
                            submissions.append(filing)
                except Exception as error:
                    submission_errors.append(_label(cik, several, str(error)))
            submissions_error = "; ".join(submission_errors) or None

            filing_rows = _filing_observations(submissions, ticker, datetime.now(timezone.utc))
            acceptance_by_accession = {
                row["accession"]: row["available_time"] for row in submissions
            }
            if filing_ranges:
                rows_in_range = [row for row in filing_rows if _within_ranges(row, filing_ranges)]
                inserted, missing, errors = _record_coverage(
                    store,
                    FILING_DATASET,
                    ticker,
                    filing_ranges,
                    "sec_edgar_submissions",
                    run_id,
                    rows=rows_in_range,
                    missing_reason="no filings in range",
                    error_reason=submissions_error,
                )
                summary.filings_written = inserted
                summary.missing.extend(missing)
                summary.errors.extend(errors)
                summary.filings_by_form = {
                    form: sum(1 for row in rows_in_range if row["field"].split(":", 1)[0] == form)
                    for form in sorted({row["field"].split(":", 1)[0] for row in rows_in_range})
                }

            if fact_ranges:
                fact_errors: list[str] = []
                fact_rows: list[dict[str, Any]] = []
                found_tags: set[str] = set()
                for cik in cik_list:
                    try:
                        companyfacts = client.get_company_facts(cik)
                        cik_rows, cik_tags = _fact_observations(
                            companyfacts,
                            ticker,
                            concepts,
                            acceptance_by_accession,
                            datetime.now(timezone.utc),
                        )
                    except Exception as error:
                        if several and _is_not_found(error):
                            # A new registrant may have no XBRL facts yet.
                            continue
                        fact_errors.append(_label(cik, several, str(error)))
                        continue
                    fact_rows.extend(cik_rows)
                    found_tags |= cik_tags
                facts_error = "; ".join(fact_errors) or None
                summary.distinct_tags = len(found_tags)
                range_rows = [row for row in fact_rows if _within_ranges(row, fact_ranges)]
                if facts_error:
                    missing_reason = None
                elif not fact_rows:
                    missing_reason = (
                        "no XBRL facts for configured tags (possibly non-10-K/10-Q filer)"
                    )
                else:
                    missing_reason = "no 10-K/10-Q facts filed in range"
                inserted, missing, errors = _record_coverage(
                    store,
                    FACT_DATASET,
                    ticker,
                    fact_ranges,
                    "sec_edgar_companyfacts",
                    run_id,
                    rows=range_rows,
                    missing_reason=missing_reason,
                    error_reason=facts_error,
                )
                summary.facts_written = inserted
                summary.missing.extend(missing)
                summary.errors.extend(errors)
            summaries.append(summary)
            report(summary)
        total_conflicts = len(store.key_conflicts.get(run_id, []))
        for summary in summaries:
            summary.key_conflicts = total_conflicts
        store.end_run(run_id)
        return summaries
    except Exception as error:
        store.end_run(run_id, str(error))
        raise


def fact_overview(store: Store, ticker: str) -> pd.DataFrame:
    """Summarize stored fact tags and their first and last event dates."""
    observations = store.query_observations(
        scope="ticker", dataset=FACT_DATASET, key=ticker.upper()
    )
    if observations.empty:
        return pd.DataFrame(columns=["tag", "fact_count", "first_period_end", "last_period_end"])
    observations["field"] = observations["field"].str.split("|", n=1).str[0]
    return (
        observations.groupby("field", as_index=False)
        .agg(
            fact_count=("field", "size"),
            first_period_end=("event_time", "min"),
            last_period_end=("event_time", "max"),
        )
        .rename(columns={"field": "tag"})
        .sort_values("tag")
        .reset_index(drop=True)
    )


def fact_timeline(
    store: Store, ticker: str, concept: str, duration: str | None = None
) -> pd.DataFrame:
    """Return one concept's point-in-time history and mark later revised values."""
    observations = store.query_observations(
        scope="ticker", dataset=FACT_DATASET, key=ticker.upper()
    )
    pieces = (
        observations["field"].str.split("|", n=2, expand=True) if not observations.empty else None
    )
    if pieces is not None:
        mask = pieces[0].str.startswith(concept)
        if duration:
            mask &= pieces[2].eq(duration)
        observations = observations.loc[mask].copy()
    columns = [
        "start",
        "end",
        "fp",
        "form",
        "accession",
        "value",
        "unit",
        "duration",
        "available_time",
        "changed_from",
    ]
    if observations.empty:
        return pd.DataFrame(columns=columns)
    entries: list[dict[str, Any]] = []
    for row in observations.itertuples(index=False):
        metadata = json.loads(row.value_text)
        entries.append(
            {
                "start": metadata.get("start"),
                "end": pd.Timestamp(row.event_time).date(),
                "fp": metadata.get("fp"),
                "form": metadata.get("form"),
                "accession": metadata.get("accn"),
                "value": row.value_num,
                "unit": metadata.get("unit"),
                "duration": str(row.field).split("|")[-1],
                "available_time": pd.Timestamp(row.available_time).tz_localize("UTC"),
                "accn": metadata.get("accn"),
                "changed_from": "",
                "start_key": metadata.get("start"),
            }
        )
    entries.sort(key=lambda row: (row["end"], row["available_time"], row["accn"] or ""))
    prior_values: dict[tuple[str, str | None, date], tuple[float, str | None]] = {}
    for entry in entries:
        key = (str(entry["unit"]), entry["start_key"], entry["end"])
        previous = prior_values.get(key)
        if previous and entry["accn"] != previous[1] and entry["value"] != previous[0]:
            entry["changed_from"] = previous[0]
        prior_values[key] = (entry["value"], entry["accn"])
    return pd.DataFrame(entries).loc[:, columns]


def filing_overview(
    store: Store,
    ticker: str,
    form: str | None = None,
    items: str | None = None,
) -> pd.DataFrame:
    """Return stored filing-list rows filtered by form and optional item number."""
    observations = store.query_observations(
        scope="ticker", dataset=FILING_DATASET, key=ticker.upper()
    )
    rows: list[dict[str, Any]] = []
    wanted_items = set(_filing_items(items)) if items else None
    for row in observations.itertuples(index=False):
        metadata = json.loads(row.value_text)
        filing_form, _, accession = str(row.field).partition(":")
        filing_items = metadata.get("items", [])
        if form and filing_form != form:
            continue
        if wanted_items is not None and not wanted_items.intersection(filing_items):
            continue
        rows.append(
            {
                "date": metadata.get("filing_date"),
                "available_time": pd.Timestamp(row.available_time).tz_localize("UTC"),
                "form": filing_form,
                "accession": accession or metadata.get("accession"),
                "items": ",".join(filing_items),
            }
        )
    return pd.DataFrame(rows, columns=["date", "available_time", "form", "accession", "items"])


__all__ = [
    "EdgarClient",
    "EdgarTickerSummary",
    "EdgarRequestError",
    "FACT_DATASET",
    "FILING_DATASET",
    "RateLimiter",
    "fact_overview",
    "fact_timeline",
    "fetch_edgar",
    "filing_overview",
    "load_concepts",
    "read_ticker_cache",
    "submissions_filings",
    "ticker_map",
]
