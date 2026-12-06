"""Fetch and inspect the Philadelphia Fed Survey of Professional Forecasters."""

from __future__ import annotations

import json
import re
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin

import pandas as pd
import requests
from openpyxl import load_workbook

from stockforecast.store import OBSERVATION_COLUMNS, Store

SPF_RELEASE_DATES_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/spf-release-dates.txt"
)
SPF_DATA_PAGE_URL = (
    "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/mean-forecasts"
)
SPF_SOURCE = "philly_fed_spf"
SPF_DATASET = "spf_mean_level"
SPF_CACHE_FILENAME = "meanLevel.xlsx"
SEP_SERIES = ("FEDTARMD", "FEDTARMDLR", "FEDTARCTM", "FEDTARCTMLR")


class SPFRequestError(RuntimeError):
    """An SPF HTTP request or response failed."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SurveyRelease:
    """A deadline and public release date for one SPF survey."""

    year: int
    quarter: str
    deadline: date
    release: date
    flag: str | None = None

    @property
    def survey(self) -> str:
        return f"{self.year}{self.quarter}"


@dataclass(frozen=True)
class WorkbookSheet:
    """A worksheet's discovered headers and data rows."""

    name: str
    headers: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    first_survey: str | None
    last_survey: str | None

    @property
    def has_year_quarter(self) -> bool:
        normalized = {header.strip().upper() for header in self.headers}
        return "YEAR" in normalized and "QUARTER" in normalized


@dataclass
class SPFFetchSummary:
    """Readable result for one SPF fetch run."""

    rows_written: int = 0
    keys_processed: int = 0
    skipped_sheets: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    releases_due: list[str] = field(default_factory=list)
    downloaded_workbook: bool = False
    used_cached_workbook: bool = False
    nothing_to_fetch: bool = False
    footnotes: str = ""


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)


def discover_mean_level_url(html: str, base_url: str = SPF_DATA_PAGE_URL) -> str | None:
    """Find and resolve the live meanLevel.xlsx link on the Philadelphia Fed page."""
    parser = _AnchorParser()
    parser.feed(html)
    for href in parser.hrefs:
        if "meanlevel.xlsx" in href.lower():
            return urljoin(base_url, href)
    return None


def _parse_calendar_date(raw: str) -> date:
    month_text, day_text, year_text = raw.split("/")
    year_suffix = int(year_text)
    year = 1900 + year_suffix if year_suffix >= 69 else 2000 + year_suffix
    return date(year, int(month_text), int(day_text))


_SURVEY_LINE = re.compile(
    r"^\s*(?:(?P<year_before>(?:19|20)\d{2})\s+)?"
    r"(?P<quarter>Q[1-4])\s*"
    r"(?:(?P<year_after>(?:19|20)\d{2})\s+)?(?P<remainder>.*?)\s*$",
    re.IGNORECASE,
)
_DATE_TOKEN = re.compile(r"(?<!\d)(\d{1,2}/\d{1,2}/\d{2})\s*(\*{1,3})?(?!\d)")


def parse_spf_release_dates(text: str) -> list[SurveyRelease]:
    """Parse the Philadelphia Fed's whitespace-delimited release-date table."""
    releases: list[SurveyRelease] = []
    active_year: int | None = None
    for line in text.splitlines():
        match = _SURVEY_LINE.match(line)
        if not match:
            continue
        quarter = match.group("quarter").upper()
        explicit_year = match.group("year_before") or match.group("year_after")
        if explicit_year:
            active_year = int(explicit_year)
        elif quarter == "Q1":
            # Every calendar year must be introduced on its Q1 row.
            continue
        if active_year is None:
            continue
        remainder = match.group("remainder")
        date_tokens = list(_DATE_TOKEN.finditer(remainder))
        if len(date_tokens) < 2:
            continue
        try:
            deadline = _parse_calendar_date(date_tokens[0].group(1))
            release = _parse_calendar_date(date_tokens[1].group(1))
        except ValueError:
            continue
        flag = date_tokens[1].group(2) or date_tokens[0].group(2) or None
        releases.append(SurveyRelease(active_year, quarter, deadline, release, flag))
    return releases


def extract_spf_footnotes(text: str) -> str:
    """Return the table's trailing footnote text for human display."""
    lines = text.splitlines()
    release_line_indexes = [
        index
        for index, line in enumerate(lines)
        if (match := _SURVEY_LINE.match(line)) is not None
        and len(list(_DATE_TOKEN.finditer(match.group("remainder")))) >= 2
    ]
    if not release_line_indexes:
        return ""
    footer = [line.strip() for line in lines[release_line_indexes[-1] + 1 :] if line.strip()]
    return "\n".join(footer)


class SPFClient:
    """Small mockable HTTP client for the SPF text schedule and workbook."""

    def __init__(
        self,
        email: str,
        *,
        session: Any = requests,
        timeout_seconds: float = 30,
    ) -> None:
        normalized_email = email.strip()
        if not normalized_email:
            raise ValueError("SEC_USER_AGENT_EMAIL is required for SPF downloads")
        self.email = normalized_email
        self.session = session
        self.timeout_seconds = timeout_seconds
        self.user_agent = f"stockforecast {normalized_email}"

    def _get(self, url: str) -> Any:
        try:
            response = self.session.get(
                url,
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as error:
            raise SPFRequestError(f"network request failed: {type(error).__name__}") from error
        status = int(response.status_code)
        if status == 403:
            raise SPFRequestError(f"HTTP 403 for {url}", status_code=403)
        if status >= 400:
            raise SPFRequestError(f"HTTP {status} for {url}", status_code=status)
        return response

    def get_release_dates_text(self) -> str:
        """Download the release-date text file."""
        response = self._get(SPF_RELEASE_DATES_URL)
        return str(response.text)

    def get_mean_level_workbook(self, cache_dir: Path | str) -> Path:
        """Discover and download the current workbook into a cache directory."""
        page = self._get(SPF_DATA_PAGE_URL)
        workbook_url = discover_mean_level_url(str(page.text), SPF_DATA_PAGE_URL)
        if workbook_url is None:
            raise SPFRequestError("data file link not found on page")
        response = self._get(workbook_url)
        target_dir = Path(cache_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / SPF_CACHE_FILENAME
        target.write_bytes(response.content)
        return target


def _header_row_index(values: list[tuple[Any, ...]]) -> int | None:
    for index, row in enumerate(values):
        normalized = {str(value).strip().upper() for value in row if value is not None}
        if "YEAR" in normalized and "QUARTER" in normalized:
            return index
    return None


def read_workbook_layout(path: Path | str) -> list[WorkbookSheet]:
    """Read all sheets, discovering headers and survey extents from workbook cells."""
    workbook = load_workbook(Path(path), read_only=True, data_only=True)
    result: list[WorkbookSheet] = []
    try:
        for worksheet in workbook.worksheets:
            matrix = [tuple(row) for row in worksheet.iter_rows(values_only=True)]
            nonempty_index = next(
                (
                    index
                    for index, row in enumerate(matrix)
                    if any(value is not None for value in row)
                ),
                None,
            )
            if nonempty_index is None:
                result.append(WorkbookSheet(worksheet.title, (), (), None, None))
                continue
            header_index = _header_row_index(matrix)
            if header_index is None:
                header_index = nonempty_index
            raw_headers = matrix[header_index]
            headers = tuple(
                str(value).strip()
                if value is not None and str(value).strip()
                else f"Column {index + 1}"
                for index, value in enumerate(raw_headers)
            )
            body = tuple(
                row
                for row in matrix[header_index + 1 :]
                if any(value is not None for value in row)
            )
            first_survey: str | None = None
            last_survey: str | None = None
            if "YEAR" in [item.upper() for item in headers] and "QUARTER" in [
                item.upper() for item in headers
            ]:
                year_index = [item.upper() for item in headers].index("YEAR")
                quarter_index = [item.upper() for item in headers].index("QUARTER")
                survey_ids = [
                    survey_id
                    for row in body
                    if (survey_id := _survey_id(row, year_index, quarter_index)) is not None
                ]
                if survey_ids:
                    first_survey, last_survey = survey_ids[0], survey_ids[-1]
            result.append(
                WorkbookSheet(worksheet.title, headers, body, first_survey, last_survey)
            )
    finally:
        workbook.close()
    return result


def _survey_id(row: tuple[Any, ...], year_index: int, quarter_index: int) -> str | None:
    if year_index >= len(row) or quarter_index >= len(row):
        return None
    year_value = row[year_index]
    quarter_value = row[quarter_index]
    try:
        year_float = float(year_value)
        year = int(year_float)
    except (TypeError, ValueError, OverflowError):
        return None
    if year_float != year:
        return None
    quarter_text = str(quarter_value).strip().upper()
    if isinstance(quarter_value, (int, float)) and not isinstance(quarter_value, bool):
        quarter_text = f"Q{int(quarter_value)}"
    elif quarter_text.isdigit():
        quarter_text = f"Q{quarter_text}"
    if not re.fullmatch(r"Q[1-4]", quarter_text):
        return None
    return f"{year}{quarter_text}"


def _year_quarter_indexes(sheet: WorkbookSheet) -> tuple[int, int] | None:
    normalized = [header.strip().upper() for header in sheet.headers]
    if "YEAR" not in normalized or "QUARTER" not in normalized:
        return None
    return normalized.index("YEAR"), normalized.index("QUARTER")


def _numeric_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized or normalized.upper().startswith("#"):
            return None
        value = normalized.replace(",", "")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not pd.notna(parsed):
        return None
    return parsed


def _in_ranges(day: date, ranges: list[tuple[date, date]]) -> bool:
    return any(start <= day <= end for start, end in ranges)


def _coverage_keys(store: Store) -> list[str]:
    observed = store.connection.execute(
        "SELECT DISTINCT key FROM observations WHERE scope = 'global' AND dataset = ?",
        [SPF_DATASET],
    ).fetchall()
    covered = store.connection.execute(
        "SELECT DISTINCT key FROM coverage WHERE scope = 'global' AND dataset = ?",
        [SPF_DATASET],
    ).fetchall()
    return sorted({str(row[0]) for row in observed + covered if row[0]})


def _survey_quarter_window(survey: str) -> tuple[date, date]:
    """Return the calendar-quarter window described by a YYYYQn survey id."""
    match = re.fullmatch(r"(\d{4})Q([1-4])", survey)
    if match is None:
        raise ValueError(f"invalid survey id: {survey}")
    year = int(match.group(1))
    quarter = int(match.group(2))
    first_month = 3 * (quarter - 1) + 1
    last_month = first_month + 2
    return date(year, first_month, 1), date(year, last_month, monthrange(year, last_month)[1])


def _unknown_survey_groups(
    survey_ids: set[str], wanted_start: date
) -> list[tuple[date, date, str]]:
    """Group in-scope surveys without release dates into compact quarter ranges."""
    scoped = sorted(
        (
            (_survey_quarter_window(survey)[1], survey)
            for survey in survey_ids
            if _survey_quarter_window(survey)[1] >= wanted_start
        ),
        key=lambda item: item[1],
    )
    groups: list[list[str]] = []
    previous_ordinal: int | None = None
    for _, survey in scoped:
        year = int(survey[:4])
        quarter = int(survey[-1])
        ordinal = year * 4 + quarter - 1
        if previous_ordinal is None or ordinal != previous_ordinal + 1:
            groups.append([survey])
        else:
            groups[-1].append(survey)
        previous_ordinal = ordinal

    result: list[tuple[date, date, str]] = []
    for group in groups:
        range_start = _survey_quarter_window(group[0])[0]
        range_end = _survey_quarter_window(group[-1])[1]
        if len(group) == 1:
            reason = f"no release date known for survey {group[0]}"
        else:
            reason = (
                f"no release date known for surveys {group[0]}-{group[-1]} "
                f"({len(group)} surveys)"
            )
        if len(reason) > 300:
            reason = f"{reason[:297]}..."
        result.append((range_start, range_end, reason))
    return result


def _stored_survey_ids_by_key(
    store: Store, releases_by_survey: dict[str, SurveyRelease]
) -> dict[str, set[str]]:
    """Find surveys already represented by stored forecast observations."""
    rows = store.query_observations(scope="global", dataset=SPF_DATASET)
    result: dict[str, set[str]] = {}
    for row in rows.itertuples(index=False):
        survey, _ = _survey_id_from_text(row.value_text)
        release = releases_by_survey.get(survey or "")
        if release is None or _as_utc_naive(row.available_time).date() != release.release:
            continue
        result.setdefault(str(row.key), set()).add(release.survey)
    return result


def _record_coverage(
    store: Store,
    key: str,
    start: date,
    end: date,
    status: str,
    reason: str | None,
    row_count: int,
    run_id: str,
) -> None:
    if reason is not None and len(reason) > 300:
        reason = f"{reason[:297]}..."
    store.record_coverage(
        scope="global",
        dataset=SPF_DATASET,
        key=key,
        source=SPF_SOURCE,
        range_start=start,
        range_end=end,
        status=status,
        reason=reason,
        row_count=row_count,
        run_id=run_id,
    )


def fetch_spf(
    store: Store,
    start: date,
    end: date,
    client: SPFClient,
    cache_dir: Path | str,
    *,
    retry_missing: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> SPFFetchSummary:
    """Fetch release-matched SPF forecasts for requested release-date ranges."""
    if start > end:
        raise ValueError("start must be on or before end")
    run_id = store.begin_run("fetch fed")
    summary = SPFFetchSummary()
    try:
        known_keys = _coverage_keys(store)
        variable_keys = [key for key in known_keys if not key.startswith("__")]
        ranges_by_key = {
            key: store.missing_ranges(
                "global",
                SPF_DATASET,
                key,
                start,
                end,
                retry_missing=retry_missing,
            )
            for key in variable_keys
        }
        schedule_key_ranges = (
            store.missing_ranges(
                "global",
                SPF_DATASET,
                "__release_schedule__",
                start,
                end,
                retry_missing=retry_missing,
            )
            if "__release_schedule__" in known_keys
            else []
        )
        if variable_keys:
            unknown_key_ranges: list[tuple[date, date]] = []
        elif "__release_schedule__" in known_keys:
            unknown_key_ranges = schedule_key_ranges
        else:
            unknown_key_ranges = [(start, end)]
        pending_ranges = [
            interval for ranges in ranges_by_key.values() for interval in ranges
        ] + unknown_key_ranges
        pending_ranges.sort()
        if not pending_ranges:
            summary.nothing_to_fetch = True
            store.end_run(run_id)
            return summary

        schedule_text = client.get_release_dates_text()
        releases = parse_spf_release_dates(schedule_text)
        if not releases:
            raise SPFRequestError("release-date file contains no parseable survey rows")
        summary.footnotes = extract_spf_footnotes(schedule_text)
        releases_by_survey = {release.survey: release for release in releases}
        due_releases = [
            release
            for release in releases
            if any(_in_ranges(release.release, ranges) for ranges in ranges_by_key.values())
            or (not variable_keys and _in_ranges(release.release, unknown_key_ranges))
        ]
        summary.releases_due = [release.survey for release in due_releases]

        if not due_releases:
            if not variable_keys:
                # There are no worksheet keys to attach initial no-release coverage to.
                # Record it under a schedule key so the small text file is not fetched daily.
                for range_start, range_end in unknown_key_ranges:
                    _record_coverage(
                        store,
                        "__release_schedule__",
                        range_start,
                        range_end,
                        "OK",
                        None,
                        0,
                        run_id,
                    )
            else:
                for key, ranges in ranges_by_key.items():
                    for range_start, range_end in ranges:
                        _record_coverage(
                            store, key, range_start, range_end, "OK", None, 0, run_id
                        )
            store.end_run(run_id)
            return summary

        workbook_needed = True
        if variable_keys:
            stored_surveys = _stored_survey_ids_by_key(store, releases_by_survey)
            workbook_needed = any(
                {
                    release.survey
                    for release in due_releases
                    if _in_ranges(release.release, ranges_by_key.get(key, []))
                }
                - stored_surveys.get(key, set())
                for key in variable_keys
            )
        if not workbook_needed:
            summary.keys_processed = len(variable_keys)
            for key, ranges in ranges_by_key.items():
                for range_start, range_end in ranges:
                    _record_coverage(
                        store, key, range_start, range_end, "OK", None, 0, run_id
                    )
            store.end_run(run_id)
            return summary

        cache_path = Path(cache_dir) / SPF_CACHE_FILENAME
        due_survey_ids = {release.survey for release in due_releases}
        cached_sheets: list[WorkbookSheet] | None = None
        if cache_path.is_file():
            candidate_sheets = read_workbook_layout(cache_path)
            candidate_surveys = {
                survey_id
                for sheet in candidate_sheets
                for row in sheet.rows
                if (indexes := _year_quarter_indexes(sheet)) is not None
                and (survey_id := _survey_id(row, *indexes)) is not None
            }
            if due_survey_ids <= candidate_surveys:
                cached_sheets = candidate_sheets
                summary.used_cached_workbook = True
        if cached_sheets is None:
            workbook_path = client.get_mean_level_workbook(cache_dir)
            summary.downloaded_workbook = True
            sheets = read_workbook_layout(workbook_path)
        else:
            sheets = cached_sheets
        data_sheets = [sheet for sheet in sheets if _year_quarter_indexes(sheet) is not None]
        summary.skipped_sheets = [
            sheet.name for sheet in sheets if _year_quarter_indexes(sheet) is None
        ]
        summary.keys_processed = len(data_sheets)
        workbook_surveys = {
            survey_id
            for sheet in data_sheets
            for row in sheet.rows
            if (indexes := _year_quarter_indexes(sheet)) is not None
            and (survey_id := _survey_id(row, *indexes)) is not None
        }
        fetched_at = now()
        for sheet in data_sheets:
            sheet_ranges = ranges_by_key.get(sheet.name, unknown_key_ranges or [(start, end)])
            if not sheet_ranges:
                continue
            indexes = _year_quarter_indexes(sheet)
            assert indexes is not None
            year_index, quarter_index = indexes
            rows_to_write: list[dict[str, Any]] = []
            unknown_surveys: set[str] = set()
            for values in sheet.rows:
                survey_id = _survey_id(values, year_index, quarter_index)
                if survey_id is None:
                    continue
                release = releases_by_survey.get(survey_id)
                if release is None:
                    _, quarter_end = _survey_quarter_window(survey_id)
                    if quarter_end >= start:
                        unknown_surveys.add(survey_id)
                    continue
                if not _in_ranges(release.release, sheet_ranges):
                    continue
                release_time = datetime.combine(
                    release.release, time(23, 59, 59), tzinfo=timezone.utc
                )
                survey_meta = json.dumps(
                    {"survey": survey_id, "release_flag": release.flag},
                    separators=(",", ":"),
                )
                for column_index, header in enumerate(sheet.headers):
                    if column_index in indexes or column_index >= len(values):
                        continue
                    value = _numeric_value(values[column_index])
                    if value is None:
                        continue
                    rows_to_write.append(
                        {
                            "scope": "global",
                            "dataset": SPF_DATASET,
                            "key": sheet.name,
                            "field": f"{sheet.name}:{header}",
                            "event_time": release.deadline,
                            "available_time": release_time,
                            "value_num": value,
                            "value_text": survey_meta,
                            "source": SPF_SOURCE,
                            "fetched_at": fetched_at,
                        }
                    )

            inserted = 0
            if rows_to_write:
                observation_frame = pd.DataFrame(rows_to_write, columns=OBSERVATION_COLUMNS)
                inserted = store.write_observations(observation_frame, run_id)["inserted"]
            summary.rows_written += inserted

            due_ids = {
                release.survey
                for release in due_releases
                if any(_in_ranges(release.release, [interval]) for interval in sheet_ranges)
            }
            absent_due = sorted(due_ids - workbook_surveys)
            if absent_due:
                reasons = [
                    f"release date reached but data file lacks survey {survey} "
                    "(file may not be updated yet)"
                    for survey in absent_due
                ]
                summary.errors.extend(reason for reason in reasons if reason not in summary.errors)
                for range_start, range_end in sheet_ranges:
                    _record_coverage(
                        store,
                        sheet.name,
                        range_start,
                        range_end,
                        "ERROR",
                        "; ".join(reasons),
                        inserted,
                        run_id,
                    )
            else:
                for range_start, range_end in sheet_ranges:
                    _record_coverage(
                        store,
                        sheet.name,
                        range_start,
                        range_end,
                        "OK",
                        None,
                        inserted,
                        run_id,
                    )
            for missing_start, missing_end, reason in _unknown_survey_groups(
                unknown_surveys, start
            ):
                if reason not in summary.missing:
                    summary.missing.append(reason)
                _record_coverage(
                    store,
                    sheet.name,
                    missing_start,
                    missing_end,
                    "MISSING",
                    reason,
                    0,
                    run_id,
                )

        if not data_sheets:
            reason = "workbook has no sheets with YEAR and QUARTER columns"
            summary.errors.append(reason)
            for key in variable_keys or ["__release_schedule__"]:
                key_ranges = ranges_by_key.get(key, unknown_key_ranges)
                for range_start, range_end in key_ranges:
                    _record_coverage(
                        store, key, range_start, range_end, "ERROR", reason, 0, run_id
                    )
        store.end_run(run_id)
    except SPFRequestError as error:
        reason = str(error)
        summary.errors.append(reason)
        if "variable_keys" in locals() and variable_keys:
            for key in variable_keys:
                for range_start, range_end in ranges_by_key.get(key, []):
                    _record_coverage(
                        store, key, range_start, range_end, "ERROR", reason, 0, run_id
                    )
        else:
            error_ranges = (
                unknown_key_ranges if "unknown_key_ranges" in locals() else [(start, end)]
            )
            for range_start, range_end in error_ranges:
                _record_coverage(
                    store,
                    "__release_schedule__",
                    range_start,
                    range_end,
                    "ERROR",
                    reason,
                    0,
                    run_id,
                )
        store.end_run(run_id, note=reason)
    except Exception as error:
        store.end_run(run_id, note=str(error))
        raise
    return summary


def write_layout_markdown(sheets: list[WorkbookSheet], path: Path | str) -> None:
    """Write an inspectable workbook layout report."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# SPF meanLevel.xlsx layout",
        "",
        f"Inspected: {datetime.now(timezone.utc).date().isoformat()}",
        "",
    ]
    for sheet in sheets:
        lines.extend(
            [
                f"## {sheet.name}",
                "",
                f"- Headers: {', '.join(sheet.headers) if sheet.headers else '(none)'}",
                f"- Data rows: {len(sheet.rows)}",
                f"- First (YEAR, QUARTER): {sheet.first_survey or 'N/A'}",
                f"- Last (YEAR, QUARTER): {sheet.last_survey or 'N/A'}",
                f"- Has YEAR/QUARTER: {'yes' if sheet.has_year_quarter else 'no'}",
                "",
            ]
        )
    target.write_text("\n".join(lines), encoding="utf-8")


def _as_utc_naive(value: Any) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.to_pydatetime()


def _survey_id_from_text(value_text: Any) -> tuple[str | None, str | None]:
    if not isinstance(value_text, str):
        return None, None
    try:
        decoded = json.loads(value_text)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(decoded, dict):
        return None, None
    survey = decoded.get("survey")
    flag = decoded.get("release_flag")
    return (str(survey) if survey else None, str(flag) if flag else None)


def _projected_period(event_time: Any) -> str:
    """Format annual SEP event dates by year and longer-run dates verbatim."""
    projected_day = pd.Timestamp(event_time).date()
    if projected_day.month == 1 and projected_day.day == 1:
        return str(projected_day.year)
    return projected_day.isoformat()


def _interest_rate_kind(sheet_name: str) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", " ", sheet_name.lower()).strip()
    compact = normalized.replace(" ", "")
    bill = (
        "bill" in normalized
        and ("3 month" in normalized or "3-month" in sheet_name.lower())
    ) or compact.startswith("tbill") or any(
        token in compact for token in ("3mtbill", "3monthbill")
    )
    bond = (
        "bond" in normalized
        and ("10 year" in normalized or "10-year" in sheet_name.lower())
    ) or compact.startswith("tbond") or any(
        token in compact for token in ("10ytbond", "10yearbond", "bond10y")
    )
    if bill:
        return "3-month bill rate"
    if bond:
        return "10-year bond rate"
    return None


def fed_summary_lines(
    store: Store,
    as_of: date,
    sep_series: tuple[str, ...] = SEP_SERIES,
) -> list[str]:
    """Render the SPF and SEP observations known by the end of an as-of date."""
    cutoff = datetime.combine(as_of, time.max, tzinfo=timezone.utc).replace(tzinfo=None)
    all_rows = store.query_observations(scope="global", dataset=SPF_DATASET)
    lines = [f"As of: {as_of.isoformat()}", "SPF:"]
    if all_rows.empty:
        known_spf = all_rows
    else:
        known_spf = all_rows.loc[
            all_rows["available_time"].map(_as_utc_naive) <= cutoff
        ].copy()
    if known_spf.empty:
        lines.append("  NONE KNOWN")
        latest_spf = known_spf
    else:
        latest_available = max(_as_utc_naive(value) for value in known_spf["available_time"])
        latest_spf = known_spf.loc[
            known_spf["available_time"].map(_as_utc_naive) == latest_available
        ].copy()
        survey_ids = [
            survey
            for survey, _ in (_survey_id_from_text(value) for value in latest_spf["value_text"])
            if survey
        ]
        survey = sorted(set(survey_ids))[-1] if survey_ids else "UNKNOWN"
        release_day = latest_available.date()
        flags = [
            flag
            for _, flag in (_survey_id_from_text(value) for value in latest_spf["value_text"])
            if flag
        ]
        flag_text = sorted(set(flags))[0] if flags else "none"
        lines.append(
            f"  Survey: {survey}; release: {release_day}; age: {(as_of - release_day).days} days; "
            f"release flag: {flag_text}"
        )
        rate_rows = latest_spf.loc[
            latest_spf["key"].map(_interest_rate_kind).notna()
        ]
        if rate_rows.empty:
            lines.append("  No stored 3-month bill or 10-year bond rate sheets found.")
        else:
            rate_rows = rate_rows.sort_values(["key", "field"])
            for key, group in rate_rows.groupby("key", sort=True):
                kind = _interest_rate_kind(str(key)) or str(key)
                lines.append(f"  {key} ({kind}):")
                for row in group.itertuples(index=False):
                    horizon = str(row.field).partition(":")[2] or str(row.field)
                    lines.append(f"    {horizon}: {row.value_num}")

    lines.append("SEP:")
    lines.append("  Unchanged values retain their earlier vintage release date.")
    sep_rows = store.query_observations(scope="global", dataset="fred_series")
    if sep_rows.empty:
        known_sep = sep_rows
    else:
        known_sep = sep_rows.loc[
            sep_rows["key"].isin(sep_series)
            & sep_rows["available_time"].map(_as_utc_naive).le(cutoff)
        ].copy()
    if known_sep.empty:
        lines.append("  NONE KNOWN")
    else:
        for series_id in sep_series:
            series_rows = known_sep.loc[known_sep["key"] == series_id]
            if series_rows.empty:
                continue
            series_rows = series_rows.assign(
                _available=series_rows["available_time"].map(_as_utc_naive)
            )
            if series_id.endswith("LR"):
                latest = series_rows.sort_values(["_available", "fetched_at"]).iloc[-1]
                release_day = latest["_available"].date()
                age_days = (as_of - release_day).days
                lines.append(
                    f"  {series_id} longer-run: {latest['value_num']}; "
                    f"release {release_day}; age {age_days} days"
                )
                continue

            for event_time, observation_rows in series_rows.groupby("event_time", sort=True):
                latest = observation_rows.sort_values(["_available", "fetched_at"]).iloc[-1]
                release_day = latest["_available"].date()
                age_days = (as_of - release_day).days
                lines.append(
                    f"  {series_id} {_projected_period(event_time)}: {latest['value_num']}; "
                    f"release {release_day}; age {age_days} days"
                )
    return lines


__all__ = [
    "SEP_SERIES",
    "SPF_CACHE_FILENAME",
    "SPF_DATASET",
    "SPF_DATA_PAGE_URL",
    "SPF_RELEASE_DATES_URL",
    "SPF_SOURCE",
    "SPFClient",
    "SPFFetchSummary",
    "SPFRequestError",
    "SurveyRelease",
    "WorkbookSheet",
    "discover_mean_level_url",
    "extract_spf_footnotes",
    "fed_summary_lines",
    "fetch_spf",
    "parse_spf_release_dates",
    "read_workbook_layout",
    "write_layout_markdown",
]
