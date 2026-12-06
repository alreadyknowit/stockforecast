"""SPF parsing and fetch tests use local workbooks and mocked HTTP clients."""

from __future__ import annotations

from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from openpyxl import Workbook
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.ingest.spf import (
    SPF_DATA_PAGE_URL,
    SPF_DATASET,
    SPF_RELEASE_DATES_URL,
    SPFClient,
    _interest_rate_kind,
    discover_mean_level_url,
    fed_summary_lines,
    fetch_spf,
    parse_spf_release_dates,
    read_workbook_layout,
)
from stockforecast.store import OBSERVATION_COLUMNS, Store

runner = CliRunner()


def test_interest_rate_sheet_name_detection_uses_data_key_tokens() -> None:
    assert _interest_rate_kind("TBILL") == "3-month bill rate"
    assert _interest_rate_kind("TBOND") == "10-year bond rate"
    assert _interest_rate_kind("BAABOND") is None


def test_unknown_out_of_scope_surveys_do_not_create_missing_coverage(
    temporary_store: Store, tmp_path: Path
) -> None:
    workbook = make_workbook(
        surveys=[
            (1968, "Q4", 1.0, 1.1),
            (1989, "Q4", 1.2, 1.3),
            (2025, "Q2", 2.3, None),
        ],
        second_sheet=False,
    )

    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        FakeSPFClient(workbook_bytes=workbook),  # type: ignore[arg-type]
        tmp_path / "cache",
    )

    assert summary.missing == []
    stored = temporary_store.query_observations(dataset=SPF_DATASET)
    assert len(stored) == 1
    assert stored["value_text"].str.contains("2025Q2").all()
    assert temporary_store.coverage_report(dataset=SPF_DATASET)["status"].tolist() == ["OK"]

SCHEDULE = """Survey\tTrue Deadline Date   News Release Date
Q1 2025\t1/30/25  2/14/25
    Q2\t4/30/25\t5/16/25**
Q3 2025   7/31/25\t8/15/25*
    Q4  10/30/25   11/14/25 ***
Q1 2026\t3/2/26\t3/6/26 **
* Preliminary note
** Delayed release
*** Other note
"""


class FakeSPFClient:
    def __init__(self, schedule: str = SCHEDULE, workbook_bytes: bytes | None = None):
        self.schedule = schedule
        self.workbook_bytes = workbook_bytes
        self.schedule_calls = 0
        self.workbook_calls = 0

    def get_release_dates_text(self) -> str:
        self.schedule_calls += 1
        return self.schedule

    def get_mean_level_workbook(self, cache_dir: Path | str) -> Path:
        self.workbook_calls += 1
        if self.workbook_bytes is None:
            raise AssertionError("workbook download was not expected")
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "meanLevel.xlsx"
        target.write_bytes(self.workbook_bytes)
        return target


def make_workbook(
    *,
    surveys: list[tuple[Any, ...]] | None = None,
    second_sheet: bool = True,
    notes: bool = True,
) -> bytes:
    workbook = Workbook()
    first = workbook.active
    first.title = "3-Month Bill Rate"
    first.append(["YEAR", "QUARTER", "Horizon 1", "Horizon 2"])
    for row in surveys or [(2025, "Q2", 2.3, None), (2025, "Q3", "#N/A", 2.6)]:
        first.append(list(row))
    if second_sheet:
        second = workbook.create_sheet("10-Year Bond Rate")
        second.append(["YEAR", "QUARTER", "1 quarter", "2 quarters"])
        for row in surveys or [(2025, "Q2", 4.4, 4.5), (2025, "Q3", 4.3, None)]:
            second.append(list(row))
    if notes:
        extra = workbook.create_sheet("Notes")
        extra.append(["Description", "Details"])
        extra.append(["Units", "Percent"])
    output = BytesIO()
    workbook.save(output)
    workbook.close()
    return output.getvalue()


@pytest.fixture
def temporary_store(tmp_path: Path):
    with Store(tmp_path / "data") as store:
        yield store


def test_release_schedule_parser_handles_years_whitespace_and_flags() -> None:
    releases = parse_spf_release_dates(SCHEDULE)

    assert [(item.year, item.quarter) for item in releases] == [
        (2025, "Q1"),
        (2025, "Q2"),
        (2025, "Q3"),
        (2025, "Q4"),
        (2026, "Q1"),
    ]
    assert releases[0].deadline == date(2025, 1, 30)
    assert releases[1].release == date(2025, 5, 16)
    assert releases[1].flag == "**"
    assert releases[2].flag == "*"
    assert releases[3].flag == "***"
    assert releases[4].deadline == date(2026, 3, 2)
    assert releases[4].release == date(2026, 3, 6)
    assert releases[4].flag == "**"
    old_year = parse_spf_release_dates("Q1 1990 1/3/90 2/2/90\n")
    assert old_year[0].deadline == date(1990, 1, 3)
    real_table_order = parse_spf_release_dates("1990 Q1 1/3/90 2/2/90\n")
    assert real_table_order[0].year == 1990
    assert real_table_order[0].release == date(1990, 2, 2)


def test_mean_level_link_discovery_resolves_hashed_href_and_missing_link() -> None:
    html = (
        '<a href="/-/media/FRBP/Assets/meanLevel.xlsx?la=en&amp;hash=abc123">'
        "Download data</a>"
    )
    found = discover_mean_level_url(html, SPF_DATA_PAGE_URL)
    assert found is not None
    assert found.startswith("https://www.philadelphiafed.org/")
    assert "meanLevel.xlsx?la=en&hash=abc123" in found
    assert discover_mean_level_url("<html>No workbook link</html>") is None


def test_workbook_layout_discovers_sheets_headers_and_survey_extent(tmp_path: Path) -> None:
    client = FakeSPFClient(workbook_bytes=make_workbook())
    workbook_path = client.get_mean_level_workbook(tmp_path / "cache")

    layout = read_workbook_layout(workbook_path)
    assert [sheet.name for sheet in layout] == ["3-Month Bill Rate", "10-Year Bond Rate", "Notes"]
    assert layout[0].headers == ("YEAR", "QUARTER", "Horizon 1", "Horizon 2")
    assert layout[0].first_survey == "2025Q2"
    assert layout[0].last_survey == "2025Q3"
    assert not layout[2].has_year_quarter


def test_fetch_workbook_stores_only_numeric_forecasts_with_point_in_time_dates(
    temporary_store: Store, tmp_path: Path
) -> None:
    client = FakeSPFClient(workbook_bytes=make_workbook())
    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 8, 31),
        client,  # type: ignore[arg-type]
        tmp_path / "cache",
        now=lambda: datetime(2025, 9, 1, tzinfo=timezone.utc),
    )

    saved = temporary_store.query_observations(dataset=SPF_DATASET)
    assert summary.rows_written == 5
    assert summary.skipped_sheets == ["Notes"]
    assert client.workbook_calls == 1
    assert len(saved) == 5
    q2 = saved.loc[saved["value_text"].str.contains("2025Q2")].iloc[0]
    assert q2["field"] == "3-Month Bill Rate:Horizon 1"
    assert q2["value_num"] == 2.3
    assert q2["event_time"].date() == date(2025, 4, 30)
    assert q2["available_time"] == datetime(2025, 5, 16, 23, 59, 59)
    assert '"release_flag":"**"' in q2["value_text"]
    assert not (saved["value_text"].str.contains("#N/A")).any()
    horizons = saved["field"].str.partition(":")[2]
    assert horizons.isin(["Horizon 2", "2 quarters"]).sum() == 2


def test_unmatched_survey_is_not_stored_and_records_missing_reason(
    temporary_store: Store, tmp_path: Path
) -> None:
    schedule = SCHEDULE.replace(
        "    Q4  10/30/25   11/14/25 ***\n", "    Q4\n"
    ).replace("Q3 2025   7/31/25\t8/15/25*\n", "Q3 2025\n")
    workbook = make_workbook(
        surveys=[
            (2025, "Q2", 2.3, None),
            (2025, "Q3", "#N/A", 2.6),
            (2025, "Q4", 2.7, 2.8),
        ],
        second_sheet=False,
    )
    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 8, 31),
        FakeSPFClient(schedule=schedule, workbook_bytes=workbook),  # type: ignore[arg-type]
        tmp_path / "cache",
    )

    saved = temporary_store.query_observations(dataset=SPF_DATASET)
    assert len(saved) == 1
    assert "2025Q3" not in saved["value_text"].to_string()
    assert "2025Q4" not in saved["value_text"].to_string()
    reason = "no release date known for surveys 2025Q3-2025Q4 (2 surveys)"
    assert summary.missing == [reason]
    coverage = temporary_store.coverage_report(dataset=SPF_DATASET, key="3-Month Bill Rate")
    missing = coverage.loc[coverage["status"] == "MISSING"].iloc[0]
    assert missing["reasons"] == reason
    assert missing["range_start"] == date(2025, 7, 1)
    assert missing["range_end"] == date(2025, 12, 31)
    assert len(reason) <= 300


def test_no_survey_due_records_ok_zero_rows_without_workbook_download(
    temporary_store: Store, tmp_path: Path
) -> None:
    run_id = temporary_store.begin_run("seed SPF key")
    temporary_store.record_coverage(
        "global",
        SPF_DATASET,
        "3-Month Bill Rate",
        "philly_fed_spf",
        date(2025, 1, 1),
        date(2025, 1, 2),
        "OK",
        None,
        1,
        run_id,
    )
    temporary_store.end_run(run_id)
    client = FakeSPFClient(workbook_bytes=None)

    summary = fetch_spf(
        temporary_store,
        date(2025, 4, 1),
        date(2025, 4, 30),
        client,  # type: ignore[arg-type]
        tmp_path / "cache",
    )

    assert client.schedule_calls == 1
    assert client.workbook_calls == 0
    assert summary.rows_written == 0
    coverage = temporary_store.coverage_report(
        dataset=SPF_DATASET, key="3-Month Bill Rate", status="OK"
    )
    assert ((coverage["range_start"] == date(2025, 4, 1)) & (coverage["row_count"] == 0)).any()


def test_known_release_observations_avoid_redundant_workbook_download(
    temporary_store: Store, tmp_path: Path
) -> None:
    _write_observation(
        temporary_store,
        dataset=SPF_DATASET,
        key="TBILL",
        field="TBILL:TBILL1",
        event_time=date(2025, 5, 13),
        available_time=datetime(2025, 5, 16, 23, 59, 59),
        value=4.0,
        value_text='{"survey":"2025Q2","release_flag":"**"}',
    )
    client = FakeSPFClient(workbook_bytes=None)

    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,  # type: ignore[arg-type]
        tmp_path / "cache",
    )

    assert client.schedule_calls == 1
    assert client.workbook_calls == 0
    assert summary.downloaded_workbook is False
    assert summary.rows_written == 0
    assert temporary_store.coverage_report(dataset=SPF_DATASET, status="OK").shape[0] == 1


def test_cached_workbook_with_due_surveys_avoids_network_download(
    temporary_store: Store, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "meanLevel.xlsx").write_bytes(
        make_workbook(surveys=[(2025, "Q2", 2.3, 2.4)])
    )
    client = FakeSPFClient(workbook_bytes=None)

    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,  # type: ignore[arg-type]
        cache_dir,
    )

    assert client.workbook_calls == 0
    assert summary.used_cached_workbook is True
    assert summary.downloaded_workbook is False
    assert summary.rows_written == 4


def test_due_survey_missing_from_workbook_is_error_and_retried(
    temporary_store: Store, tmp_path: Path
) -> None:
    workbook = make_workbook(surveys=[(2025, "Q3", 2.5, 2.6)], second_sheet=False)
    client = FakeSPFClient(workbook_bytes=workbook)
    first = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,  # type: ignore[arg-type]
        tmp_path / "cache",
    )
    second = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,  # type: ignore[arg-type]
        tmp_path / "cache",
    )

    reason = (
        "release date reached but data file lacks survey 2025Q2 (file may not be updated yet)"
    )
    assert reason in first.errors
    assert reason in second.errors
    assert client.schedule_calls == 2
    assert client.workbook_calls == 2
    report = temporary_store.coverage_report(
        dataset=SPF_DATASET, key="3-Month Bill Rate", status="ERROR"
    )
    assert reason in report.loc[0, "reasons"]


def test_missing_workbook_link_records_coverage_error(
    temporary_store: Store, tmp_path: Path
) -> None:
    class Response:
        def __init__(self, *, text: str = "", content: bytes = b""):
            self.status_code = 200
            self.text = text
            self.content = content

    class Session:
        def __init__(self):
            self.calls: list[str] = []

        def get(self, url: str, **kwargs: Any):
            self.calls.append(url)
            assert kwargs["headers"]["User-Agent"] == "stockforecast analyst@example.com"
            if url == SPF_RELEASE_DATES_URL:
                return Response(text=SCHEDULE)
            return Response(text="<html>no spreadsheet</html>")

    session = Session()
    client = SPFClient("analyst@example.com", session=session)
    result = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,
        tmp_path / "cache",
    )

    assert result.errors == ["data file link not found on page"]
    assert SPF_DATA_PAGE_URL in session.calls
    coverage = temporary_store.coverage_report(dataset=SPF_DATASET, key="__release_schedule__")
    assert coverage.loc[0, "status"] == "ERROR"
    assert coverage.loc[0, "reasons"] == "data file link not found on page"


def test_http_403_is_recorded_as_error_without_browser_user_agent(
    temporary_store: Store, tmp_path: Path
) -> None:
    class Response:
        def __init__(self, status_code: int, *, text: str = ""):
            self.status_code = status_code
            self.text = text

    class Session:
        def __init__(self):
            self.user_agents: list[str] = []

        def get(self, url: str, **kwargs: Any):
            self.user_agents.append(kwargs["headers"]["User-Agent"])
            if url == SPF_RELEASE_DATES_URL:
                return Response(200, text=SCHEDULE)
            return Response(403)

    session = Session()
    client = SPFClient("analyst@example.com", session=session)
    summary = fetch_spf(
        temporary_store,
        date(2025, 5, 1),
        date(2025, 5, 31),
        client,
        tmp_path / "cache",
    )

    assert summary.errors == [f"HTTP 403 for {SPF_DATA_PAGE_URL}"]
    assert session.user_agents == ["stockforecast analyst@example.com"] * 2
    coverage = temporary_store.coverage_report(
        dataset=SPF_DATASET, key="__release_schedule__", status="ERROR"
    )
    assert coverage.loc[0, "reasons"] == f"HTTP 403 for {SPF_DATA_PAGE_URL}"


@pytest.mark.parametrize("dry_run", [False, True])
def test_missing_sec_email_stops_before_client_or_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dry_run: bool
) -> None:
    settings = SimpleNamespace(
        settings=SimpleNamespace(
            warmup_weeks=1,
            window_weeks=1,
            macro_history_days_before_grid=30,
            data_dir=tmp_path / "data",
        ),
        secrets={"SEC_USER_AGENT_EMAIL": None},
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(
        cli,
        "SPFClient",
        lambda *args, **kwargs: pytest.fail("SPF client must not be created"),
    )
    args = ["fetch", "fed"] + (["--dry-run"] if dry_run else [])

    result = runner.invoke(cli.app, args)
    assert result.exit_code != 0
    assert "SEC_USER_AGENT_EMAIL is missing" in result.output
    assert not (tmp_path / "data" / "store.duckdb").exists()


def _write_observation(
    store: Store,
    *,
    dataset: str,
    key: str,
    field: str,
    event_time: date,
    available_time: datetime,
    value: float,
    value_text: str | None,
) -> None:
    row = {
        "scope": "global",
        "dataset": dataset,
        "key": key,
        "field": field,
        "event_time": event_time,
        "available_time": available_time,
        "value_num": value,
        "value_text": value_text,
        "source": "philly_fed_spf" if dataset == SPF_DATASET else "fred",
        "fetched_at": available_time,
    }
    run_id = store.begin_run("seed as-of summary")
    store.write_observations(pd.DataFrame([row], columns=OBSERVATION_COLUMNS), run_id)
    store.end_run(run_id)


def test_fed_summary_respects_as_of_and_reports_none_before_first(
    temporary_store: Store,
) -> None:
    _write_observation(
        temporary_store,
        dataset=SPF_DATASET,
        key="3-Month Bill Rate",
        field="3-Month Bill Rate:4 quarters",
        event_time=date(2025, 4, 30),
        available_time=datetime(2025, 5, 16, 23, 59, 59),
        value=4.2,
        value_text='{"survey":"2025Q2","release_flag":"**"}',
    )
    _write_observation(
        temporary_store,
        dataset=SPF_DATASET,
        key="3-Month Bill Rate",
        field="3-Month Bill Rate:4 quarters",
        event_time=date(2025, 7, 31),
        available_time=datetime(2025, 8, 15, 23, 59, 59),
        value=4.0,
        value_text='{"survey":"2025Q3","release_flag":null}',
    )
    _write_observation(
        temporary_store,
        dataset="fred_series",
        key="FEDTARMD",
        field="FEDTARMD",
        event_time=date(2026, 1, 1),
        available_time=datetime(2025, 6, 18, 23, 59, 59),
        value=3.5,
        value_text='{"realtime_end":"9999-12-31"}',
    )

    lines = fed_summary_lines(temporary_store, date(2025, 6, 30))
    output = "\n".join(lines)
    assert "Survey: 2025Q2" in output
    assert "release: 2025-05-16; age: 45 days" in output
    assert "release flag: **" in output
    assert "4 quarters: 4.2" in output
    assert "FEDTARMD 2026: 3.5; release 2025-06-18; age 12 days" in output
    assert "Unchanged values retain their earlier vintage release date." in output

    before_first = "\n".join(fed_summary_lines(temporary_store, date(2025, 5, 15)))
    assert "SPF:\n  NONE KNOWN" in before_first
    assert "  NONE KNOWN" in before_first.split("SEP:\n", maxsplit=1)[1]


def test_sep_summary_uses_latest_vintage_per_projected_year(
    temporary_store: Store,
) -> None:
    for year, value in ((2025, 3.9), (2026, 3.4), (2027, 3.1)):
        _write_observation(
            temporary_store,
            dataset="fred_series",
            key="FEDTARMD",
            field="FEDTARMD",
            event_time=date(year, 1, 1),
            available_time=datetime(2025, 3, 19, 23, 59, 59),
            value=value,
            value_text='{"realtime_end":"9999-12-31"}',
        )
    for year, value in ((2026, 3.6), (2027, 3.4)):
        _write_observation(
            temporary_store,
            dataset="fred_series",
            key="FEDTARMD",
            field="FEDTARMD",
            event_time=date(year, 1, 1),
            available_time=datetime(2025, 6, 18, 23, 59, 59),
            value=value,
            value_text='{"realtime_end":"9999-12-31"}',
        )
    for event_day, release_day, value in (
        (date(2025, 3, 19), date(2025, 3, 19), 3.0),
        (date(2025, 6, 18), date(2025, 6, 18), 3.1),
    ):
        _write_observation(
            temporary_store,
            dataset="fred_series",
            key="FEDTARMDLR",
            field="FEDTARMDLR",
            event_time=event_day,
            available_time=datetime.combine(release_day, datetime.min.time()).replace(
                hour=23, minute=59, second=59
            ),
            value=value,
            value_text='{"realtime_end":"9999-12-31"}',
        )

    after_june = "\n".join(fed_summary_lines(temporary_store, date(2025, 6, 30)))
    assert "FEDTARMD 2025: 3.9; release 2025-03-19; age 103 days" in after_june
    assert "FEDTARMD 2026: 3.6; release 2025-06-18; age 12 days" in after_june
    assert "FEDTARMD 2027: 3.4; release 2025-06-18; age 12 days" in after_june
    assert "FEDTARMDLR longer-run: 3.1; release 2025-06-18; age 12 days" in after_june

    between = "\n".join(fed_summary_lines(temporary_store, date(2025, 4, 15)))
    assert "FEDTARMD 2025: 3.9; release 2025-03-19; age 27 days" in between
    assert "FEDTARMD 2026: 3.4; release 2025-03-19; age 27 days" in between
    assert "FEDTARMD 2027: 3.1; release 2025-03-19; age 27 days" in between
    assert "FEDTARMDLR longer-run: 3.0; release 2025-03-19; age 27 days" in between

    before_march = "\n".join(fed_summary_lines(temporary_store, date(2025, 3, 18)))
    sep_part = before_march.split("SEP:\n", maxsplit=1)[1]
    assert "NONE KNOWN" in sep_part
    assert "FEDTARMD 2025:" not in sep_part


@pytest.mark.live
def test_live_spf_inspect_has_a_year_quarter_sheet() -> None:
    config = cli.load_settings()
    email_secret = config.secrets.get("SEC_USER_AGENT_EMAIL")
    if not email_secret or not email_secret.get_secret_value().strip():
        pytest.skip("SEC_USER_AGENT_EMAIL is missing; set it in .env to run SPF live inspection")

    result = runner.invoke(cli.app, ["spf", "inspect"])
    assert result.exit_code == 0, result.output
    workbook_path = Path(config.settings.data_dir) / "cache" / "meanLevel.xlsx"
    layout = read_workbook_layout(workbook_path)
    assert any(sheet.has_year_quarter for sheet in layout)
