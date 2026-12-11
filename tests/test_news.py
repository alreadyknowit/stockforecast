"""Finnhub company-news ingestion and inspection tests use fixture clients by default."""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.ingest.news import (
    EMPTY_WINDOW_REASON,
    NEWS_DATASET,
    FinnhubClient,
    FinnhubRequestError,
    article_observations,
    fetch_news,
    mark_truncated_news_days,
    monthly_article_counts,
    truncated_reason,
)
from stockforecast.store import Store

runner = CliRunner()
UTC = timezone.utc


def article(article_id: int, headline: str = "Example headline", when: datetime | None = None):
    timestamp = when or datetime(2025, 2, 3, 12, 30, tzinfo=UTC)
    return {
        "category": "company",
        "datetime": int(timestamp.timestamp()),
        "headline": headline,
        "id": article_id,
        "image": "must not be stored",
        "related": "AAPL",
        "source": "Example Source",
        "summary": "must not be stored",
        "url": f"https://example.test/{article_id}",
    }


class FixtureNewsClient:
    def __init__(self, response=None):
        self.response = response if response is not None else []
        self.calls: list[tuple[str, date, date]] = []

    def get_company_news(self, ticker, start, end):
        self.calls.append((ticker, start, end))
        if isinstance(self.response, Exception):
            raise self.response
        if callable(self.response):
            return self.response(ticker, start, end)
        return self.response


@pytest.fixture
def temporary_store(tmp_path: Path):
    with Store(tmp_path / "data") as store:
        yield store


def test_article_mapping_keeps_point_in_time_fields_and_excludes_body_text() -> None:
    published = datetime(2025, 2, 3, 12, 30, tzinfo=UTC)
    rows, skipped = article_observations(
        "AAPL", [article(17, when=published)], datetime(2025, 2, 4, tzinfo=UTC)
    )

    assert skipped == 0
    assert rows[0]["scope"] == "ticker"
    assert rows[0]["dataset"] == NEWS_DATASET
    assert rows[0]["key"] == "AAPL"
    assert rows[0]["field"] == "headline:17"
    assert rows[0]["event_time"] == date(2025, 2, 3)
    assert rows[0]["available_time"] == published
    assert rows[0]["value_num"] == 1
    assert rows[0]["source"] == "finnhub"
    value = json.loads(rows[0]["value_text"])
    assert value == {
        "headline": "Example headline",
        "source": "Example Source",
        "url": "https://example.test/17",
        "related": "AAPL",
        "category": "company",
        "id": 17,
    }
    assert "summary" not in rows[0]["value_text"]
    assert "image" not in rows[0]["value_text"]


def test_same_timestamp_articles_with_distinct_ids_are_both_stored(temporary_store: Store) -> None:
    fake = FixtureNewsClient([article(17), article(18, "Another headline")])
    summaries = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        fake,
        window_days=14,
    )

    rows = temporary_store.query_observations(dataset=NEWS_DATASET, key="AAPL")
    assert len(rows) == 2
    assert set(rows["field"]) == {"headline:17", "headline:18"}
    assert summaries[0].articles_written == 2


def test_overlapping_responses_are_idempotent_and_headline_change_is_a_conflict(
    temporary_store: Store, capsys
) -> None:
    response_index = 0

    def response(_ticker, _start, _end):
        nonlocal response_index
        response_index += 1
        headline = "Changed headline" if response_index < 3 else "Original headline"
        return [article(17, headline)]

    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 5),
        FixtureNewsClient(response),
        window_days=1,
    )[0]

    assert temporary_store.query_observations(dataset=NEWS_DATASET, key="AAPL").shape[0] == 1
    assert summary.articles_written == 1
    assert summary.key_conflicts == 1
    assert "different value" in capsys.readouterr().out.lower()


def test_second_successful_fetch_skips_covered_windows(temporary_store: Store) -> None:
    fake = FixtureNewsClient([article(17)])
    args = (temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake)

    first = fetch_news(*args)[0]
    second = fetch_news(*args)[0]

    assert first.articles_written == 1
    assert second.nothing_to_fetch
    assert len(fake.calls) == 1


def test_windows_older_than_history_limit_are_missing_without_a_request(
    temporary_store: Store,
) -> None:
    fake = FixtureNewsClient([article(17, when=datetime(2025, 3, 3, 12, tzinfo=UTC))])
    today = date(2025, 3, 10)

    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 1, 1),
        date(2025, 3, 3),
        fake,
        window_days=14,
        max_history_days=30,
        today=today,
    )[0]

    # Only windows ending within 30 days of today are requested.
    assert fake.calls and all((today - end).days <= 30 for _, _, end in fake.calls)
    rows = temporary_store.connection.execute(
        "SELECT range_start, range_end, status, reason FROM coverage "
        "WHERE dataset = ? AND reason LIKE 'older than%' ORDER BY range_start",
        [NEWS_DATASET],
    ).fetchall()
    assert rows and all(status == "MISSING" for _, _, status, _ in rows)
    assert all((today - end).days > 30 for _, end, _, _ in rows)
    assert rows[0][3] == "older than provider free history (news_max_history_days=30)"
    assert summary.windows_missing >= len(rows)
    assert rows[0][0] == date(2025, 1, 1)


def test_history_limit_leaves_existing_ledger_rows_untouched(temporary_store: Store) -> None:
    fake = FixtureNewsClient([article(17)])
    fetch_news(temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake)
    before = temporary_store.connection.execute(
        "SELECT status, reason FROM coverage WHERE dataset = ?", [NEWS_DATASET]
    ).fetchall()

    again = fetch_news(
        temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake,
        max_history_days=1, today=date(2026, 1, 1),
    )[0]

    after = temporary_store.connection.execute(
        "SELECT status, reason FROM coverage WHERE dataset = ?", [NEWS_DATASET]
    ).fetchall()
    assert again.nothing_to_fetch
    assert before == after == [("OK", None)]
    assert len(fake.calls) == 1


def test_fetch_news_reports_progress_once_per_ticker(temporary_store: Store) -> None:
    fake = FixtureNewsClient(lambda ticker, start, end: [article(len(fake.calls))])
    seen: list[tuple[str, int]] = []

    fetch_news(
        temporary_store, ["AAPL", "MSFT"], date(2025, 2, 1), date(2025, 2, 28), fake,
        window_days=7, progress=lambda name, count: seen.append((name, count)),
    )

    assert [name for name, _ in seen] == ["AAPL", "MSFT"]
    assert all(count >= 1 for _, count in seen)


def test_items_missing_required_fields_are_skipped_and_counted(temporary_store: Store) -> None:
    malformed = [
        {"headline": "No id", "datetime": 1738585800},
        {"id": 2, "datetime": 1738585800},
        {"id": 3, "headline": "No datetime"},
    ]
    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        FixtureNewsClient(malformed),
    )[0]

    assert summary.skipped_items == 3
    assert summary.articles_written == 0
    assert temporary_store.query_observations(dataset=NEWS_DATASET).empty
    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert coverage.loc[0, "status"] == "OK"


def test_large_windows_split_recursively_until_responses_are_small(temporary_store: Store) -> None:
    def response(_ticker, start, end):
        if (end - start).days >= 2:
            return [
                {"id": index, "headline": "Large response", "datetime": 1738585800}
                for index in range(200)
            ]
        return []

    fake = FixtureNewsClient(response)
    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 1),
        date(2025, 2, 5),
        fake,
        window_days=5,
    )[0]

    assert len(fake.calls) == 5
    assert max((end - start).days for _, start, end in fake.calls) == 4
    assert sorted((end - start).days for _, start, end in fake.calls[1:]) == [0, 1, 1, 2]
    assert summary.windows_missing == 3
    assert summary.windows_fetched == 5


def test_one_day_large_response_is_kept_and_warned(temporary_store: Store) -> None:
    fake = FixtureNewsClient([article(index) for index in range(200)])
    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        fake,
    )[0]

    assert summary.articles_written == 200
    assert summary.warnings and "one-day window" in summary.warnings[0]
    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert coverage.loc[0, "status"] == "OK"


def test_one_day_window_at_the_cap_is_stored_and_recorded_truncated(
    temporary_store: Store,
) -> None:
    fake = FixtureNewsClient([article(index) for index in range(250)])
    summary = fetch_news(
        temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake,
        per_request_cap=250,
    )[0]
    assert summary.articles_written == 250
    assert summary.windows_truncated == 1
    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert list(coverage["status"]) == ["TRUNCATED"]
    assert coverage.loc[0, "reasons"] == (
        "provider returned 250 items, the per-request maximum; the day is incomplete"
    )
    # A TRUNCATED day is not refetched (the cap would repeat), even with retry_missing.
    again = fetch_news(
        temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake,
        retry_missing=True, per_request_cap=250,
    )[0]
    assert again.nothing_to_fetch and len(fake.calls) == 1


def test_mark_truncated_only_adds_ledger_rows_for_days_at_the_cap(
    temporary_store: Store,
) -> None:
    for day, count in ((date(2025, 2, 3), 250), (date(2025, 2, 4), 249)):
        fetch_news(
            temporary_store, ["AAPL"], day, day,
            FixtureNewsClient([article(day.day * 1000 + i) for i in range(count)]),
            per_request_cap=10_000,
        )
    observations = len(temporary_store.query_observations(dataset=NEWS_DATASET))
    dry = mark_truncated_news_days(temporary_store, 250, apply=False)
    assert (dry.max_count, dry.max_frequency, dry.candidates, dry.added) == (250, 1, 1, 1)
    assert temporary_store.coverage_report(dataset=NEWS_DATASET, status="TRUNCATED").empty
    first = mark_truncated_news_days(temporary_store, 250, apply=True)
    second = mark_truncated_news_days(temporary_store, 250, apply=True)
    assert (first.added, second.added, second.already) == (1, 0, 1)
    truncated = temporary_store.coverage_report(dataset=NEWS_DATASET, status="TRUNCATED")
    assert list(truncated["range_start"]) == [date(2025, 2, 3)]
    assert truncated.loc[0, "reasons"] == truncated_reason(250)
    assert len(temporary_store.query_observations(dataset=NEWS_DATASET)) == observations


def test_empty_window_is_missing_and_only_retried_when_requested(temporary_store: Store) -> None:
    fake = FixtureNewsClient([])
    args = (temporary_store, ["AAPL"], date(2025, 2, 3), date(2025, 2, 3), fake)

    first = fetch_news(*args)[0]
    second = fetch_news(*args)[0]
    third = fetch_news(*args, retry_missing=True)[0]

    assert first.windows_missing == 1
    assert second.nothing_to_fetch
    assert third.windows_missing == 1
    assert len(fake.calls) == 2
    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert set(coverage["status"]) == {"MISSING"}
    assert coverage.loc[0, "reasons"] == EMPTY_WINDOW_REASON


def test_error_windows_are_retried_on_the_next_run(temporary_store: Store) -> None:
    fake = FixtureNewsClient(FinnhubRequestError("HTTP 500 after retries", 500))
    first = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        fake,
    )[0]
    fake.response = []
    second = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        fake,
    )[0]
    third = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 3),
        date(2025, 2, 3),
        fake,
    )[0]

    assert first.windows_error == 1
    assert second.windows_missing == 1
    assert third.nothing_to_fetch
    assert len(fake.calls) == 2


def test_finnhub_error_captures_response_body_without_api_key() -> None:
    class Response:
        status_code = 401
        text = "invalid token: test-secret"

    class Session:
        def get(self, *_args, **_kwargs):
            return Response()

    client = FinnhubClient("test-secret", session=Session())
    with pytest.raises(FinnhubRequestError) as raised:
        client.get_company_news("AAPL", date(2025, 10, 1), date(2025, 10, 14))
    assert raised.value.status_code == 401
    assert raised.value.response_body == "invalid token: [REDACTED]"


def test_old_history_401_is_missing_but_recent_401_remains_error(
    temporary_store: Store,
) -> None:
    rows, _ = article_observations(
        "AAPL",
        [article(999, when=datetime(2025, 12, 11, 12, tzinfo=UTC))],
        datetime(2025, 12, 12, tzinfo=UTC),
    )
    temporary_store.write_observations(pd.DataFrame(rows), "seed-history")
    fake = FixtureNewsClient(
        FinnhubRequestError("HTTP 401", 401, response_body='{"error":"history unavailable"}')
    )

    old = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 10, 1),
        date(2025, 10, 14),
        fake,
        window_days=14,
    )[0]
    recent = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2026, 1, 1),
        date(2026, 1, 14),
        fake,
        window_days=14,
    )[0]

    coverage = temporary_store.connection.execute(
        "SELECT range_start, status, reason FROM coverage "
        "WHERE dataset = ? AND key = 'AAPL' ORDER BY fetched_at",
        [NEWS_DATASET],
    ).fetchall()
    assert old.windows_missing == 1 and old.windows_error == 0
    assert recent.windows_error == 1 and recent.windows_missing == 0
    assert coverage[-2] == (
        date(2025, 10, 1),
        "MISSING",
        "provider free plan serves no history before 2025-12-11 "
        '(HTTP 401: {"error":"history unavailable"})',
    )
    assert coverage[-1][1:] == ("ERROR", "HTTP 401")


def test_empty_old_history_response_records_provider_boundary(temporary_store: Store) -> None:
    rows, _ = article_observations(
        "AAPL",
        [article(1000, when=datetime(2025, 12, 11, 12, tzinfo=UTC))],
        datetime(2025, 12, 12, tzinfo=UTC),
    )
    temporary_store.write_observations(pd.DataFrame(rows), "seed-history")
    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 10, 1),
        date(2025, 10, 14),
        FixtureNewsClient([]),
        window_days=14,
    )[0]
    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert summary.windows_missing == 1
    assert coverage.loc[0, "status"] == "MISSING"
    assert coverage.loc[0, "reasons"] == (
        "provider free plan serves no history before 2025-12-11 (HTTP 200: [])"
    )


def test_existing_empty_old_windows_get_specific_reason_without_network_retry(
    temporary_store: Store,
) -> None:
    rows, _ = article_observations(
        "AAPL",
        [article(1001, when=datetime(2025, 12, 11, 12, tzinfo=UTC))],
        datetime(2025, 12, 12, tzinfo=UTC),
    )
    temporary_store.write_observations(pd.DataFrame(rows), "seed-history")
    old_run = temporary_store.begin_run("legacy empty window")
    temporary_store.record_coverage(
        "ticker",
        NEWS_DATASET,
        "AAPL",
        "finnhub",
        date(2025, 10, 1),
        date(2025, 10, 14),
        "MISSING",
        EMPTY_WINDOW_REASON,
        0,
        old_run,
    )
    temporary_store.end_run(old_run)
    client = FixtureNewsClient([])

    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 10, 1),
        date(2025, 10, 14),
        client,
        window_days=14,
    )[0]
    reasons = temporary_store.connection.execute(
        "SELECT reason FROM coverage WHERE dataset = ? AND key='AAPL' "
        "AND range_start = ? ORDER BY fetched_at",
        [NEWS_DATASET, date(2025, 10, 1)],
    ).fetchall()
    assert summary.nothing_to_fetch
    assert client.calls == []
    assert ("provider free plan serves no history before 2025-12-11 (HTTP 200: [])",) in reasons


def test_newer_missing_coverage_supersedes_an_older_error_for_that_date(
    temporary_store: Store,
) -> None:
    from stockforecast.ingest.news import missing_news_windows

    old_run = temporary_store.begin_run("old news error")
    temporary_store.record_coverage(
        "ticker",
        NEWS_DATASET,
        "AAPL",
        "finnhub",
        date(2025, 2, 1),
        date(2025, 2, 2),
        "ERROR",
        "HTTP 500",
        0,
        old_run,
    )
    temporary_store.end_run(old_run)
    new_run = temporary_store.begin_run("new empty news result")
    temporary_store.record_coverage(
        "ticker",
        NEWS_DATASET,
        "AAPL",
        "finnhub",
        date(2025, 2, 1),
        date(2025, 2, 1),
        "MISSING",
        EMPTY_WINDOW_REASON,
        0,
        new_run,
    )
    temporary_store.end_run(new_run)

    assert missing_news_windows(temporary_store, "AAPL", date(2025, 2, 1), date(2025, 2, 2), 2) == [
        (date(2025, 2, 2), date(2025, 2, 2))
    ]


def test_two_429_responses_stop_run_and_mark_all_unfinished_windows(
    temporary_store: Store,
) -> None:
    class Response:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            return []

    class Session:
        def __init__(self):
            self.statuses = [429, 429]
            self.calls = 0

        def get(self, *_args, **_kwargs):
            self.calls += 1
            return Response(self.statuses.pop(0))

    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    session = Session()
    client = FinnhubClient(
        "test-key",
        max_requests_per_minute=60,
        session=session,
        clock=lambda: clock[0],
        sleep=sleep,
        retry_base_delay_seconds=0,
    )
    summary = fetch_news(
        temporary_store,
        ["AAPL"],
        date(2025, 2, 1),
        date(2025, 2, 3),
        client,
        window_days=1,
    )[0]

    coverage = temporary_store.coverage_report(dataset=NEWS_DATASET, key="AAPL")
    assert session.calls == 2
    assert sleeps == [60]
    assert set(coverage["status"]) == {"ERROR"}
    assert set(coverage["reasons"]) == {"rate limit"}
    assert summary.windows_error == 3


def test_rate_limiter_enforces_configured_rate_with_fake_clock() -> None:
    class Response:
        status_code = 200

        def json(self):
            return []

    class Session:
        def __init__(self, clock):
            self.clock = clock
            self.started_at = []

        def get(self, *_args, **_kwargs):
            self.started_at.append(self.clock())
            return Response()

    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    session = Session(lambda: clock[0])
    client = FinnhubClient(
        "test-key",
        max_requests_per_minute=30,
        session=session,
        clock=lambda: clock[0],
        sleep=sleep,
    )
    for _ in range(5):
        client.get_company_news("AAPL", date(2025, 2, 3), date(2025, 2, 3))

    assert all(right - left >= 2 for left, right in zip(session.started_at, session.started_at[1:]))


def test_transient_http_errors_retry_three_times_with_exponential_backoff() -> None:
    class Response:
        def __init__(self, status_code):
            self.status_code = status_code

        def json(self):
            return []

    class Session:
        def __init__(self, clock):
            self.statuses = [500, 500, 500, 200]
            self.clock = clock

        def get(self, *_args, **_kwargs):
            self.clock[0] += 3
            return Response(self.statuses.pop(0))

    sleeps = []
    clock = [0.0]

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    client = FinnhubClient(
        "test-key",
        max_requests_per_minute=60,
        session=Session(clock),
        clock=lambda: clock[0],
        sleep=sleep,
        retry_base_delay_seconds=0.5,
    )

    assert client.get_company_news("AAPL", date(2025, 2, 3), date(2025, 2, 3)) == []
    assert sleeps == [0.5, 1.0, 2.0]


def test_monthly_summary_includes_zero_months(temporary_store: Store) -> None:
    rows, _ = article_observations(
        "AAPL",
        [
            article(1, when=datetime(2025, 1, 5, tzinfo=UTC)),
            article(2, when=datetime(2025, 3, 8, tzinfo=UTC)),
            article(3, when=datetime(2025, 3, 9, tzinfo=UTC)),
        ],
        datetime(2025, 4, 1, tzinfo=UTC),
    )
    run_id = temporary_store.begin_run("news monthly fixture")
    temporary_store.write_observations(pd.DataFrame(rows), run_id)
    temporary_store.end_run(run_id)

    assert monthly_article_counts(temporary_store, "AAPL", date(2025, 1, 1), date(2025, 4, 1)) == [
        ("2025-01", 1),
        ("2025-02", 0),
        ("2025-03", 2),
        ("2025-04", 0),
    ]


def test_news_summary_command_prints_monthly_counts_and_first_last_dates(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    with Store(data_dir) as store:
        rows, _ = article_observations(
            "AAPL",
            [
                article(1, when=datetime(2025, 1, 5, tzinfo=UTC)),
                article(2, when=datetime(2025, 3, 8, tzinfo=UTC)),
            ],
            datetime(2025, 4, 1, tzinfo=UTC),
        )
        run_id = store.begin_run("news summary command fixture")
        store.write_observations(pd.DataFrame(rows), run_id)
        store.end_run(run_id)
    config = SimpleNamespace(
        secrets={"FINNHUB_API_KEY": SecretStr("test-key")},
        settings=SimpleNamespace(data_dir=data_dir),
        tickers=[SimpleNamespace(ticker="AAPL")],
    )
    monkeypatch.setattr(cli, "load_settings", lambda: config)
    monkeypatch.setattr(cli, "_news_range", lambda _config: (date(2025, 1, 1), date(2025, 3, 31)))

    result = runner.invoke(cli.app, ["news", "summary", "--tickers", "AAPL"])

    assert result.exit_code == 0
    assert "2025-01  1" in result.stdout
    assert "2025-02  0" in result.stdout
    assert "2025-03  1" in result.stdout
    assert "first article: 2025-01-05, last article: 2025-03-08" in result.stdout


def test_news_show_command_lists_stored_headline_fields(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    with Store(data_dir) as store:
        rows, _ = article_observations(
            "AAPL",
            [article(1, "Stored headline", datetime(2025, 2, 3, 12, 30, tzinfo=UTC))],
            datetime(2025, 2, 4, tzinfo=UTC),
        )
        run_id = store.begin_run("news show command fixture")
        store.write_observations(pd.DataFrame(rows), run_id)
        store.end_run(run_id)
    config = SimpleNamespace(
        secrets={"FINNHUB_API_KEY": SecretStr("test-key")},
        settings=SimpleNamespace(data_dir=data_dir),
        tickers=[SimpleNamespace(ticker="AAPL")],
    )
    monkeypatch.setattr(cli, "load_settings", lambda: config)

    result = runner.invoke(
        cli.app,
        ["news", "show", "AAPL", "--from", "2025-02-03", "--limit", "1"],
    )

    assert result.exit_code == 0
    assert "2025-02-03 12:30:00 UTC" in result.stdout
    assert "finnhub" in result.stdout
    assert "Stored headline" in result.stdout
    assert "https://example.test/1" in result.stdout


def test_all_news_commands_fail_before_requests_when_key_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    config = SimpleNamespace(
        secrets={"FINNHUB_API_KEY": None},
        settings=SimpleNamespace(data_dir=tmp_path / "data"),
        tickers=[SimpleNamespace(ticker="AAPL")],
    )
    monkeypatch.setattr(cli, "load_settings", lambda: config)

    results = [
        runner.invoke(cli.app, ["fetch", "news", "--tickers", "AAPL", "--dry-run"]),
        runner.invoke(cli.app, ["news", "summary", "--tickers", "AAPL"]),
        runner.invoke(cli.app, ["news", "show", "AAPL"]),
    ]

    assert all(result.exit_code != 0 for result in results)
    assert all("FINNHUB_API_KEY is missing" in result.output for result in results)
    assert not (tmp_path / "data").exists()


def test_dry_run_prints_windows_without_creating_store(tmp_path: Path, monkeypatch) -> None:
    config = SimpleNamespace(
        secrets={"FINNHUB_API_KEY": SecretStr("test-key")},
        settings=SimpleNamespace(
            data_dir=tmp_path / "data",
            news_window_days=14,
            news_lookback_days_before_grid=0,
            news_max_history_days=100_000,
            warmup_weeks=0,
            window_weeks=0,
        ),
        tickers=[SimpleNamespace(ticker="AAPL")],
    )
    monkeypatch.setattr(cli, "load_settings", lambda: config)
    monkeypatch.setattr(cli, "_news_range", lambda _config: (date(2025, 2, 1), date(2025, 2, 2)))

    result = runner.invoke(cli.app, ["fetch", "news", "--tickers", "AAPL", "--dry-run"])

    assert result.exit_code == 0
    assert "WOULD GET company-news from=2025-02-01 to=2025-02-02" in result.stdout
    assert "no network requests or writes" in result.stdout
    assert not (tmp_path / "data").exists()


@pytest.mark.live
def test_live_finnhub_last_seven_days_returns_aapl_article() -> None:
    from stockforecast.settings import load_settings

    config = load_settings()
    secret = config.secrets.get("FINNHUB_API_KEY")
    api_key = secret.get_secret_value().strip() if secret else ""
    if not api_key:
        pytest.skip("FINNHUB_API_KEY is not configured")
    client = FinnhubClient(api_key, config.settings.finnhub_max_requests_per_minute)
    today = date.today()
    items = client.get_company_news("AAPL", today - timedelta(days=7), today)
    assert items
