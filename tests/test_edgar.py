"""SEC EDGAR ingestion tests use only local, explicitly named JSON fixtures."""

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
from pydantic import SecretStr
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.ingest.edgar import (
    FACT_DATASET,
    FILING_DATASET,
    EdgarClient,
    EdgarRequestError,
    RateLimiter,
    _fact_observations,
    _filing_observations,
    fact_overview,
    fact_timeline,
    fetch_edgar,
    filing_overview,
    load_concepts,
    read_ticker_cache,
    submissions_filings,
)
from stockforecast.store import Store

FIXTURES = Path(__file__).parent / "fixtures"
FACTS = json.loads((FIXTURES / "test_companyfacts_fixture.json").read_text())
SUBMISSIONS = json.loads((FIXTURES / "test_submissions_fixture.json").read_text())
OLDER_SUBMISSIONS = json.loads((FIXTURES / "test_submissions_older_fixture.json").read_text())
runner = CliRunner()


class FixtureEdgarClient:
    """Deterministic fake client recording fixture-backed endpoint calls."""

    def __init__(self, facts=FACTS, submissions=SUBMISSIONS):
        self.facts = facts
        self.submissions = submissions
        self.calls: list[str] = []
        self.fact_failures = 0

    def get_company_tickers(self):
        self.calls.append("company_tickers")
        return {"0": {"cik_str": 320193, "ticker": "AAPL"}}

    def get_submissions(self, cik):
        self.calls.append(f"submissions:{cik}")
        return self.submissions

    def get_submissions_file(self, name):
        self.calls.append(f"page:{name}")
        return OLDER_SUBMISSIONS

    def get_company_facts(self, cik):
        self.calls.append(f"facts:{cik}")
        if self.fact_failures:
            self.fact_failures -= 1
            raise EdgarRequestError("HTTP 500 after retries")
        return self.facts


@pytest.fixture
def temporary_store(tmp_path: Path):
    with Store(tmp_path / "data") as store:
        yield store


def _fetch(
    store,
    data_dir,
    client,
    *,
    ticker="AAPL",
    start=date(2024, 1, 1),
    end=date(2025, 12, 31),
    retry_missing=False,
):
    return fetch_edgar(
        store,
        [ticker],
        start,
        end,
        data_dir,
        ["us-gaap:Revenues"],
        client,
        retry_missing=retry_missing,
    )


def test_duration_facts_and_same_time_form4_filings_have_distinct_keys(
    temporary_store: Store,
) -> None:
    """Regression fixtures reproduce same-tag/end/accession and Form 4 collisions."""
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-01-01",
                                "end": "2025-03-31",
                                "val": 30,
                                "accn": "same-accession",
                                "filed": "2025-05-01",
                                "form": "10-Q",
                            },
                            {
                                "start": "2024-10-01",
                                "end": "2025-03-31",
                                "val": 90,
                                "accn": "same-accession",
                                "filed": "2025-05-01",
                                "form": "10-Q",
                            },
                        ]
                    }
                }
            }
        }
    }
    fact_rows, _ = _fact_observations(
        facts, "AAPL", ["us-gaap:Revenues"], {}, datetime(2025, 6, 1, tzinfo=timezone.utc)
    )
    filing_rows = _filing_observations(
        [
            {
                "form": "4",
                "accession": "accn-1",
                "filing_date": "2025-05-01",
                "event_time": "2025-04-30",
                "available_time": datetime(2025, 5, 1, tzinfo=timezone.utc),
                "items": [],
                "primary_document": "one.xml",
            },
            {
                "form": "4",
                "accession": "accn-2",
                "filing_date": "2025-05-01",
                "event_time": "2025-04-30",
                "available_time": datetime(2025, 5, 1, tzinfo=timezone.utc),
                "items": [],
                "primary_document": "two.xml",
            },
        ],
        "AAPL",
        datetime(2025, 6, 1, tzinfo=timezone.utc),
    )
    assert {row["field"] for row in fact_rows} == {
        "us-gaap:Revenues|USD|P3M",
        "us-gaap:Revenues|USD|P6M",
    }
    run_id = temporary_store.begin_run("duration collision")
    temporary_store.write_observations(pd.DataFrame(fact_rows), run_id)
    timeline = fact_timeline(temporary_store, "AAPL", "us-gaap:Revenues")
    assert timeline["changed_from"].tolist() == ["", ""]
    assert {row["field"] for row in filing_rows} == {"4:accn-1", "4:accn-2"}


def test_facts_use_configured_field_period_and_accession_acceptance_time(
    temporary_store: Store, tmp_path: Path
) -> None:
    client = FixtureEdgarClient()
    summary = _fetch(temporary_store, tmp_path / "data", client)[0]

    facts = temporary_store.query_observations(dataset=FACT_DATASET, key="AAPL")
    assert summary.facts_written == 2
    assert facts["field"].tolist() == [
        "us-gaap:Revenues|USD|P12M",
        "us-gaap:Revenues|USD|P12M",
    ]
    assert facts["event_time"].tolist() == [
        pd.Timestamp("2024-12-31"),
        pd.Timestamp("2024-12-31"),
    ]
    assert facts["available_time"].tolist() == [
        pd.Timestamp("2025-02-01 16:10:00"),
        pd.Timestamp("2025-03-01 17:11:00"),
    ]
    value_text = json.loads(facts.loc[0, "value_text"])
    assert value_text == {
        "unit": "USD",
        "fy": 2024,
        "fp": "FY",
        "form": "10-K",
        "accn": "0000000000-25-000001",
        "filed": "2025-02-01",
        "frame": "CY2024",
        "start": "2024-01-01",
    }


def test_restated_values_and_distinct_accessions_are_preserved(
    temporary_store: Store, tmp_path: Path
) -> None:
    _fetch(temporary_store, tmp_path / "data", FixtureEdgarClient())

    timeline = fact_timeline(temporary_store, "AAPL", "us-gaap:Revenues")
    assert timeline["value"].tolist() == [100000, 110000]
    assert timeline["accession"].tolist() == [
        "0000000000-25-000001",
        "0000000000-25-000002",
    ]
    assert timeline["changed_from"].tolist() == ["", 100000]
    assert fact_overview(temporary_store, "AAPL").loc[0, "fact_count"] == 2


def test_submissions_pagination_forms_and_8k_items_are_parsed() -> None:
    client = FixtureEdgarClient()
    rows = submissions_filings(SUBMISSIONS, client, date(2024, 1, 1))

    assert client.calls == ["page:CIK0000320193-submissions-001.json"]
    assert {row["form"] for row in rows} == {"10-K", "10-Q/A", "8-K", "8-K/A", "4"}
    earnings = next(row for row in rows if row["form"] == "8-K")
    assert earnings["items"] == ["2.02", "9.01"]
    assert earnings["event_time"] == "2025-02-28"
    assert not any(row["form"] == "5" for row in rows)


def test_filing_command_view_filters_by_form_and_item(
    temporary_store: Store, tmp_path: Path
) -> None:
    _fetch(temporary_store, tmp_path / "data", FixtureEdgarClient())

    result = filing_overview(temporary_store, "AAPL", form="8-K", items="2.02")
    assert len(result) == 1
    assert result.loc[0, "items"] == "2.02,9.01"


def test_same_time_form4_filings_are_both_stored(temporary_store: Store) -> None:
    rows = _filing_observations(
        [
            {
                "form": "4",
                "accession": "a1",
                "filing_date": "2025-05-01",
                "event_time": "2025-04-30",
                "available_time": datetime(2025, 5, 1, tzinfo=timezone.utc),
                "items": [],
                "primary_document": "one.xml",
            },
            {
                "form": "4",
                "accession": "a2",
                "filing_date": "2025-05-01",
                "event_time": "2025-04-30",
                "available_time": datetime(2025, 5, 1, tzinfo=timezone.utc),
                "items": [],
                "primary_document": "two.xml",
            },
        ],
        "AAPL",
        datetime(2025, 5, 2, tzinfo=timezone.utc),
    )
    run_id = temporary_store.begin_run("test")
    temporary_store.write_observations(pd.DataFrame(rows), run_id)
    result = filing_overview(temporary_store, "AAPL", form="4")
    assert result["accession"].tolist() == ["a1", "a2"]


def test_fact_acceptance_falls_back_to_filed_date_end_of_day() -> None:
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "end": "2025-03-31",
                                "val": 10,
                                "accn": "not-in-submissions",
                                "filed": "2025-05-01",
                                "form": "10-Q",
                            }
                        ]
                    }
                }
            }
        }
    }
    rows, _ = _fact_observations(
        facts,
        "AAPL",
        ["us-gaap:Revenues"],
        {},
        datetime(2025, 6, 1, tzinfo=timezone.utc),
    )

    assert rows[0]["available_time"] == datetime(2025, 5, 1, 23, 59, 59, tzinfo=timezone.utc)


def test_facts_keep_every_unit_even_when_key_and_available_time_match(
    temporary_store: Store, tmp_path: Path
) -> None:
    facts = json.loads(json.dumps(FACTS))
    facts["facts"]["us-gaap"]["Revenues"]["units"]["shares"] = [
        {
            "end": "2024-12-31",
            "val": 500,
            "accn": "0000000000-25-000001",
            "fy": 2024,
            "fp": "FY",
            "form": "10-K",
            "filed": "2025-02-01",
        }
    ]
    _fetch(temporary_store, tmp_path / "data", FixtureEdgarClient(facts=facts))

    observations = temporary_store.query_observations(dataset=FACT_DATASET, key="AAPL")
    assert len(observations) == 3
    assert all(value.startswith("us-gaap:Revenues|") for value in observations["field"])
    assert {json.loads(value)["unit"] for value in observations["value_text"]} == {
        "USD",
        "shares",
    }


def test_unknown_ticker_records_missing_and_is_not_retried_by_default(
    temporary_store: Store, tmp_path: Path
) -> None:
    client = FixtureEdgarClient()
    first = _fetch(temporary_store, tmp_path / "data", client, ticker="NOPE")[0]
    calls_after_first = list(client.calls)

    assert "ticker not found in SEC company list" in first.missing
    coverage = temporary_store.coverage_report(key="NOPE")
    assert set(coverage["status"]) == {"MISSING"}
    second = _fetch(temporary_store, tmp_path / "data", client, ticker="NOPE")[0]
    assert second.nothing_to_fetch
    assert client.calls == calls_after_first


def test_foreign_filer_without_configured_xbrl_has_explicit_missing_reason(
    temporary_store: Store, tmp_path: Path
) -> None:
    empty_submissions = {"filings": {"recent": {}, "files": []}}
    client = FixtureEdgarClient(facts={"facts": {}}, submissions=empty_submissions)
    _fetch(temporary_store, tmp_path / "data", client)

    coverage = temporary_store.coverage_report(dataset=FACT_DATASET, key="AAPL")
    assert coverage.loc[0, "status"] == "MISSING"
    assert coverage.loc[0, "reasons"] == (
        "no XBRL facts for configured tags (possibly non-10-K/10-Q filer)"
    )


def test_empty_available_time_range_is_missing(temporary_store: Store, tmp_path: Path) -> None:
    _fetch(
        temporary_store,
        tmp_path / "data",
        FixtureEdgarClient(),
        start=date(2026, 1, 1),
        end=date(2026, 1, 31),
    )

    facts = temporary_store.coverage_report(dataset=FACT_DATASET, key="AAPL")
    filings = temporary_store.coverage_report(dataset=FILING_DATASET, key="AAPL")
    assert facts.loc[0, "reasons"] == "no 10-K/10-Q facts filed in range"
    assert filings.loc[0, "reasons"] == "no filings in range"


def test_http_500_is_retried_four_times_then_ledger_records_error(
    temporary_store: Store, tmp_path: Path
) -> None:
    class Response:
        status_code = 500

        def json(self):
            return {}

        def raise_for_status(self):
            raise AssertionError("retryable status should not call raise_for_status")

    class Session:
        calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            return Response()

    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds

    session = Session()
    client = EdgarClient(
        "sec-test@example.com",
        session=session,
        clock=lambda: clock[0],
        sleep=sleep,
        retry_base_delay_seconds=0,
    )
    summary = _fetch(temporary_store, tmp_path / "data", client)[0]

    assert session.calls == 4
    assert "HTTP 500" in summary.errors[0]
    assert set(temporary_store.coverage_report(key="AAPL")["status"]) == {"ERROR"}


def test_error_coverage_retries_on_the_next_run(temporary_store: Store, tmp_path: Path) -> None:
    client = FixtureEdgarClient()
    client.fact_failures = 1
    first = _fetch(temporary_store, tmp_path / "data", client)[0]
    calls_after_error = len(client.calls)
    second = _fetch(temporary_store, tmp_path / "data", client)[0]

    assert first.errors
    assert len(client.calls) > calls_after_error
    assert second.facts_written == 2


def test_second_same_day_run_makes_no_requests(temporary_store: Store, tmp_path: Path) -> None:
    client = FixtureEdgarClient()
    _fetch(temporary_store, tmp_path / "data", client)
    calls_after_first = list(client.calls)

    second = _fetch(temporary_store, tmp_path / "data", client)[0]

    assert second.nothing_to_fetch
    assert client.calls == calls_after_first


def test_company_ticker_cache_expires_after_seven_days(tmp_path: Path) -> None:
    cache = tmp_path / "cache" / "company_tickers.json"
    cache.parent.mkdir(parents=True)
    cache.write_text('{"0":{"cik_str":320193,"ticker":"AAPL"}}')
    now = datetime.now(timezone.utc)
    fresh_mtime = (now - timedelta(days=6)).timestamp()
    stale_mtime = (now - timedelta(days=8)).timestamp()

    os.utime(cache, (fresh_mtime, fresh_mtime))
    assert read_ticker_cache(tmp_path, now) == {"AAPL": "0000320193"}
    os.utime(cache, (stale_mtime, stale_mtime))
    assert read_ticker_cache(tmp_path, now) is None


def test_rate_limiter_obeys_maximum_with_fake_clock() -> None:
    now = [0.0]
    starts = []

    def sleep(seconds):
        now[0] += seconds

    limiter = RateLimiter(5, clock=lambda: now[0], sleep=sleep)
    for _ in range(11):
        limiter.acquire()
        starts.append(now[0])

    assert all(right - left >= 0.2 for left, right in zip(starts, starts[1:]))
    assert max(starts[index + 4] - starts[index] for index in range(len(starts) - 4)) >= 0.8


@pytest.mark.parametrize(
    "command",
    [
        ["fetch", "edgar", "--tickers", "AAPL", "--dry-run"],
        ["edgar", "show", "AAPL"],
        ["edgar", "filings", "AAPL"],
    ],
)
def test_missing_email_stops_every_edgar_command_before_requests(
    monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(secrets={"SEC_USER_AGENT_EMAIL": None}),
    )

    result = runner.invoke(cli.app, command)

    assert result.exit_code != 0
    assert "SEC_USER_AGENT_EMAIL is missing" in result.output


def test_dry_run_with_email_lists_requests_without_network_or_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = SimpleNamespace(
        data_dir=tmp_path / "data",
        warmup_weeks=1,
        window_weeks=1,
        edgar_history_days_before_grid=800,
        edgar_max_requests_per_second=5,
    )
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(
            settings=settings,
            secrets={"SEC_USER_AGENT_EMAIL": SecretStr("sec-test@example.com")},
            tickers=[],
        ),
    )

    result = runner.invoke(cli.app, ["fetch", "edgar", "--tickers", "AAPL", "--dry-run"])

    assert result.exit_code == 0
    assert "WOULD GET https://www.sec.gov/files/company_tickers.json" in result.output
    assert "WOULD GET submissions and companyfacts" in result.output
    assert not (tmp_path / "data").exists()


@pytest.mark.live
def test_live_aapl_edgar_data(tmp_path: Path) -> None:
    from stockforecast.settings import load_settings

    config = load_settings()
    email_secret = config.secrets.get("SEC_USER_AGENT_EMAIL")
    if email_secret is None or not email_secret.get_secret_value().strip():
        pytest.skip("SEC_USER_AGENT_EMAIL is not set in .env")
    client = EdgarClient(
        email_secret.get_secret_value(),
        max_requests_per_second=config.settings.edgar_max_requests_per_second,
    )
    today = datetime.now(timezone.utc).date()
    start = today - pd.Timedelta(days=800).to_pytimedelta()
    with Store(tmp_path / "live-data") as store:
        fetch_edgar(
            store,
            ["AAPL"],
            start,
            today,
            tmp_path / "live-data",
            load_concepts(),
            client,
        )
        facts = store.query_observations(scope="ticker", dataset=FACT_DATASET, key="AAPL")
        revenue_concepts = {
            "us-gaap:Revenues",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
            "us-gaap:SalesRevenueNet",
        }
        facts = facts.loc[facts["field"].isin(revenue_concepts)]
        earnings = filing_overview(store, "AAPL", form="8-K", items="2.02")
    assert not facts.empty
    assert not earnings.empty


def _new_registrant_payloads():
    """Fixture: new holding company CIK 2 (one 8-K, one later 10-Q fact) and predecessor
    CIK 1 (the fixture filings and facts). The 2024 revenue fact is reported under both."""
    new_submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["0000000002-25-000009", "0000000002-25-000010"],
                "filingDate": ["2025-07-01", "2025-08-01"],
                "reportDate": ["2025-07-01", "2025-06-30"],
                "acceptanceDateTime": ["2025-07-01T12:00:00.000Z", "2025-08-01T20:05:00.000Z"],
                "form": ["8-K12B", "10-Q"],
                "items": ["", ""],
                "primaryDocument": ["reorg.htm", "q2.htm"],
            },
            "files": [],
        }
    }
    new_facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"start": "2024-01-01", "end": "2024-12-31", "val": 100000,
                             "accn": "0000000002-25-000010", "fy": 2025, "fp": "Q2",
                             "form": "10-Q", "filed": "2025-08-01"},
                        ]
                    }
                }
            }
        }
    }
    return {"0000000002": new_submissions, "0000000001": SUBMISSIONS}, {
        "0000000002": new_facts,
        "0000000001": FACTS,
    }


class TwoCikClient(FixtureEdgarClient):
    def __init__(self, missing_facts: set[str] = frozenset()):
        super().__init__()
        self.subs_by_cik, self.facts_by_cik = _new_registrant_payloads()
        self.missing_facts = missing_facts

    def get_company_tickers(self):
        self.calls.append("company_tickers")
        return {"0": {"cik_str": 2, "ticker": "NEWCO"}}

    def get_submissions(self, cik):
        self.calls.append(f"submissions:{cik}")
        return self.subs_by_cik[cik]

    def get_company_facts(self, cik):
        self.calls.append(f"facts:{cik}")
        if cik in self.missing_facts:
            raise _http_404()
        return self.facts_by_cik[cik]


def _http_404():
    response = SimpleNamespace(status_code=404)
    return requests.HTTPError("404 Client Error: Not Found", response=response)


def test_listed_ciks_store_facts_and_filings_of_every_cik_under_the_ticker(
    temporary_store: Store, tmp_path: Path
) -> None:
    client = TwoCikClient()
    summary = fetch_edgar(
        temporary_store, ["NEWCO"], date(2024, 1, 1), date(2025, 12, 31), tmp_path / "data",
        ["us-gaap:Revenues"], client, cik_lists={"NEWCO": ["2", "0000000001"]},
    )[0]
    assert summary.ciks == ["0000000002", "0000000001"]
    assert not summary.errors
    assert "submissions:0000000002" in client.calls and "submissions:0000000001" in client.calls
    assert "facts:0000000002" in client.calls and "facts:0000000001" in client.calls
    filings = temporary_store.query_observations(dataset=FILING_DATASET, key="NEWCO")
    fields = set(filings["field"])
    assert "10-Q:0000000002-25-000010" in fields  # 8-K12B is not a stored form
    assert "10-K:0000000000-25-000001" in fields
    facts = temporary_store.query_observations(dataset=FACT_DATASET, key="NEWCO")
    # The same FY2024 revenue under both CIKs: both rows kept, each with its own
    # acceptance time (predecessor 10-K, then the new registrant's 10-Q).
    same_period = facts.loc[pd.to_datetime(facts["event_time"]) == pd.Timestamp("2024-12-31")]
    times = sorted(pd.Timestamp(t) for t in same_period["available_time"])
    assert pd.Timestamp("2025-02-01 16:10:00") in times
    assert pd.Timestamp("2025-08-01 20:05:00") in times
    assert set(same_period["key"]) == {"NEWCO"}


def test_new_registrant_without_companyfacts_is_not_an_error(
    temporary_store: Store, tmp_path: Path
) -> None:
    client = TwoCikClient(missing_facts={"0000000002"})
    summary = fetch_edgar(
        temporary_store, ["NEWCO"], date(2024, 1, 1), date(2025, 12, 31), tmp_path / "data",
        ["us-gaap:Revenues"], client, cik_lists={"NEWCO": ["0000000002", "0000000001"]},
    )[0]
    assert not summary.errors and summary.facts_written > 0
    coverage = temporary_store.coverage_report(dataset=FACT_DATASET, key="NEWCO")
    assert "ERROR" not in set(coverage["status"])
