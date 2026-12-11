"""FRED fetch tests use mock responses by default; live access is explicitly marked."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.ingest import fred
from stockforecast.ingest.fred import (
    FRED_DATASET,
    FRED_OBSERVATIONS_URL,
    FredClient,
    FredRequestError,
    MacroSeries,
    fetch_macro,
    load_macro_series,
    macro_timeline,
)
from stockforecast.settings import load_settings
from stockforecast.store import Store

runner = CliRunner()
FIXED_NOW = datetime(2025, 8, 1, 12, tzinfo=timezone.utc)


class FakeFredClient:
    """Deterministic fake that records every requested observation interval."""

    def __init__(
        self,
        observations: dict[str, list[dict[str, Any]]] | None = None,
        metadata: dict[str, dict[str, Any] | Exception] | None = None,
        page_size: int = 100_000,
    ):
        self.observations = observations or {}
        self.metadata = metadata or {}
        self.page_size = page_size
        self.observation_calls: list[tuple[str, date, date, str, int]] = []
        self.metadata_calls: list[str] = []

    def get_series(self, series_id: str) -> dict[str, Any]:
        self.metadata_calls.append(series_id)
        result = self.metadata.get(series_id, {"id": series_id, "title": series_id})
        if isinstance(result, Exception):
            raise result
        return result

    def get_observations_page(
        self,
        series_id: str,
        offset: int,
        *,
        start: date,
        end: date,
        mode: str,
    ) -> dict[str, Any]:
        self.observation_calls.append((series_id, start, end, mode, offset))
        values = self.observations.get(series_id, [])
        date_field = "date" if mode == "daily" else "realtime_start"
        within_range = [
            row
            for row in values
            if start <= date.fromisoformat(str(row[date_field])) <= end
        ]
        page = within_range[offset : offset + self.page_size]
        return {"count": len(within_range), "observations": page}


@pytest.fixture
def temporary_store(tmp_path: Path):
    with Store(tmp_path / "data") as store:
        yield store


def _fetch(
    store: Store,
    client: FakeFredClient,
    series: list[MacroSeries],
    start: date,
    end: date,
    *,
    retry_missing: bool = False,
):
    return fetch_macro(
        store,
        series,
        start,
        end,
        client,
        retry_missing=retry_missing,
        now=lambda: FIXED_NOW,
    )


def _daily(series_id: str = "DGS10", lag_days: int = 1) -> MacroSeries:
    return MacroSeries(series_id, series_id, "daily", lag_days)


def _vintage(series_id: str = "CPIAUCSL") -> MacroSeries:
    return MacroSeries(series_id, series_id, "vintage")


def _vintage_row(
    event: str, realtime_start: str, value: float, realtime_end: str
) -> dict[str, Any]:
    return {
        "date": event,
        "realtime_start": realtime_start,
        "realtime_end": realtime_end,
        "value": str(value),
    }


def test_daily_drops_dot_values_and_sets_available_time_from_lag(
    temporary_store: Store,
) -> None:
    series = _daily(lag_days=2)
    client = FakeFredClient(
        observations={
            "DGS10": [
                {"date": "2025-01-02", "value": "4.25"},
                {"date": "2025-01-03", "value": "."},
            ]
        }
    )

    summary = _fetch(
        temporary_store, client, [series], date(2025, 1, 1), date(2025, 1, 3)
    )[0]

    saved = temporary_store.query_observations(dataset=FRED_DATASET, key="DGS10")
    assert summary.rows_written == 1
    assert summary.dropped_missing_values == 1
    assert saved["value_num"].tolist() == [4.25]
    assert saved.loc[0, "available_time"] == datetime(2025, 1, 4, 23, 59, 59)


def test_vintage_rows_keep_revisions_and_macro_show_filters_as_of(
    temporary_store: Store,
) -> None:
    series = _vintage()
    client = FakeFredClient(
        observations={
            "CPIAUCSL": [
                _vintage_row("2025-01-01", "2025-02-12", 100, "2025-03-11"),
                _vintage_row("2025-01-01", "2025-03-12", 101, "9999-12-31"),
            ]
        }
    )
    _fetch(temporary_store, client, [series], date(2025, 2, 1), date(2025, 3, 31))

    raw = temporary_store.query_observations(dataset=FRED_DATASET, key="CPIAUCSL")
    assert raw["value_num"].tolist() == [100.0, 101.0]
    before_revision = macro_timeline(
        temporary_store, "CPIAUCSL", as_of=date(2025, 3, 11)
    )
    after_revision = macro_timeline(
        temporary_store, "CPIAUCSL", as_of=date(2025, 3, 12)
    )
    assert before_revision["value"].tolist() == [100.0]
    assert after_revision["value"].tolist() == [101.0]


def test_macro_show_as_of_selects_each_observations_latest_sparse_vintage(
    temporary_store: Store,
) -> None:
    client = FakeFredClient(
        observations={
            "CPIAUCSL": [
                _vintage_row("2025-01-01", "2025-03-19", 3.9, "9999-12-31"),
                _vintage_row("2026-01-01", "2025-03-19", 3.4, "9999-12-31"),
                _vintage_row("2027-01-01", "2025-03-19", 3.1, "9999-12-31"),
                _vintage_row("2026-01-01", "2025-06-18", 3.6, "9999-12-31"),
                _vintage_row("2027-01-01", "2025-06-18", 3.4, "9999-12-31"),
            ]
        }
    )
    _fetch(
        temporary_store,
        client,
        [_vintage()],
        date(2025, 3, 19),
        date(2025, 6, 18),
    )

    after_june = macro_timeline(temporary_store, "CPIAUCSL", as_of=date(2025, 6, 30))
    assert after_june["value"].tolist() == [3.9, 3.6, 3.4]
    assert after_june["available_time"].dt.date.tolist() == [
        date(2025, 3, 19),
        date(2025, 6, 18),
        date(2025, 6, 18),
    ]

    between = macro_timeline(temporary_store, "CPIAUCSL", as_of=date(2025, 4, 15))
    assert between["value"].tolist() == [3.9, 3.4, 3.1]
    assert macro_timeline(
        temporary_store, "CPIAUCSL", as_of=date(2025, 3, 18)
    ).empty


def test_vintage_clipped_rows_are_flagged(temporary_store: Store) -> None:
    start = date(2025, 2, 1)
    client = FakeFredClient(
        observations={
            "CPIAUCSL": [_vintage_row("2024-12-01", "2025-02-01", 99, "2025-03-10")]
        }
    )
    _fetch(temporary_store, client, [_vintage()], start, date(2025, 2, 28))

    timeline = macro_timeline(temporary_store, "CPIAUCSL")
    assert timeline["clipped"].tolist() == [True]


def test_unknown_series_records_error_and_other_series_continue(
    temporary_store: Store,
) -> None:
    unknown = FredRequestError("Bad Request. The series does not exist.", status_code=400)
    client = FakeFredClient(
        metadata={"BADID": unknown},
        observations={"DGS10": [{"date": "2025-01-01", "value": "4.0"}]},
    )
    summaries = _fetch(
        temporary_store,
        client,
        [_daily("BADID"), _daily("DGS10")],
        date(2025, 1, 1),
        date(2025, 1, 2),
    )

    assert summaries[0].errors == ["series not found"]
    assert summaries[1].rows_written == 1
    coverage = temporary_store.coverage_report(dataset=FRED_DATASET, key="BADID")
    assert coverage.loc[0, "status"] == "ERROR"
    assert coverage.loc[0, "reasons"] == "series not found"


def test_restricted_history_records_missing_early_part_and_ok_covered_part(
    temporary_store: Store,
) -> None:
    client = FakeFredClient(
        observations={"DGS10": [{"date": "2025-01-10", "value": "4.0"}]}
    )
    _fetch(
        temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 31)
    )

    coverage = temporary_store.coverage_report(dataset=FRED_DATASET, key="DGS10")
    assert set(coverage["status"]) == {"MISSING", "OK"}
    missing = coverage.loc[coverage["status"] == "MISSING"].iloc[0]
    covered = coverage.loc[coverage["status"] == "OK"].iloc[0]
    assert missing["range_start"] == date(2025, 1, 1)
    assert missing["range_end"] == date(2025, 1, 9)
    assert missing["reasons"] == "series has no observations before 2025-01-10"
    assert covered["range_start"] == date(2025, 1, 10)
    assert covered["range_end"] == date(2025, 1, 31)


def test_empty_range_is_missing_and_not_retried_without_flag(temporary_store: Store) -> None:
    client = FakeFredClient()
    series = _vintage()
    first = _fetch(
        temporary_store, client, [series], date(2025, 2, 1), date(2025, 2, 28)
    )[0]
    calls_after_first = len(client.observation_calls)
    second = _fetch(
        temporary_store, client, [series], date(2025, 2, 1), date(2025, 2, 28)
    )[0]

    assert first.missing == ["series has no observations in range"]
    assert second.nothing_to_fetch
    assert len(client.observation_calls) == calls_after_first
    third = _fetch(
        temporary_store,
        client,
        [series],
        date(2025, 2, 1),
        date(2025, 2, 28),
        retry_missing=True,
    )[0]
    assert not third.nothing_to_fetch
    assert len(client.observation_calls) == calls_after_first + 1


def test_http_500_is_error_and_error_retries_next_run(temporary_store: Store) -> None:
    client = FakeFredClient(
        observations={"DGS10": [{"date": "2025-01-01", "value": "4.0"}]}
    )
    original = client.get_observations_page
    failures = 1

    def fail_once(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal failures
        if failures:
            failures -= 1
            raise FredRequestError("HTTP 500 after retries", status_code=500)
        return original(*args, **kwargs)

    client.get_observations_page = fail_once  # type: ignore[method-assign]
    first = _fetch(
        temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 2)
    )[0]
    second = _fetch(
        temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 2)
    )[0]

    assert first.errors == ["HTTP 500 after retries"]
    assert second.rows_written == 1


def test_pagination_uses_offsets(temporary_store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fred, "PAGE_SIZE", 2)
    client = FakeFredClient(
        observations={
            "DGS10": [
                {"date": f"2025-01-0{day}", "value": str(day)} for day in range(1, 6)
            ]
        },
        page_size=2,
    )
    _fetch(temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 5))

    assert [call[-1] for call in client.observation_calls] == [0, 2, 4]
    assert len(temporary_store.query_observations(dataset=FRED_DATASET)) == 5


def test_rerun_skips_same_day_observations_and_later_run_fetches_only_tail(
    temporary_store: Store,
) -> None:
    client = FakeFredClient(
        observations={
            "DGS10": [
                {"date": "2025-01-01", "value": "4.0"},
                {"date": "2025-01-02", "value": "4.1"},
                {"date": "2025-01-03", "value": "4.2"},
            ]
        }
    )
    _fetch(temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 2))
    first_calls = len(client.observation_calls)
    same_day = _fetch(
        temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 2)
    )[0]
    later = _fetch(
        temporary_store, client, [_daily()], date(2025, 1, 1), date(2025, 1, 3)
    )[0]

    assert same_day.nothing_to_fetch
    assert len(client.observation_calls) == first_calls + 1
    assert client.observation_calls[-1][1:3] == (date(2025, 1, 3), date(2025, 1, 3))
    assert later.rows_written == 1


def test_fred_client_retries_http_500_four_times() -> None:
    class Response:
        status_code = 500

        def json(self):
            return {"error_message": "temporary server error"}

    class Session:
        def __init__(self):
            self.calls = 0

        def get(self, *args: Any, **kwargs: Any):
            self.calls += 1
            return Response()

    session = Session()
    delays: list[float] = []

    current_time = 0.0

    def clock() -> float:
        return current_time

    def sleep(delay: float) -> None:
        nonlocal current_time
        delays.append(delay)
        current_time += delay

    client = FredClient(
        "test-key",
        session=session,
        clock=clock,
        sleep=sleep,
        retry_base_delay_seconds=0.5,
        max_requests_per_second=1000,
    )
    with pytest.raises(FredRequestError, match="after 4 tries"):
        client._get_json(FRED_OBSERVATIONS_URL, {"series_id": "DGS10"})
    assert session.calls == 4
    assert delays == [0.5, 1.0, 2.0]


def test_config_has_expected_series_and_no_recession_indicator() -> None:
    configured = load_macro_series()
    ids = {series.id for series in configured}
    assert len(ids) == 28
    assert not any(series_id.startswith("USREC") for series_id in ids)


def test_sep_series_load_as_vintage_mode() -> None:
    configured = {series.id: series for series in load_macro_series()}
    for series_id in ("FEDTARMD", "FEDTARMDLR", "FEDTARCTM", "FEDTARCTMLR"):
        assert configured[series_id].mode == "vintage"


def test_missing_fred_api_key_stops_dry_run_before_client_or_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        settings=SimpleNamespace(
            warmup_weeks=1,
            window_weeks=1,
            macro_history_days_before_grid=800,
            data_dir=Path("unused-data"),
            fred_max_requests_per_second=2,
        ),
        secrets={"FRED_API_KEY": None},
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(
        cli, "FredClient", lambda *args, **kwargs: pytest.fail("client must not be created")
    )
    result = runner.invoke(cli.app, ["fetch", "macro", "--dry-run"])
    assert result.exit_code != 0
    assert "FRED_API_KEY is missing" in result.output


@pytest.mark.live
def test_live_dgs10_fetch_last_60_days() -> None:
    config = load_settings()
    secret = config.secrets.get("FRED_API_KEY")
    if not secret:
        pytest.skip("FRED_API_KEY is missing; set it in .env to run the live test")
    end = date.today()
    start = end - timedelta(days=60)
    client = FredClient(
        secret.get_secret_value(),
        max_requests_per_second=config.settings.fred_max_requests_per_second,
    )
    payload = client.get_observations_page(
        "DGS10", 0, start=start, end=end, mode="daily"
    )
    rows = payload["observations"]
    assert any(row.get("value") != "." for row in rows)


ISTANBUL_AFTER_MIDNIGHT = datetime(2026, 12, 11, 1, 30, tzinfo=ZoneInfo("Europe/Istanbul"))


def test_fred_today_uses_chicago_date_not_local_date() -> None:
    assert fred.fred_today(lambda: ISTANBUL_AFTER_MIDNIGHT) == date(2026, 12, 10)


def test_fetch_never_requests_or_records_an_end_after_fred_today(
    temporary_store: Store,
) -> None:
    client = FakeFredClient(
        observations={
            "DGS10": [{"date": "2026-12-09", "value": "4.1"}],
            "CPIAUCSL": [_vintage_row("2026-10-01", "2026-11-13", 320.0, "9999-12-31")],
        }
    )
    # The local (Istanbul) date is already 2026-12-11; FRED's today is 2026-12-10.
    fetch_macro(
        temporary_store,
        [_daily(), _vintage()],
        date(2026, 11, 1),
        ISTANBUL_AFTER_MIDNIGHT.date(),
        client,
        now=lambda: ISTANBUL_AFTER_MIDNIGHT,
    )
    assert client.observation_calls
    assert all(end <= date(2026, 12, 10) for _, _, end, _, _ in client.observation_calls)
    ledger = temporary_store.connection.execute(
        "SELECT max(range_end), count(*) FILTER (WHERE status = 'ERROR') "
        "FROM coverage WHERE dataset = ?",
        [FRED_DATASET],
    ).fetchone()
    assert ledger[0] <= date(2026, 12, 10)
    assert ledger[1] == 0
