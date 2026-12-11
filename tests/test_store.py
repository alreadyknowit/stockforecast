from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.store import Store

runner = CliRunner()


@pytest.fixture
def temporary_data_dir(tmp_path: Path) -> Path:
    """Isolate every test database from the project's real data directory."""
    return tmp_path / "temporary_stockforecast_data"


@pytest.fixture
def temporary_store(temporary_data_dir: Path):
    """Open a named temporary DuckDB store and close it after each test."""
    with Store(temporary_data_dir) as store:
        yield store


def observation_frame(**overrides: object) -> pd.DataFrame:
    row: dict[str, object] = {
        "scope": "ticker",
        "dataset": "price_daily",
        "key": "AAPL",
        "field": "close",
        "event_time": date(2025, 1, 2),
        "available_time": datetime(2025, 1, 2, 21, tzinfo=timezone.utc),
        "value_num": 243.85,
        "value_text": None,
        "source": "example_source",
        "fetched_at": datetime(2025, 1, 3, 0, tzinfo=timezone.utc),
    }
    row.update(overrides)
    return pd.DataFrame([row])


def record_coverage(
    store: Store,
    start: date,
    end: date,
    status: str,
    reason: str | None = None,
) -> None:
    store.record_coverage(
        scope="ticker",
        dataset="price_daily",
        key="AAPL",
        source="example_source",
        range_start=start,
        range_end=end,
        status=status,
        reason=reason,
        row_count=0,
        run_id="test-run",
    )


def test_schema_creation_is_idempotent(temporary_data_dir: Path) -> None:
    with Store(temporary_data_dir) as store:
        store.initialize()
        store.initialize()
        assert store.table_counts() == {"observations": 0, "coverage": 0, "fetch_runs": 0}
    assert (temporary_data_dir / "store.duckdb").exists()


def test_insert_and_duplicate_insert_counts(temporary_store: Store) -> None:
    frame = observation_frame()

    assert temporary_store.write_observations(frame, "run-1")["inserted"] == 1
    assert temporary_store.write_observations(frame, "run-2")["skipped"] == 1
    assert temporary_store.table_counts()["observations"] == 1


def test_different_value_for_existing_natural_key_is_logged_not_overwritten(
    temporary_store: Store,
) -> None:
    run_id = temporary_store.begin_run("conflict test")
    frame = observation_frame()
    temporary_store.write_observations(frame, run_id)
    changed = observation_frame(value_num=999)
    result = temporary_store.write_observations(changed, run_id)
    assert result["inserted"] == 0 and result["skipped"] == 1
    assert result["conflicts"] == 1
    temporary_store.end_run(run_id)
    assert temporary_store.query_observations()["value_num"].tolist() == [243.85]
    note = temporary_store.connection.execute(
        "SELECT note FROM fetch_runs WHERE run_id = ?", [run_id]
    ).fetchone()[0]
    assert "key_conflicts=1" in note
    assert (temporary_store.data_dir / "logs" / f"key_conflicts_{run_id}.csv").is_file()


def test_two_revisions_with_different_available_times_are_preserved(
    temporary_store: Store,
) -> None:
    original = observation_frame()
    revision = observation_frame(
        value_num=244.0,
        available_time=datetime(2025, 1, 3, 1, tzinfo=timezone.utc),
        fetched_at=datetime(2025, 1, 3, 2, tzinfo=timezone.utc),
    )

    assert temporary_store.write_observations(original, "run-1")["inserted"] == 1
    assert temporary_store.write_observations(revision, "run-2")["inserted"] == 1
    values = temporary_store.query_observations()["value_num"].tolist()
    assert values == [243.85, 244.0]


def test_legacy_observation_store_migrates_and_preserves_same_time_variants(
    temporary_data_dir: Path,
) -> None:
    temporary_data_dir.mkdir(parents=True)
    connection = duckdb.connect(str(temporary_data_dir / "store.duckdb"))
    connection.execute(
        """
        CREATE TABLE observations (
            scope VARCHAR NOT NULL,
            dataset VARCHAR NOT NULL,
            key VARCHAR NOT NULL,
            field VARCHAR NOT NULL,
            event_time DATE NOT NULL,
            available_time TIMESTAMP NOT NULL,
            value_num DOUBLE,
            value_text VARCHAR,
            source VARCHAR NOT NULL,
            fetched_at TIMESTAMP NOT NULL,
            run_id VARCHAR NOT NULL,
            PRIMARY KEY (scope, dataset, key, field, event_time, available_time)
        )
        """
    )
    connection.execute(
        """
        INSERT INTO observations VALUES (
            'ticker', 'edgar_fact', 'AAPL', 'us-gaap:Revenues', '2025-03-31',
            '2025-05-01 16:00:00', 10, NULL, 'sec_edgar_companyfacts',
            '2025-05-02 00:00:00', 'legacy-run'
        )
        """
    )
    connection.close()

    with Store(temporary_data_dir) as store:
        legacy = store.query_observations(dataset="edgar_fact", key="AAPL")
        assert len(legacy) == 1
        assert legacy.loc[0, "run_id"] == "legacy-run"
        variant = observation_frame(
            dataset="edgar_fact",
            field="us-gaap:Revenues",
            event_time=date(2025, 3, 31),
            available_time=datetime(2025, 5, 1, 16, tzinfo=timezone.utc),
            value_num=11,
            value_text='{"unit":"USD/share"}',
            source="sec_edgar_companyfacts",
            fetched_at=datetime(2025, 5, 2, tzinfo=timezone.utc),
        )
        result = store.write_observations(variant, "new-run")
        assert result["conflicts"] == 1
        assert len(store.query_observations(dataset="edgar_fact", key="AAPL")) == 1


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"value_num": float("nan")}, "value_num must be finite"),
        ({"value_num": float("inf")}, "value_num must be finite"),
        ({"value_num": None, "value_text": None}, "cannot both be null"),
        ({"source": None}, "source must not be empty or null"),
        ({"source": ""}, "source must not be empty or null"),
        ({"available_time": None}, "available_time must not be null"),
        ({"event_time": None}, "event_time must not be null"),
        ({"scope": "industry"}, "unknown scope"),
    ],
)
def test_observation_validation_rejects_bad_rows(
    temporary_store: Store,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        temporary_store.write_observations(observation_frame(**overrides), "run-1")
    assert temporary_store.table_counts()["observations"] == 0


def test_available_time_may_be_after_fetch_time_for_configured_daily_lag(
    temporary_store: Store,
) -> None:
    row = observation_frame(
        available_time=datetime(2025, 1, 4, 23, 59, 59, tzinfo=timezone.utc),
        fetched_at=datetime(2025, 1, 3, 12, tzinfo=timezone.utc),
    )
    assert temporary_store.write_observations(row, "run-1")["inserted"] == 1


@pytest.mark.parametrize("status", ["MISSING", "ERROR"])
def test_record_coverage_requires_reason(temporary_store: Store, status: str) -> None:
    with pytest.raises(ValueError, match="reason is required"):
        record_coverage(
            temporary_store,
            date(2025, 1, 1),
            date(2025, 1, 3),
            status,
        )


def test_record_coverage_reason_and_report_merges_adjacent_rows(temporary_store: Store) -> None:
    record_coverage(temporary_store, date(2025, 1, 1), date(2025, 1, 3), "MISSING", "No history")
    record_coverage(temporary_store, date(2025, 1, 4), date(2025, 1, 6), "MISSING", "No history")

    report = temporary_store.coverage_report()
    assert len(report) == 1
    assert report.loc[0, "range_start"] == date(2025, 1, 1)
    assert report.loc[0, "range_end"] == date(2025, 1, 6)
    assert report.loc[0, "reasons"] == "No history"


def test_purge_coverage_filters_ledger_rows_and_preserves_observations(
    temporary_store: Store,
) -> None:
    record_coverage(
        temporary_store,
        date(2025, 1, 1),
        date(2025, 1, 2),
        "MISSING",
        "no release date known for survey 1989Q4",
    )
    record_coverage(temporary_store, date(2025, 1, 3), date(2025, 1, 4), "MISSING", "Other missing")
    record_coverage(
        temporary_store,
        date(2025, 1, 5),
        date(2025, 1, 6),
        "ERROR",
        "no release date known but request failed",
    )
    temporary_store.write_observations(observation_frame(), "run-1")

    deleted = temporary_store.purge_coverage(
        "price_daily", status="MISSING", reason_prefix="no release date known"
    )

    assert deleted == 1
    remaining = temporary_store.coverage_report(dataset="price_daily")
    assert set(remaining["status"]) == {"MISSING", "ERROR"}
    assert temporary_store.table_counts()["observations"] == 1


def test_purge_coverage_requires_yes_and_cli_deletes_only_matching_rows(
    temporary_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(settings=SimpleNamespace(data_dir=temporary_data_dir)),
    )
    with Store(temporary_data_dir) as store:
        record_coverage(
            store,
            date(2025, 1, 1),
            date(2025, 1, 2),
            "MISSING",
            "no release date known for survey 1989Q4",
        )
        store.write_observations(observation_frame(), "run-1")

    refused = runner.invoke(
        cli.app,
        [
            "store",
            "purge-coverage",
            "--dataset",
            "price_daily",
            "--status",
            "MISSING",
            "--reason-prefix",
            "no release date known",
        ],
    )
    assert refused.exit_code != 0
    with Store(temporary_data_dir, read_only=True) as store:
        assert len(store.coverage_report(dataset="price_daily")) == 1

    result = runner.invoke(
        cli.app,
        [
            "store",
            "purge-coverage",
            "--dataset",
            "price_daily",
            "--status",
            "MISSING",
            "--reason-prefix",
            "no release date known",
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Deleted 1 coverage row" in result.output
    with Store(temporary_data_dir, read_only=True) as store:
        assert store.coverage_report(dataset="price_daily").empty
        assert store.table_counts()["observations"] == 1


def test_missing_ranges_ok_coverage_leaves_only_uncovered_tail(temporary_store: Store) -> None:
    record_coverage(temporary_store, date(2025, 1, 1), date(2025, 3, 31), "OK")

    assert temporary_store.missing_ranges(
        "ticker", "price_daily", "AAPL", date(2025, 1, 1), date(2025, 6, 30)
    ) == [(date(2025, 4, 1), date(2025, 6, 30))]


def test_missing_ranges_skips_missing_by_default_and_retries_on_request(
    temporary_store: Store,
) -> None:
    record_coverage(
        temporary_store,
        date(2025, 2, 1),
        date(2025, 2, 28),
        "MISSING",
        "Source has no history",
    )
    wanted = ("ticker", "price_daily", "AAPL", date(2025, 1, 1), date(2025, 3, 31))

    assert temporary_store.missing_ranges(*wanted) == [
        (date(2025, 1, 1), date(2025, 1, 31)),
        (date(2025, 3, 1), date(2025, 3, 31)),
    ]
    assert temporary_store.missing_ranges(*wanted, retry_missing=True) == [
        (date(2025, 1, 1), date(2025, 3, 31))
    ]


def test_missing_ranges_always_retries_errors(temporary_store: Store) -> None:
    record_coverage(
        temporary_store,
        date(2025, 2, 1),
        date(2025, 2, 28),
        "ERROR",
        "HTTP 429",
    )

    assert temporary_store.missing_ranges(
        "ticker", "price_daily", "AAPL", date(2025, 2, 1), date(2025, 2, 28)
    ) == [(date(2025, 2, 1), date(2025, 2, 28))]


def test_missing_ranges_handles_overlapping_ok_rows(temporary_store: Store) -> None:
    record_coverage(temporary_store, date(2025, 1, 2), date(2025, 1, 5), "OK")
    record_coverage(temporary_store, date(2025, 1, 4), date(2025, 1, 7), "OK")

    assert temporary_store.missing_ranges(
        "ticker", "price_daily", "AAPL", date(2025, 1, 1), date(2025, 1, 9)
    ) == [
        (date(2025, 1, 1), date(2025, 1, 1)),
        (date(2025, 1, 8), date(2025, 1, 9)),
    ]


def test_missing_ranges_merges_adjacent_error_and_unattempted_periods(
    temporary_store: Store,
) -> None:
    record_coverage(
        temporary_store,
        date(2025, 1, 3),
        date(2025, 1, 4),
        "ERROR",
        "Temporary failure",
    )

    assert temporary_store.missing_ranges(
        "ticker", "price_daily", "AAPL", date(2025, 1, 1), date(2025, 1, 6)
    ) == [(date(2025, 1, 1), date(2025, 1, 6))]


def test_missing_ranges_with_no_attempt_returns_entire_wanted_range(temporary_store: Store) -> None:
    assert temporary_store.missing_ranges(
        "ticker", "price_daily", "AAPL", date(2025, 1, 1), date(2025, 1, 31)
    ) == [(date(2025, 1, 1), date(2025, 1, 31))]


def test_purge_observations_requires_filters_and_can_purge_coverage(temporary_store: Store) -> None:
    run_id = temporary_store.begin_run("purge test")
    temporary_store.write_observations(observation_frame(), run_id)
    temporary_store.record_coverage(
        "ticker",
        "price_daily",
        "AAPL",
        "test",
        date(2025, 1, 1),
        date(2025, 1, 2),
        "OK",
        None,
        1,
        run_id,
    )
    counts = temporary_store.purge_observations(
        "price_daily", scope="ticker", key="AAPL", also_coverage=True
    )
    assert counts == {"observations": 1, "coverage": 1}


def test_query_observations_returns_only_values_that_were_written(temporary_store: Store) -> None:
    temporary_store.write_observations(observation_frame(), "run-1")

    result = temporary_store.query_observations(event_from=date(2025, 1, 1))
    assert result["value_num"].tolist() == [243.85]
    assert len(result) == 1


def test_forbidden_value_filling_patterns_are_absent_from_source() -> None:
    source_root = Path(__file__).parents[1] / "src" / "stockforecast"
    forbidden_patterns = ("fillna", "ffill", "bfill", "interpolate", ".pad(", "random")
    # AGENTS.md forbids fabricated or imputed values; only narrow, reviewed exceptions belong here.
    # The walk-forward code passes sklearn's fixed random_state seed (determinism); it
    # never draws random values into the data. The evaluation statistics draw seeded
    # bootstrap resamples and placebo permutations of realized values; nothing is stored.
    allowed_exceptions: dict[str, set[str]] = {
        "train/model_config.py": {"random"},
        "train/walk_forward.py": {"random"},
        "evaluate/stats.py": {"random"},
        # The visual report refits the example fold and draws its illustrative tree with
        # the configured random_state seeds (determinism); nothing is drawn into the data.
        "evaluate/visual/context.py": {"random"},
        "evaluate/visual/learning.py": {"random"},
    }
    violations: list[str] = []

    for source_file in source_root.rglob("*.py"):
        relative_path = source_file.relative_to(source_root)
        if relative_path.parts[0] == "asof":
            continue
        contents = source_file.read_text(encoding="utf-8").lower()
        allowed = allowed_exceptions.get(relative_path.as_posix(), set())
        for pattern in forbidden_patterns:
            if pattern in contents and pattern not in allowed:
                violations.append(f"{relative_path}: contains {pattern!r}")

    assert not violations, "Forbidden data-filling patterns found:\n" + "\n".join(violations)


def test_store_and_coverage_cli_commands_on_an_empty_temporary_store(
    temporary_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(settings=SimpleNamespace(data_dir=temporary_data_dir)),
    )

    init_result = runner.invoke(cli.app, ["store", "init"])
    info_result = runner.invoke(cli.app, ["store", "info"])
    report_result = runner.invoke(cli.app, ["report", "coverage"])

    assert init_result.exit_code == 0, init_result.stdout
    assert info_result.exit_code == 0, info_result.stdout
    assert "observations: 0" in info_result.stdout
    assert "coverage: 0" in info_result.stdout
    assert "fetch_runs: 0" in info_result.stdout
    assert report_result.exit_code == 0, report_result.stdout
    assert "No coverage records yet." in report_result.stdout


def test_old_coverage_table_is_rebuilt_to_allow_truncated(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    connection = duckdb.connect(str(data / "store.duckdb"))
    connection.execute(
        """
        CREATE TABLE coverage (
            scope VARCHAR NOT NULL, dataset VARCHAR NOT NULL, key VARCHAR NOT NULL,
            source VARCHAR NOT NULL, range_start DATE NOT NULL, range_end DATE NOT NULL,
            status VARCHAR NOT NULL CHECK (status IN ('OK', 'MISSING', 'ERROR')),
            reason VARCHAR, row_count BIGINT NOT NULL, fetched_at TIMESTAMP NOT NULL,
            run_id VARCHAR NOT NULL, CHECK (range_start <= range_end)
        )
        """
    )
    connection.execute(
        "INSERT INTO coverage VALUES ('ticker', 'news_company', 'AAPL', 'x', "
        "DATE '2025-01-01', DATE '2025-01-31', 'OK', NULL, 5, TIMESTAMP '2025-02-01', 'r0')"
    )
    connection.close()
    with Store(data) as store:
        store.record_coverage(
            "ticker", "news_company", "AAPL", "x", date(2025, 1, 2), date(2025, 1, 2),
            "TRUNCATED", "provider returned 250 items", 250, "r1",
        )
        rows = store.connection.execute(
            "SELECT status, row_count FROM coverage ORDER BY range_start"
        ).fetchall()
        segments = store.coverage_segments(
            "ticker", "news_company", "AAPL", date(2025, 1, 1), date(2025, 1, 3)
        )
        with pytest.raises(ValueError, match="reason is required"):
            store.record_coverage(
                "ticker", "news_company", "AAPL", "x", date(2025, 1, 3), date(2025, 1, 3),
                "TRUNCATED", None, 250, "r2",
            )
    assert rows == [("OK", 5), ("TRUNCATED", 250)]
    assert [segment[2] for segment in segments] == ["OK", "TRUNCATED", "OK"]
