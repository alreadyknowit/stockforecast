from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from stockforecast.asof import latest_known, ledger_status, visible_observations
from stockforecast.calendar_utils import grid_as_of
from stockforecast.store import Store


def _write(
    store: Store,
    *,
    field: str = "value",
    event_time: date = date(2025, 1, 1),
    available_time: datetime = datetime(2025, 1, 2, tzinfo=timezone.utc),
    value: float = 1.0,
    scope: str = "global",
    dataset: str = "macro_series",
    key: str = "SERIES",
) -> None:
    store.write_observations(
        pd.DataFrame(
            [
                {
                    "scope": scope,
                    "dataset": dataset,
                    "key": key,
                    "field": field,
                    "event_time": event_time,
                    "available_time": available_time,
                    "value_num": value,
                    "value_text": None,
                    "source": "fixture",
                    "fetched_at": available_time,
                }
            ]
        ),
        "fixture-run",
    )


def test_time_travel_invariance_with_later_rows_and_vintages(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(store, available_time=datetime(2025, 1, 2, tzinfo=timezone.utc))
        cutoff = datetime(2025, 1, 3, tzinfo=timezone.utc)
        before = visible_observations(store, cutoff).to_csv(index=False).encode()
        _write(
            store,
            available_time=datetime(2025, 1, 4, tzinfo=timezone.utc),
            value=2.0,
        )
        _write(
            store,
            field="other",
            event_time=date(2025, 1, 2),
            available_time=datetime(2025, 1, 5, tzinfo=timezone.utc),
            value=3.0,
        )
        after = visible_observations(store, cutoff).to_csv(index=False).encode()
    assert before == after


def test_each_observation_uses_latest_vintage_and_unchanged_sep_keeps_old_vintage(
    tmp_path: Path,
) -> None:
    with Store(tmp_path / "data") as store:
        old_release = datetime(2025, 3, 19, 23, 59, 59, tzinfo=timezone.utc)
        revised_release = datetime(2025, 6, 18, 23, 59, 59, tzinfo=timezone.utc)
        _write(
            store,
            field="CPI",
            event_time=date(2025, 2, 1),
            available_time=old_release,
            value=100,
        )
        _write(
            store,
            field="CPI",
            event_time=date(2025, 2, 1),
            available_time=revised_release,
            value=101,
        )
        _write(
            store,
            field="FEDTARMD:2025",
            event_time=date(2025, 12, 31),
            available_time=old_release,
            value=3.9,
        )
        _write(
            store,
            field="FEDTARMD:2026",
            event_time=date(2026, 12, 31),
            available_time=old_release,
            value=3.4,
        )
        _write(
            store,
            field="FEDTARMD:2026",
            event_time=date(2026, 12, 31),
            available_time=revised_release,
            value=3.2,
        )
        before = visible_observations(store, datetime(2025, 4, 1, tzinfo=timezone.utc), field="CPI")
        after = visible_observations(store, datetime(2025, 7, 1, tzinfo=timezone.utc), field="CPI")
        sep = visible_observations(
            store,
            datetime(2025, 7, 1, tzinfo=timezone.utc),
            field_prefix="FEDTARMD:",
        ).set_index("field")
    assert before.iloc[0].value_num == 100
    assert after.iloc[0].value_num == 101
    assert sep.loc["FEDTARMD:2025", "available_time"] == pd.Timestamp(old_release).tz_localize(None)
    assert sep.loc["FEDTARMD:2026", "value_num"] == 3.2


def test_available_time_boundary_is_inclusive(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        available = datetime(2025, 1, 2, 21, tzinfo=timezone.utc)
        _write(store, available_time=available)
        exactly = visible_observations(store, available)
        earlier = visible_observations(store, datetime(2025, 1, 2, 20, 59, 59, tzinfo=timezone.utc))
    assert len(exactly) == 1
    assert earlier.empty


def test_grid_cutoff_keeps_price_and_excludes_late_macro(tmp_path: Path) -> None:
    friday = date(2025, 1, 3)
    cutoff = grid_as_of(friday)
    with Store(tmp_path / "data") as store:
        _write(
            store,
            scope="ticker",
            dataset="price_daily",
            key="AAPL",
            field="close",
            event_time=friday,
            available_time=cutoff,
        )
        _write(
            store,
            field="MACRO",
            available_time=datetime(2025, 1, 3, 23, 59, 59, tzinfo=timezone.utc),
        )
        price = visible_observations(store, cutoff, scope="ticker", dataset="price_daily")
        macro = visible_observations(store, cutoff, field="MACRO")
    assert len(price) == 1
    assert macro.empty


def test_future_event_time_remains_visible_when_available(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(
            store,
            field="projection",
            event_time=date(2029, 1, 1),
            available_time=datetime(2025, 1, 2, tzinfo=timezone.utc),
        )
        visible = visible_observations(store, datetime(2025, 1, 3, tzinfo=timezone.utc))
    assert pd.Timestamp(visible.loc[0, "event_time"]).date() == date(2029, 1, 1)


def test_latest_known_age_and_empty_result_do_not_create_rows(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(
            store,
            available_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
            event_time=date(2024, 12, 1),
        )
        known = latest_known(
            store, datetime(2025, 1, 3, tzinfo=timezone.utc), "global", "macro_series", "SERIES"
        )
        empty = latest_known(
            store, datetime(2024, 12, 31, tzinfo=timezone.utc), "global", "macro_series", "SERIES"
        )
    assert len(known) == 1
    assert known.loc[0, "age_days"] == 2
    assert empty.empty


def test_ledger_status_reports_missing_reason_and_unattempted_ranges(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        run_id = store.begin_run("coverage fixture")
        store.record_coverage(
            "global",
            "macro_series",
            "SERIES",
            "fixture",
            date(2025, 1, 2),
            date(2025, 1, 3),
            "MISSING",
            "No published values",
            0,
            run_id,
        )
        status = ledger_status(
            store, "global", "macro_series", "SERIES", date(2025, 1, 1), date(2025, 1, 4)
        )
    assert [(item.start, item.end, item.status) for item in status] == [
        (date(2025, 1, 1), date(2025, 1, 1), "NEVER_ATTEMPTED"),
        (date(2025, 1, 2), date(2025, 1, 3), "MISSING"),
        (date(2025, 1, 4), date(2025, 1, 4), "NEVER_ATTEMPTED"),
    ]
    assert status[1].reason == "No published values"


def test_model_directories_must_use_asof_package() -> None:
    blocked_paths = (
        Path("src/stockforecast/features"),
        Path("src/stockforecast/train"),
        Path("src/stockforecast/models"),
        Path("src/stockforecast/evaluate"),
        Path("src/stockforecast/infer"),
    )
    violations = []
    for directory in blocked_paths:
        if not directory.exists():
            continue
        for path in directory.rglob("*.py"):
            contents = path.read_text(encoding="utf-8")
            if "query_observations(" in contents:
                violations.append(f"{path}: query_observations")
            if re_search_duckdb_open(contents):
                violations.append(f"{path}: direct DuckDB access")
    assert not violations, "\n".join(violations)


def re_search_duckdb_open(contents: str) -> bool:
    import re

    return bool(
        re.search(r"duckdb\s*\.\s*connect\s*\(", contents)
        or re.search(r"connect\s*\([^\n]*\.duckdb", contents, re.IGNORECASE)
        or re.search(r"store\.duckdb", contents, re.IGNORECASE)
    )
