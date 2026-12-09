from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.asof.report import (
    availability_none_summary,
    availability_report,
    default_availability_grid,
    parse_as_of,
)
from stockforecast.cli import app
from stockforecast.ingest.fred import FRED_DATASET, load_macro_series
from stockforecast.ingest.news import NEWS_DATASET
from stockforecast.store import Store

runner = CliRunner()


def test_parse_as_of_uses_grid_cutoff_for_bare_dates() -> None:
    assert parse_as_of("2023-10-20") == datetime(2023, 10, 20, 21, tzinfo=timezone.utc)
    assert parse_as_of("2023-10-20T18:00:00+03:00") == datetime(
        2023, 10, 20, 15, tzinfo=timezone.utc
    )


def _price(store: Store, event_day: date, available_day: date) -> None:
    store.write_observations(
        pd.DataFrame(
            [
                {
                    "scope": "ticker",
                    "dataset": "price_daily",
                    "key": "AAPL",
                    "field": "close",
                    "event_time": event_day,
                    "available_time": datetime.combine(
                        available_day, datetime.min.time(), tzinfo=timezone.utc
                    ).replace(hour=21),
                    "value_num": 100.0,
                    "value_text": None,
                    "source": "fixture_price_client",
                    "fetched_at": datetime.combine(
                        available_day, datetime.min.time(), tzinfo=timezone.utc
                    ).replace(hour=22),
                }
            ]
        ),
        "price-fixture",
    )


def _write_macro(
    store: Store,
    *,
    key: str,
    event_day: date,
    available_at: datetime,
    field: str | None = None,
) -> None:
    store.write_observations(
        pd.DataFrame(
            [
                {
                    "scope": "global",
                    "dataset": FRED_DATASET,
                    "key": key,
                    "field": field or key,
                    "event_time": event_day,
                    "available_time": available_at,
                    "value_num": 1.0,
                    "value_text": None,
                    "source": "fred",
                    "fetched_at": available_at,
                }
            ]
        ),
        "macro-fixture",
    )


def test_sep_vintage_uses_only_exact_configured_sep_ids(tmp_path: Path) -> None:
    september = datetime(2023, 9, 20, 23, 59, 59, tzinfo=timezone.utc)
    december = datetime(2023, 12, 13, 23, 59, 59, tzinfo=timezone.utc)
    sep_ids = {"FEDTARMD", "FEDTARMDLR", "FEDTARCTM", "FEDTARCTMLR"}
    with Store(tmp_path / "data") as store:
        for series_id in sorted(sep_ids):
            _write_macro(
                store,
                key=series_id,
                event_day=date(2024, 12, 31),
                available_at=september,
            )
            _write_macro(
                store,
                key=series_id,
                event_day=date(2024, 12, 31),
                available_at=december,
            )
        _write_macro(
            store,
            key="DFEDTARU",
            event_day=date(2023, 10, 19),
            available_at=datetime(2023, 10, 19, 23, 59, 59, tzinfo=timezone.utc),
        )
        _write_macro(
            store,
            key="DFEDTARU",
            event_day=date(2023, 12, 14),
            available_at=datetime(2023, 12, 14, 23, 59, 59, tzinfo=timezone.utc),
        )
        report = availability_report(
            store,
            "AAPL",
            [date(2023, 10, 20), date(2023, 12, 15)],
            configured_macro_series=load_macro_series(),
        )
    assert report.loc[0, "sep_latest_vintage"] == "2023-09-20 23:59:59"
    assert report.loc[0, "sep_age_days"] == 29.88
    assert report.loc[1, "sep_latest_vintage"] == "2023-12-13 23:59:59"
    assert report.loc[1, "sep_age_days"] == 1.88


def test_report_excludes_fred_meta_and_counts_distinct_news_ids(tmp_path: Path) -> None:
    published = datetime(2025, 1, 3, 12, tzinfo=timezone.utc)
    rows = []
    for field in ("headline:101", "body:101", "headline:102"):
        rows.append(
            {
                "scope": "ticker",
                "dataset": NEWS_DATASET,
                "key": "AAPL",
                "field": field,
                "event_time": date(2025, 1, 3),
                "available_time": published,
                "value_num": 1,
                "value_text": "{}",
                "source": "finnhub",
                "fetched_at": published,
            }
        )
    rows.append(
        {
            "scope": "global",
            "dataset": "fred_meta",
            "key": "DFF",
            "field": "meta",
            "event_time": date(2025, 1, 3),
            "available_time": published,
            "value_num": 1,
            "value_text": "{}",
            "source": "fred",
            "fetched_at": published,
        }
    )
    with Store(tmp_path / "data") as store:
        store.write_observations(pd.DataFrame(rows), "family-fixture")
        report = availability_report(store, "AAPL", [date(2025, 1, 3)])
    summary = availability_none_summary(report)
    assert report.loc[0, "news_count_4w"] == 2
    assert "dataset_fred_meta_visible_rows" not in report.columns
    assert "fred_meta" not in summary
    assert "news_company" not in summary
    assert list(summary).count("news") == 1


def test_availability_report_marks_family_none_before_first_visible_date(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _price(store, date(2025, 1, 3), date(2025, 1, 3))
        report = availability_report(
            store,
            "AAPL",
            [date(2024, 12, 27), date(2025, 1, 3)],
        )
    assert report.loc[0, "price_latest_trading_date"] == "NONE"
    assert report.loc[1, "price_latest_trading_date"] == "2025-01-03"


def test_availability_report_csv_has_one_row_per_selected_grid_date(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    with Store(data_dir):
        pass
    config = SimpleNamespace(
        settings=SimpleNamespace(
            data_dir=data_dir,
            warmup_weeks=4,
            window_weeks=4,
        ),
        tickers=[SimpleNamespace(ticker="AAPL", sector_etf="XLK")],
    )

    monkeypatch.setattr(cli, "load_settings", lambda: config)
    csv_path = tmp_path / "availability.csv"
    result = runner.invoke(
        app,
        [
            "report",
            "availability",
            "AAPL",
            "--step-weeks",
            "2",
            "--csv",
            str(csv_path),
        ],
    )
    assert result.exit_code == 0, result.output
    csv_frame = pd.read_csv(csv_path)
    grid = default_availability_grid(date.today(), 4, 4, 2)
    assert len(csv_frame) == len(grid) == 4
    assert csv_frame["grid_date"].tolist() == [day.isoformat() for day in grid]
    assert "NONE grid dates by family" in result.stdout
