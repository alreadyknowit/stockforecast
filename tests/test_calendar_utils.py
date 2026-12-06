from datetime import date, timedelta

import pandas as pd

from stockforecast.calendar_utils import (
    gradeable_until,
    grid_trading_date,
    last_complete_friday,
    trading_days,
    weekly_grid,
)
from stockforecast.store import Store


def test_weekly_grid_dates_and_phases() -> None:
    today = date(2026, 12, 6)
    grid = weekly_grid(today, warmup_weeks=60, window_weeks=104)

    assert last_complete_friday(today) == date(2026, 12, 4)
    assert len(grid) == 164
    assert grid[0].date == date(2023, 10, 20)
    assert grid[59].date == date(2024, 12, 6)
    assert grid[60].date == date(2024, 12, 13)
    assert grid[-1].date == date(2026, 12, 4)
    assert all(item.phase == "warmup" for item in grid[:60])
    assert all(item.phase == "window" for item in grid[60:])


def test_gradeable_until_excludes_exactly_horizon_grid_dates() -> None:
    today = date(2026, 12, 6)
    horizon = 12
    grid = weekly_grid(today, warmup_weeks=60, window_weeks=104)
    cutoff = gradeable_until(today, horizon)
    gradeable = [item for item in grid if item.date <= cutoff]

    assert cutoff == date(2026, 9, 11)
    assert len(grid) - len(gradeable) == horizon
    assert grid[-horizon - 1].date + timedelta(weeks=horizon) == last_complete_friday(today)


def test_good_friday_maps_to_previous_real_spy_trading_day(tmp_path) -> None:
    with Store(tmp_path / "data") as store:
        run_id = store.begin_run("test")
        days = [date(2026, 4, 2), date(2026, 4, 6)]
        rows = [
            {
                "scope": "global",
                "dataset": "price_daily",
                "key": "SPY",
                "field": "close",
                "event_time": day,
                "available_time": pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=21),
                "value_num": 500.0,
                "value_text": None,
                "source": "yfinance",
                "fetched_at": pd.Timestamp("2026-04-07T00:00:00Z"),
            }
            for day in days
        ]
        store.write_observations(pd.DataFrame(rows), run_id)
        store.record_coverage(
            scope="global",
            dataset="price_daily",
            key="SPY",
            source="yfinance",
            range_start=date(2026, 4, 1),
            range_end=date(2026, 4, 6),
            status="OK",
            reason=None,
            row_count=2,
            run_id=run_id,
        )
        store.end_run(run_id)

        calendar = trading_days(store, date(2026, 4, 1), date(2026, 4, 6))

    assert calendar == days
    assert grid_trading_date(date(2026, 4, 3), calendar) == date(2026, 4, 2)


def test_trading_days_requires_full_spy_coverage(tmp_path) -> None:
    with Store(tmp_path / "data") as store:
        try:
            trading_days(store, date(2026, 4, 1), date(2026, 4, 6))
        except ValueError as error:
            assert "run `stockforecast fetch prices` first" in str(error)
        else:
            raise AssertionError("expected a clear SPY coverage error")
