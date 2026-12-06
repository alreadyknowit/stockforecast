from datetime import date, timedelta

from stockforecast.calendar_utils import gradeable_until, last_complete_friday, weekly_grid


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
