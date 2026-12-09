"""Modeling dataset tests on small, clearly named fixtures (no network, never the real store)."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from stockforecast.calendar_utils import grid_as_of
from stockforecast.features.registry import feature_registry, load_feature_config
from stockforecast.features.types import XS_MODULE, FeatureSpec
from stockforecast.settings import ProjectSettings, TickerConfig
from stockforecast.store import Store
from stockforecast.train.dataset import (
    DatasetError,
    build_dataset,
    feature_columns,
    leak_check,
    load_latest,
    write_dataset,
)
from stockforecast.train.model_config import (
    ModelConfig,
    TierThresholds,
    feature_groups,
    load_model_config,
    validate_module_groups,
)
from stockforecast.train.target import MISSING, OK, PENDING, PriceSeries, compute_target
from stockforecast.train.tiers import feature_tiers

FETCHED = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
LATE = datetime(2026, 1, 1, 21, tzinfo=timezone.utc)
LABOR_DAY_2025 = date(2025, 9, 1)


def _weekdays(start: date, end: date, holidays: tuple[date, ...] = ()) -> list[date]:
    days = []
    day = start
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            days.append(day)
        day += timedelta(days=1)
    return days


def _series(symbol: str, prices: dict[date, float], closes: dict[date, float] | None = None):
    series = PriceSeries(symbol)
    series.adj_close = dict(prices)
    series.close = dict(closes if closes is not None else prices)
    series.fetched_at = {day: FETCHED for day in prices}
    return series


def _calendar() -> list[date]:
    return _weekdays(date(2025, 6, 2), date(2025, 9, 30), holidays=(LABOR_DAY_2025,))


# --------------------------------------------------------------------------- target arithmetic


def test_holiday_week_averages_the_four_trading_days() -> None:
    days = _calendar()
    grid_date = date(2025, 6, 13)  # + 12 weeks = Friday 2025-09-05 (Labor Day week)
    target_days = [date(2025, 9, 2), date(2025, 9, 3), date(2025, 9, 4), date(2025, 9, 5)]
    stock = {day: 100.0 for day in days}
    stock.update(zip(target_days, [110.0, 112.0, 114.0, 116.0], strict=True))
    spy = {day: 200.0 for day in days}
    spy.update({day: 210.0 for day in target_days})
    sector = {day: 50.0 for day in days}
    sector.update({day: 55.0 for day in target_days})

    row = compute_target(
        grid_date, 12, _series("FIXT", stock), _series("SPY", spy), _series("XLF", sector), LATE
    )

    assert row["label_status"] == OK
    assert row["base_day"] == grid_date
    assert row["target_days"] == target_days
    assert row["target_week_start"] == date(2025, 9, 1)
    assert row["avg_adj_close"] == pytest.approx(113.0)
    assert row["y_total"] == pytest.approx(math.log(1.13))
    assert row["y_spy"] == pytest.approx(math.log(1.05))
    assert row["y_sector"] == pytest.approx(math.log(1.10))
    assert row["y_excess"] == pytest.approx(math.log(1.13) - math.log(1.05))
    assert row["y_sector_excess"] == pytest.approx(math.log(1.13) - math.log(1.10))
    assert row["label_available_time"] == grid_as_of(date(2025, 9, 5))


def test_one_missing_stock_price_in_target_week_makes_all_targets_missing() -> None:
    days = _calendar()
    stock = {day: 100.0 for day in days if day != date(2025, 9, 17)}
    row = compute_target(
        date(2025, 6, 27),
        12,
        _series("FIXT", stock),
        _series("SPY", {day: 200.0 for day in days}),
        _series("XLF", {day: 50.0 for day in days}),
        LATE,
    )
    assert row["label_status"] == MISSING
    assert "2025-09-17" in row["label_reason"]
    assert all(row[name] is None for name in ("y_total", "y_spy", "y_sector", "y_excess"))
    assert row["y_sector_excess"] is None and row["avg_adj_close"] is None


def test_base_day_falls_back_to_thursday_when_friday_is_a_holiday() -> None:
    good_friday = date(2025, 4, 18)
    days = _weekdays(date(2025, 4, 1), date(2025, 7, 31), holidays=(good_friday,))
    prices = {day: 100.0 for day in days}
    row = compute_target(
        good_friday, 12, _series("FIXT", prices), _series("SPY", prices), None, LATE
    )
    assert row["base_day"] == date(2025, 4, 17)
    assert all(day > row["base_day"] for day in row["target_days"])
    assert row["label_status"] == OK and row["sector_label_status"] == MISSING


def test_rows_after_the_latest_price_are_pending_without_targets() -> None:
    days = _calendar()
    prices = {day: 100.0 for day in days}
    latest = datetime.combine(date(2025, 9, 12), time(21), tzinfo=timezone.utc)
    row = compute_target(
        date(2025, 6, 27), 12, _series("FIXT", prices), _series("SPY", prices), None, latest
    )
    assert row["label_status"] == PENDING
    assert row["y_total"] is None and row["target_days"] is None
    assert row["base_day"] == date(2025, 6, 27) and row["base_close"] == 100.0


def test_dividend_inside_horizon_gives_total_return() -> None:
    days = _calendar()
    ex_date = date(2025, 8, 1)
    dividend = 2.0
    raw = {day: (100.0 if day < ex_date else 98.0) for day in days}
    target_week = _weekdays(date(2025, 9, 15), date(2025, 9, 19))
    raw.update({day: 105.0 for day in target_week})
    # Provider adjustment: closes before the ex-date scale by (1 - dividend / prior close).
    factor = 1.0 - dividend / 100.0
    adj = {day: value * factor if day < ex_date else value for day, value in raw.items()}
    row = compute_target(
        date(2025, 6, 27),
        12,
        _series("FIXT", adj, raw),
        _series("SPY", {day: 1.0 for day in days}),
        None,
        LATE,
    )
    shares_after_reinvesting = 1.0 + dividend / 98.0
    hand_total_return = shares_after_reinvesting * 105.0 / 100.0
    assert row["y_total"] == pytest.approx(math.log(hand_total_return))
    assert row["base_close"] == 100.0  # raw close stays raw for the price forecast


def test_split_inside_horizon_does_not_create_a_jump() -> None:
    days = _calendar()
    split_day = date(2025, 8, 4)
    raw = {day: (100.0 if day < split_day else 50.0) for day in days}  # 2-for-1 split
    adj = {day: 50.0 for day in days}  # split-adjusted basis
    row = compute_target(
        date(2025, 6, 27),
        12,
        _series("FIXT", adj, raw),
        _series("SPY", {day: 1.0 for day in days}),
        None,
        LATE,
    )
    assert row["y_total"] == pytest.approx(0.0)
    assert row["base_close"] == 100.0


def test_adj_close_from_different_fetches_is_missing() -> None:
    days = _calendar()
    stock = _series("FIXT", {day: 100.0 for day in days})
    stock.fetched_at[date(2025, 9, 19)] = FETCHED + timedelta(days=30)
    row = compute_target(
        date(2025, 6, 27), 12, stock, _series("SPY", {day: 1.0 for day in days}), None, LATE
    )
    assert row["label_status"] == MISSING
    assert "different fetches" in row["label_reason"]


# --------------------------------------------------------------------------- tiers and groups


def test_feature_tiers_boundaries_are_inclusive() -> None:
    frame = pd.DataFrame(
        {
            "none_missing": [1.0] * 10,
            "ten_pct": [None] + [1.0] * 9,
            "twenty_pct": [None] * 2 + [1.0] * 8,
            "forty_pct": [None] * 4 + [1.0] * 6,
            "fifty_pct": [None] * 5 + [1.0] * 5,
        }
    )
    tiers = feature_tiers(frame, thresholds=TierThresholds(core_max_missing=0.10,
                                                           flagged_max_missing=0.40))
    assert {name: info["tier"] for name, info in tiers.items()} == {
        "none_missing": "core",
        "ten_pct": "core",
        "twenty_pct": "flagged",
        "forty_pct": "flagged",
        "fifty_pct": "experimental",
    }
    assert tiers["forty_pct"]["missing_share"] == pytest.approx(0.4)
    assert feature_tiers(frame.iloc[0:0], ["ten_pct"])["ten_pct"]["tier"] == "experimental"


def test_every_registry_module_maps_to_exactly_one_group() -> None:
    registry = feature_registry(load_feature_config())
    config = load_model_config()
    module_to_group = validate_module_groups(config.module_groups, registry)
    modules = {spec.module for spec in registry.values()} - {XS_MODULE}
    assert set(module_to_group) == modules
    membership = [m for members in config.module_groups.values() for m in members]
    assert sorted(membership) == sorted(set(membership))
    groups = feature_groups(registry, module_to_group)
    assert set(groups) == set(registry)
    assert groups["xs_rank__ret_4w"] == "price"


def test_module_group_validation_rejects_duplicates_and_gaps() -> None:
    registry = feature_registry(load_feature_config())
    groups = dict(load_model_config().module_groups)
    with pytest.raises(ValueError, match="more than one group"):
        validate_module_groups({**groups, "extra": ["news"]}, registry)
    gappy = {name: modules for name, modules in groups.items() if name != "news"}
    with pytest.raises(ValueError, match="news belongs to no group"):
        validate_module_groups(gappy, registry)


# --------------------------------------------------------------------------- builder


TICKER = "FIXT"
TINY_REGISTRY = {
    "f_tech": FeatureSpec("f_tech", "technical", "fixture", 1, ("price_daily",), False, False),
    "f_macro": FeatureSpec("f_macro", "macro", "fixture", 1, ("fred",), False, False),
}
TINY_CONFIG = ModelConfig(
    tiers=TierThresholds(), module_groups={"price": ["technical"], "regime": ["macro"]}
)
TODAY = date(2025, 3, 7)
GRID = [date(2025, 2, 14), date(2025, 2, 21), date(2025, 2, 28), date(2025, 3, 7)]


def _settings() -> ProjectSettings:
    return ProjectSettings(
        window_weeks=3,
        warmup_weeks=1,
        horizon_weeks=2,
        data_dir=Path("unused"),
        models_dir=Path("unused"),
        lag_weeks_for_weight_learning=0,
    )


def _price_rows(scope: str, key: str, days: list[date], value: float) -> list[dict]:
    rows = []
    for day in days:
        for field in ("close", "adj_close"):
            rows.append(
                {
                    "scope": scope,
                    "dataset": "price_daily",
                    "key": key,
                    "field": field,
                    "event_time": day,
                    "available_time": datetime.combine(day, time(21), tzinfo=timezone.utc),
                    "value_num": value + day.toordinal() % 7,
                    "value_text": None,
                    "source": "test_fixture",
                    "fetched_at": datetime(2025, 3, 8, tzinfo=timezone.utc),
                }
            )
    return rows


def _fixture_store(tmp_path: Path, skip: date | None = None) -> Store:
    store = Store(tmp_path / "fixture_store")
    days = _weekdays(date(2025, 2, 3), TODAY)
    rows = (
        _price_rows("global", "SPY", days, 500.0)
        + _price_rows("ticker", TICKER, days, 100.0)
        + _price_rows("sector", "XLF", days, 40.0)
    )
    store.write_observations(pd.DataFrame(rows, dtype=object), "fixture-run")
    run_id = store.begin_run("fixture coverage")
    store.record_coverage(
        "global", "price_daily", "SPY", "test_fixture", days[0], TODAY, "OK", None, 1, run_id
    )
    computed = datetime(2025, 3, 8, tzinfo=timezone.utc)
    for index, grid_date in enumerate(GRID):
        if grid_date == skip:
            continue
        cutoff = grid_as_of(grid_date)
        tech_missing = index == 0
        store.replace_feature_values(
            TICKER,
            cutoff,
            [
                {
                    "grid_date": grid_date,
                    "computed_at": computed,
                    "run_id": "fixture",
                    "feature": "f_tech",
                    "module": "technical",
                    "value": None if tech_missing else float(index),
                    "status": "MISSING" if tech_missing else "OK",
                    "reason": "need history" if tech_missing else None,
                }
            ],
        )
        store.replace_feature_values(
            "*",
            cutoff,
            [
                {
                    "grid_date": grid_date,
                    "computed_at": computed,
                    "run_id": "fixture",
                    "feature": "f_macro",
                    "module": "macro",
                    "value": 0.5,
                    "status": "OK",
                    "reason": None,
                }
            ],
        )
    return store


def _build(store: Store, tmp_path: Path):
    return build_dataset(
        store,
        [TickerConfig(ticker=TICKER, sector="Financials", sector_etf="XLF")],
        _settings(),
        TINY_CONFIG,
        TINY_REGISTRY,
        TODAY,
        Path(__file__).resolve().parents[1] / "configs",
        built_at=datetime(2025, 3, 8, 12, tzinfo=timezone.utc),
    )


def test_dataset_rows_cover_grid_and_last_horizon_weeks_are_pending(tmp_path: Path) -> None:
    with _fixture_store(tmp_path) as store:
        build = _build(store, tmp_path)
    frame = build.frame
    assert list(frame["grid_date"]) == GRID
    assert list(frame["phase"]) == ["warmup", "window", "window", "window"]
    assert list(frame["label_status"]) == [OK, OK, PENDING, PENDING]
    assert frame["f_tech"].isna().tolist() == [True, False, False, False]
    assert frame["f_macro"].tolist() == [0.5] * 4
    # f_tech and f_macro are both core over the window rows.
    assert frame["integrity_score"].tolist() == [0.5, 1.0, 1.0, 1.0]
    assert build.manifest["rows"]["by_label_status"] == {"OK": 2, "PENDING": 2}
    assert build.manifest["features"]["f_tech"]["tier_window"] == "core"

    paths = write_dataset(build, tmp_path / "data")
    loaded = load_latest(tmp_path / "data")
    assert loaded.paths["dataset"] == paths["dataset"]
    ticker_features, global_features = feature_columns(TINY_REGISTRY)
    latest = datetime.combine(TODAY, time(21), tzinfo=timezone.utc)
    result = leak_check(
        loaded.frame, loaded.status, 2, latest, ticker_features, global_features
    )
    assert result["violations"] == []
    assert result["counts"]["pending_rows_checked"] == 2

    tampered = loaded.status.copy()
    tampered.loc[tampered["feature"] == "f_tech", "as_of"] = pd.Timestamp("2030-01-01")
    result = leak_check(loaded.frame, tampered, 2, latest, ticker_features, global_features)
    assert len(result["violations"]) == 4


def test_missing_feature_rows_fail_with_the_pairs_listed(tmp_path: Path) -> None:
    with _fixture_store(tmp_path, skip=date(2025, 2, 21)) as store:
        with pytest.raises(DatasetError) as error:
            _build(store, tmp_path)
    message = str(error.value)
    assert f"({TICKER}, 2025-02-21)" in message
    assert "(*, 2025-02-21)" in message
