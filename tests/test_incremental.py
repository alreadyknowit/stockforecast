"""Incremental feature builds (Prompt 16) and the expanding grid."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from stockforecast.calendar_utils import grid_as_of, grid_lengths, project_grid
from stockforecast.evaluate.module_report import EARLY_WINDOW, evaluation_frame
from stockforecast.features.incremental import plan_cross_section, plan_feature_build
from stockforecast.settings import ProjectSettings
from stockforecast.store import Store

HASH = "hash-current"
COMPUTED = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
CONFIG_EDIT = datetime(2025, 12, 1)  # naive UTC, before COMPUTED
DAYS = [date(2025, 12, 5), date(2025, 12, 12), date(2025, 12, 19)]
GRID = [(day, grid_as_of(day)) for day in DAYS]
TICKERS = [
    SimpleNamespace(ticker="AAA", sector="Tech", sector_etf="XLK"),
    SimpleNamespace(ticker="BBB", sector="Energy", sector_etf="XLE"),
]


def _rows(day: date, computed: datetime, module: str = "technical") -> list[dict]:
    return [
        {
            "grid_date": day, "computed_at": computed, "run_id": "fixture",
            "feature": f"f_{module}", "module": module, "value": 1.0, "status": "OK",
            "reason": None,
        }
    ]


def _store_features(store: Store, config_hash: str | None = HASH) -> None:
    for ticker in TICKERS:
        for day, cutoff in GRID:
            store.replace_feature_values(ticker.ticker, cutoff, _rows(day, COMPUTED), config_hash)


def _observation(store: Store, key: str, available: datetime, fetched: datetime,
                 scope: str = "ticker") -> None:
    store.write_observations(
        pd.DataFrame(
            [
                {
                    "scope": scope, "dataset": "price_daily", "key": key, "field": "close",
                    "event_time": available.date(), "available_time": available,
                    "value_num": 10.0, "value_text": None, "source": "fixture",
                    "fetched_at": fetched,
                }
            ]
        ),
        "run-late",
    )


def _plan(store: Store, **kwargs):
    return plan_feature_build(
        store, TICKERS, GRID, {"technical"}, kwargs.pop("config_hash", HASH),
        kwargs.pop("config_mtime", CONFIG_EDIT), **kwargs,
    )


def test_late_observation_recomputes_exactly_the_affected_as_of_rows(tmp_path: Path) -> None:
    with Store(tmp_path) as store:
        _store_features(store)
        # AAA history that was visible on 2025-12-10 but only fetched after the build.
        _observation(store, "AAA", datetime(2025, 12, 10, 21, tzinfo=timezone.utc),
                     COMPUTED + timedelta(days=1))
        plan = _plan(store)
    assert plan.work == {"AAA": GRID[1:]}  # 12-12 and 12-19 see it; 12-05 does not
    assert plan.recomputed == {"late_data": 2}
    assert plan.skipped == 4 and plan.new == 0  # AAA 12-05 and every BBB row
    assert "BBB" not in plan.work
    assert plan.summary_line() == "Incremental: skipped=4 recomputed=2 (late_data=2) new=0"


def test_observation_fetched_before_the_build_or_visible_later_is_ignored(tmp_path: Path) -> None:
    with Store(tmp_path) as store:
        _store_features(store)
        _observation(store, "AAA", datetime(2025, 12, 10, 21, tzinfo=timezone.utc),
                     COMPUTED - timedelta(hours=1))
        _observation(store, "AAA", datetime(2026, 1, 2, 21, tzinfo=timezone.utc),
                     COMPUTED + timedelta(days=1))
        plan = _plan(store)
    assert plan.work == {} and plan.skipped == 6


def test_sector_etf_and_global_arrivals_reach_the_right_tickers(tmp_path: Path) -> None:
    with Store(tmp_path) as store:
        _store_features(store)
        _observation(store, "XLE", datetime(2025, 12, 17, 21, tzinfo=timezone.utc),
                     COMPUTED + timedelta(days=1), scope="sector")
        plan = _plan(store)
        assert plan.work == {"BBB": GRID[2:]}
        _observation(store, "SPY", datetime(2025, 12, 1, 21, tzinfo=timezone.utc),
                     COMPUTED + timedelta(days=2), scope="global")
        plan = _plan(store)
    assert plan.work == {"AAA": GRID, "BBB": GRID}


def test_new_tickers_config_changes_full_and_legacy_rows(tmp_path: Path) -> None:
    with Store(tmp_path) as store:
        _store_features(store)
        extra = [*TICKERS, SimpleNamespace(ticker="CCC", sector="Tech", sector_etf="XLK")]
        plan = plan_feature_build(store, extra, GRID, {"technical"}, HASH, CONFIG_EDIT)
        assert plan.work == {"CCC": GRID} and plan.new == 3 and plan.skipped == 6
        assert _plan(store, config_hash="hash-edited").recomputed == {"config": 6}
        assert _plan(store, full=True).recomputed == {"full": 6}
        # A selected module that is not stored yet makes the row new.
        plan = plan_feature_build(store, TICKERS, GRID, {"technical", "events"}, HASH, CONFIG_EDIT)
        assert plan.new == 6
    with Store(tmp_path / "legacy") as store:
        _store_features(store, config_hash=None)
        plan = _plan(store)  # config last edited before computed_at: adopt, no work
        assert plan.work == {} and sorted(plan.adopt) == ["AAA", "BBB"]
        assert store.stamp_feature_config_hash(
            [("AAA", GRID[0][1])], {"technical"}, HASH
        ) == 1
        later_edit = datetime(2026, 2, 1)
        assert _plan(store, config_mtime=later_edit).recomputed == {"config": 5}


def test_xs_as_of_recomputed_only_after_a_base_recompute(tmp_path: Path) -> None:
    with Store(tmp_path) as store:
        _store_features(store)
        plan = plan_cross_section(store, ["AAA", "BBB"], {"technical"}, HASH, CONFIG_EDIT)
        assert plan.new == 3 and len(plan.as_ofs) == 3
        later = COMPUTED + timedelta(hours=1)
        for day, cutoff in GRID:
            for ticker in ("AAA", "BBB"):
                store.replace_feature_values(ticker, cutoff, _rows(day, later, "xs"), HASH)
        plan = plan_cross_section(store, ["AAA", "BBB"], {"technical"}, HASH, CONFIG_EDIT)
        assert plan.as_ofs == [] and plan.skipped == 3
        store.replace_feature_values(
            "AAA", GRID[1][1], _rows(DAYS[1], later + timedelta(hours=1)), HASH
        )
        plan = plan_cross_section(store, ["AAA", "BBB"], {"technical"}, HASH, CONFIG_EDIT)
        assert plan.as_ofs == [GRID[1][1].replace(tzinfo=None)]
        assert plan.recomputed == {"base_recomputed": 1}
        # BBB left the universe: its stale xs rows make every as_of recompute.
        plan = plan_cross_section(store, ["AAA"], {"technical"}, HASH, CONFIG_EDIT)
        assert plan.recomputed["universe"] == 2
        assert store.delete_xs_rows_outside(GRID[0][1], ["AAA"]) == 1


# --------------------------------------------------------------------------- grid


def _grid_settings(mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        grid_mode=mode, grid_start=date(2023, 10, 27), warmup_weeks=60, window_weeks=104
    )


def test_expanding_grid_equals_rolling_today_and_keeps_its_start_later() -> None:
    today = date(2026, 12, 11)
    expanding, rolling = _grid_settings("expanding"), _grid_settings("rolling")
    assert grid_lengths(expanding, today) == grid_lengths(rolling, today) == (60, 104)
    assert project_grid(expanding, today) == project_grid(rolling, today)

    later = date(2027, 1, 2)  # three more Fridays
    grown = project_grid(expanding, later)
    moved = project_grid(rolling, later)
    assert grown[0].date == date(2023, 10, 27) and len(grown) == 167
    assert sum(week.phase == "warmup" for week in grown) == 60
    assert sum(week.phase == "window" for week in grown) == 107
    assert moved[0].date == date(2023, 11, 17) and len(moved) == 164
    assert grown[-1].date == moved[-1].date == date(2027, 1, 1)
    # Settings objects without grid_mode (older callers) keep the rolling grid.
    plain = SimpleNamespace(warmup_weeks=2, window_weeks=3)
    assert grid_lengths(plain, later) == (2, 3)


def test_settings_validate_the_grid_fields() -> None:
    base = dict(window_weeks=4, warmup_weeks=1, horizon_weeks=2, data_dir=Path("d"),
                models_dir=Path("m"), lag_weeks_for_weight_learning=0)
    assert ProjectSettings(**base, grid_start=date(2023, 10, 27)).grid_mode == "expanding"
    assert ProjectSettings(**base, grid_mode="rolling").grid_start is None
    with pytest.raises(ValidationError, match="needs grid_start"):
        ProjectSettings(**base)
    with pytest.raises(ValidationError, match="must be a Friday"):
        ProjectSettings(**base, grid_start=date(2023, 10, 26))


def test_evaluation_phase_window_uses_the_last_window_weeks() -> None:
    days = [date(2024, 1, 5) + timedelta(weeks=i) for i in range(8)]
    frame = pd.DataFrame(
        {"grid_date": days, "phase": ["warmup"] * 2 + ["window"] * 6, "ticker": "AAA"}
    )
    relabeled, phase, note = evaluation_frame(frame, "window", 4)
    assert phase == "window" and "last 4 of 6" in note
    assert list(relabeled["phase"]) == ["warmup"] * 2 + [EARLY_WINDOW] * 2 + ["window"] * 4
    everything, phase, _ = evaluation_frame(frame, "all-window", 4)
    assert phase == "window" and (everything["phase"] == "window").sum() == 6
    same, _, _ = evaluation_frame(frame, "window", 6)  # rolling: identical frame
    assert (same["phase"] == "window").sum() == 6


def test_build_cross_section_matches_more_than_twenty_aware_cutoffs(tmp_path: Path) -> None:
    # The incremental plan passes UTC-aware cutoffs; above 20 of them the stored
    # (UTC-naive) as_of values were compared unnormalized and matched nothing.
    from stockforecast.features.build import build_cross_section, xs_base_features
    from stockforecast.features.service import FeatureService

    days = [date(2025, 1, 3) + timedelta(weeks=i) for i in range(25)]
    with Store(tmp_path) as store:
        service = FeatureService(store)
        feature = sorted(xs_base_features(service, {"technical"}))[0]
        for ticker in ("AAA", "BBB"):
            for day in days:
                rows = _rows(day, COMPUTED)
                rows[0]["feature"] = feature
                store.replace_feature_values(ticker, grid_as_of(day), rows, HASH)
        cutoffs = [grid_as_of(day).replace(tzinfo=timezone.utc) for day in days]
        result = build_cross_section(
            store, service, {"AAA": "Tech", "BBB": "Tech"}, {"technical"}, "run-xs",
            write=False, as_ofs=cutoffs, config_hash=HASH,
        )
    assert result is not None
    assert result.as_of_dates == 25 and result.tickers == 2
