"""Walk-forward module training tests on synthetic, clearly named fixtures (no network)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockforecast.calendar_utils import grid_as_of
from stockforecast.evaluate.module_report import build_module_report
from stockforecast.store import Store
from stockforecast.train.model_config import (
    ModelConfig,
    PredictorConfig,
    TierThresholds,
    WalkForwardConfig,
)
from stockforecast.train.walk_forward import (
    ALL_FEATURES_EXPERIMENTAL,
    BASELINE_TICKER_MEAN,
    BASELINE_ZERO,
    RegimeConsistencyError,
    explain_fold,
    prepare_frame,
    run_walk_forward,
    training_set,
)

FIRST_FRIDAY = date(2024, 1, 5)
HORIZON = 12
GROUPS = {"f_signal": "price", "f_other": "price", "f_late": "price", "m_level": "regime"}


def _config(**walk: int) -> ModelConfig:
    return ModelConfig(
        tiers=TierThresholds(),
        module_groups={"price": ["technical"], "regime": ["macro"]},
        walk_forward=WalkForwardConfig(**walk),
        predictor=PredictorConfig(max_iter=40),
    )


def _fixture_frame(
    n_tickers: int = 25,
    n_weeks: int = 70,
    signal: float = 0.5,
    seed: int = 7,
    late_feature_until: int | None = None,
) -> pd.DataFrame:
    """Synthetic test fixture: y_excess = signal * f_signal + noise; m_level is date-level."""
    rng = np.random.default_rng(seed)
    last = FIRST_FRIDAY + timedelta(weeks=n_weeks - 1)
    rows = []
    for week in range(n_weeks):
        grid_date = FIRST_FRIDAY + timedelta(weeks=week)
        label_date = grid_date + timedelta(weeks=HORIZON)
        m_level = float(rng.normal())
        y_spy = 0.02 * m_level + float(rng.normal(scale=0.03))
        for index in range(n_tickers):
            f_signal = float(rng.normal())
            y_excess = signal * f_signal + float(rng.normal(scale=0.5))
            f_late = float(rng.normal())
            if late_feature_until is not None and week < late_feature_until and index != 0:
                f_late = np.nan
            pending = label_date > last
            rows.append(
                {
                    "ticker": f"T{index:02d}",
                    "phase": "warmup" if week < 20 else "window",
                    "grid_date": grid_date,
                    "as_of": grid_as_of(grid_date),
                    "label_available_time": grid_as_of(label_date),
                    "label_status": "PENDING" if pending else "OK",
                    "y_excess": np.nan if pending else y_excess,
                    "y_spy": np.nan if pending else y_spy,
                    "y_total": np.nan if pending else y_excess + y_spy,
                    "f_signal": f_signal,
                    "f_other": float(rng.normal()),
                    "f_late": f_late,
                    "m_level": m_level,
                }
            )
    return pd.DataFrame(rows)


def _run(
    frame: pd.DataFrame,
    modules: list[str],
    config: ModelConfig | None = None,
    keep_training_rows: bool = False,
):
    return run_walk_forward(
        frame, GROUPS, config or _config(), modules, "fixture-build", keep_training_rows
    )


def test_every_training_row_is_labeled_before_the_retrain_cutoff() -> None:
    result = _run(_fixture_frame(), ["price", "regime"], keep_training_rows=True)
    assert result.folds
    for fold in result.folds:
        assert not fold.train.rows.empty
        cutoff = pd.Timestamp(grid_as_of(fold.retrain_date))
        assert (fold.train.rows["label_available_time"] <= cutoff).all()
        assert (fold.train.rows["label_status"] == "OK").all()
    ok = result.predictions.loc[result.predictions["status"] == "OK"]
    assert (ok["trained_at_grid_date"] <= ok["grid_date"]).all()
    for row in ok.itertuples(index=False):
        assert pd.Timestamp(row.train_label_until) <= pd.Timestamp(
            grid_as_of(row.trained_at_grid_date)
        )


def test_poisoning_labels_after_a_retrain_date_leaves_its_predictions_unchanged() -> None:
    frame = _fixture_frame()
    clean = _run(frame, ["price"]).predictions
    retrain = sorted({fold.retrain_date for fold in _run(frame, ["price"]).folds})[1]
    cutoff = pd.Timestamp(grid_as_of(retrain))
    poisoned = frame.copy()
    late = pd.to_datetime(poisoned["label_available_time"], utc=True) > cutoff
    assert late.any()
    poisoned.loc[late, "y_excess"] = poisoned.loc[late, "y_excess"] * 7.3 + 100.0
    dirty = _run(poisoned, ["price"]).predictions
    window = [retrain + timedelta(weeks=k) for k in range(4)]
    a = clean.loc[clean["grid_date"].isin(window)].reset_index(drop=True)
    b = dirty.loc[dirty["grid_date"].isin(window)].reset_index(drop=True)
    assert len(a) == 4 * 25 and (a["status"] == "OK").all()
    pd.testing.assert_frame_equal(a, b)
    # the poison did reach later folds, so the test can fail
    later = clean["grid_date"] > window[-1]
    assert not np.allclose(
        clean.loc[later, "prediction"].to_numpy(), dirty.loc[later, "prediction"].to_numpy()
    )


def test_feature_tiers_are_recomputed_per_fold() -> None:
    frame = _fixture_frame(n_tickers=5, n_weeks=120, late_feature_until=40)
    result = _run(frame, ["price"])
    folds = sorted(result.folds, key=lambda fold: fold.retrain_date)
    assert "f_late" in folds[0].excluded and "f_late" not in folds[0].used
    assert "f_late" in folds[-1].used
    first_used = next(fold for fold in folds if "f_late" in fold.used)
    preds = result.predictions
    early = preds.loc[preds["trained_at_grid_date"] == folds[0].retrain_date]
    assert early["features_excluded"].str.contains("f_late").all()
    late = preds.loc[preds["trained_at_grid_date"] == first_used.retrain_date]
    assert late["features_used"].str.contains("f_late").all()


def test_module_with_only_experimental_features_is_skipped_with_reason() -> None:
    frame = _fixture_frame(n_tickers=5, n_weeks=60)
    frame["f_signal"] = np.nan
    frame["f_other"] = np.nan
    frame["f_late"] = np.nan
    preds = _run(frame, ["price"]).predictions
    trained = preds.loc[preds["trained_at_grid_date"].notna()]
    assert not trained.empty
    assert (trained["status"] == "SKIPPED").all()
    assert (trained["reason"] == ALL_FEATURES_EXPERIMENTAL).all()
    early = preds.loc[preds["trained_at_grid_date"].isna()]
    assert early["reason"].str.startswith("not enough training data").all()


def test_regime_rows_fail_loudly_on_conflicting_date_level_values() -> None:
    frame = _fixture_frame(n_tickers=3, n_weeks=40)
    frame.loc[(frame["ticker"] == "T01") & (frame["grid_date"] == FIRST_FRIDAY), "m_level"] = 9.9
    with pytest.raises(RegimeConsistencyError, match="m_level"):
        _run(frame, ["regime"])


def test_regime_is_one_row_per_date_on_y_spy() -> None:
    preds = _run(_fixture_frame(n_tickers=3, n_weeks=60), ["regime"]).predictions
    assert preds["ticker"].isna().all()
    assert preds["grid_date"].is_unique
    assert set(preds["target_name"]) == {"y_spy"}


def test_two_runs_are_identical() -> None:
    frame = _fixture_frame()
    first = _run(frame, ["price", "regime", BASELINE_ZERO]).predictions
    second = _run(frame, ["price", "regime", BASELINE_ZERO]).predictions
    pd.testing.assert_frame_equal(first, second)


def _window_report(frame: pd.DataFrame, modules: list[str]) -> pd.DataFrame:
    preds = _run(frame, modules).predictions
    report = build_module_report(preds, frame, "window", HORIZON, min_universe=20)
    return report.tables[0].rows.set_index(["module", "target"])


def test_signal_gives_positive_ic_and_beats_zero_while_noise_does_not() -> None:
    table = _window_report(_fixture_frame(signal=0.5), ["price", BASELINE_ZERO])
    price = table.loc[("price", "y_excess")]
    assert price["IC"] > 0.3
    assert price["R2_vs_zero"] > 0.1
    assert price["RMSE"] < table.loc[(BASELINE_ZERO, "y_excess"), "RMSE"]

    noise = _window_report(_fixture_frame(signal=0.0, seed=11), ["price", BASELINE_ZERO])
    price = noise.loc[("price", "y_excess")]
    assert price["IC"] < 0.15
    assert price["R2_vs_zero"] < 0.02


def test_ic_is_na_with_reason_when_universe_is_small() -> None:
    frame = _fixture_frame(n_tickers=5, n_weeks=70)
    preds = _run(frame, ["price"]).predictions
    report = build_module_report(preds, frame, "window", HORIZON, min_universe=20)
    row = report.tables[0].rows.set_index("module").loc["price"]
    assert np.isnan(row["IC"])
    assert any("xs.min_universe 20" in note for note in report.tables[0].notes)
    assert report.non_overlap_dates == report.phase_dates[::HORIZON]


def test_ticker_mean_needs_enough_labels() -> None:
    frame = _fixture_frame(n_tickers=5, n_weeks=60)
    frame.loc[frame["ticker"] == "T04", "label_status"] = "MISSING"
    preds = _run(frame, [BASELINE_TICKER_MEAN]).predictions
    trained = preds.loc[preds["trained_at_grid_date"].notna()]
    t04 = trained.loc[trained["ticker"] == "T04"]
    assert (t04["status"] == "SKIPPED").all() and t04["prediction"].isna().all()
    assert t04["reason"].str.contains("training labels").all()
    t00 = trained.loc[trained["ticker"] == "T00"]
    assert (t00["status"] == "OK").all()


def test_explain_fold_reports_the_training_set_of_the_fold() -> None:
    frame = _fixture_frame()
    folds = _run(frame, ["price"]).folds
    retrain = sorted(fold.retrain_date for fold in folds)[0]
    explanation = explain_fold(frame, GROUPS, _config(), "price", retrain + timedelta(weeks=2))
    assert explanation.retrain_date == retrain
    expected = training_set(prepare_frame(frame), "y_excess", retrain)
    assert explanation.fold.train.n_rows == expected.n_rows
    assert explanation.importances and explanation.importances[0][0] == "f_signal"
    early = explain_fold(frame, GROUPS, _config(), "price", FIRST_FRIDAY + timedelta(weeks=20))
    assert early.fold.status == "SKIPPED" and early.importances == []


def test_store_replaces_module_predictions(tmp_path: Path) -> None:
    preds = _run(_fixture_frame(n_tickers=3, n_weeks=50), ["regime", BASELINE_ZERO]).predictions
    with Store(tmp_path / "fixture_store") as store:
        written = store.replace_module_predictions(["regime", BASELINE_ZERO], preds)
        assert written == len(preds)
        store.replace_module_predictions(["regime", BASELINE_ZERO], preds)
        stored = store.read_module_predictions()
    assert len(stored) == len(preds)
    assert stored["ticker"].isna().sum() == preds["ticker"].isna().sum()


def test_date_level_jobs_use_only_min_train_dates() -> None:
    # 42 grid weeks with 12-week labels: by the last date 30 dates are labeled.
    frame = _fixture_frame(n_tickers=2, n_weeks=HORIZON + 30)
    config = _config(min_train_dates=26, min_train_rows=100)
    preds = _run(frame, ["regime", "baseline_market_mean"], config).predictions
    last = preds.loc[preds["grid_date"] == preds["grid_date"].max()]
    assert (last["status"] == "OK").all()
    assert set(last["n_train_dates"]) == {30}
    assert set(last["n_train_rows"]) == {30}  # one row per date, below min_train_rows
    early = preds.loc[preds["status"] == "SKIPPED", "reason"]
    assert early.str.contains("date-level, min_train_rows not applied").all()


def test_pooled_stock_jobs_still_need_min_train_rows() -> None:
    frame = _fixture_frame(n_tickers=2, n_weeks=HORIZON + 30)
    config = _config(min_train_dates=26, min_train_rows=100)
    preds = _run(frame, ["price"], config).predictions
    assert (preds["status"] == "SKIPPED").all()
    last = preds.loc[preds["grid_date"] == preds["grid_date"].max()]
    assert set(last["n_train_dates"]) == {30}
    assert set(last["n_train_rows"]) == {60}
    assert last["reason"].str.contains(r"60 rows \(min 100\)").all()


def test_folds_keep_training_counts_but_not_the_rows() -> None:
    frame = _fixture_frame()
    light = _run(frame, ["price", "baseline_ticker_mean"])
    full = _run(frame, ["price", "baseline_ticker_mean"], keep_training_rows=True)
    pd.testing.assert_frame_equal(light.predictions, full.predictions)
    assert len(light.folds) == len(full.folds)
    for slim, fat in zip(light.folds, full.folds, strict=True):
        assert slim.train.rows.empty and not fat.train.rows.empty
        assert slim.train.n_rows == fat.train.n_rows > 0
        assert slim.train.n_dates == fat.train.n_dates
        assert slim.train.label_until == fat.train.label_until
        assert (slim.train.first_date, slim.train.last_date) == (
            fat.train.first_date, fat.train.last_date
        )
