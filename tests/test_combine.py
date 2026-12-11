"""Combination weights and final-model tests on synthetic, clearly named fixtures (no network)."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockforecast.calendar_utils import grid_as_of
from stockforecast.models.registry import ModelRegistryError, load_model, save_model
from stockforecast.store import Store
from stockforecast.train.combine import (
    PART_EXCESS,
    PART_SPY,
    STOCK_MODULES,
    PartFit,
    apply_weights,
    combine_block,
    latest_fits,
    run_combine,
)
from stockforecast.train.final import FinalModel, train_final
from stockforecast.train.model_config import (
    CombineConfig,
    ModelConfig,
    PredictorConfig,
    TierThresholds,
    WalkForwardConfig,
)
from stockforecast.train.walk_forward import available_modules, run_walk_forward

FIRST_FRIDAY = date(2024, 1, 5)
HORIZON = 12
TICKERS = ("T00", "T01", "T02", "T03")


def _config(**combine: float) -> ModelConfig:
    return ModelConfig(
        tiers=TierThresholds(),
        module_groups={"price": ["technical"], "regime": ["macro"]},
        walk_forward=WalkForwardConfig(min_train_rows=40),
        predictor=PredictorConfig(max_iter=30),
        combine=CombineConfig(**combine),
    )


def _fixture_dataset(n_weeks: int = 70, seed: int = 3) -> pd.DataFrame:
    """Synthetic test fixture: per-ticker y_excess and date-level y_spy, labels after 12 weeks."""
    rng = np.random.default_rng(seed)
    last = FIRST_FRIDAY + timedelta(weeks=n_weeks - 1)
    rows = []
    for week in range(n_weeks):
        grid_date = FIRST_FRIDAY + timedelta(weeks=week)
        label_date = grid_date + timedelta(weeks=HORIZON)
        pending = label_date > last
        m_level = float(rng.normal())
        y_spy = 0.03 * m_level + float(rng.normal(scale=0.02))
        for ticker in TICKERS:
            f_signal = float(rng.normal())
            y_excess = 0.05 * f_signal + float(rng.normal(scale=0.03))
            rows.append(
                {
                    "ticker": ticker,
                    "phase": "warmup" if week < 20 else "window",
                    "grid_date": grid_date,
                    "as_of": grid_as_of(grid_date),
                    "label_available_time": grid_as_of(label_date),
                    "label_status": "PENDING" if pending else "OK",
                    "y_excess": np.nan if pending else y_excess,
                    "y_spy": np.nan if pending else y_spy,
                    "y_total": np.nan if pending else y_excess + y_spy,
                    "base_close": 100.0 + week,
                    "integrity_score": 0.9,
                    "f_signal": f_signal,
                    "m_level": m_level,
                }
            )
    return pd.DataFrame(rows)


def _fixture_predictions(
    dataset: pd.DataFrame,
    informative_stock: tuple[str, ...] = ("price",),
    informative_market: tuple[str, ...] = ("regime",),
    scale: float = 1.0,
    first_week: int = 4,
    seed: int = 11,
) -> pd.DataFrame:
    """Synthetic module predictions: informative = scale x realized + small noise, else noise.

    Labels are only used to manufacture the fixture's predictions; the code under
    test sees them only through the dataset's label columns.
    """
    rng = np.random.default_rng(seed)
    dates = sorted(set(dataset["grid_date"]))[first_week:]
    stock = dataset.loc[dataset["grid_date"].isin(dates)]
    records = []
    for module in STOCK_MODULES:
        if module == "news":
            continue  # never predicts, like the real data
        for row in stock.itertuples(index=False):
            realized = 0.0 if np.isnan(row.y_excess) else row.y_excess
            value = (
                scale * realized + float(rng.normal(scale=0.003))
                if module in informative_stock
                else float(rng.normal(scale=0.06))
            )
            records.append(
                {
                    "ticker": row.ticker,
                    "grid_date": row.grid_date,
                    "as_of": row.as_of,
                    "module": module,
                    "target_name": "y_excess",
                    "prediction": value,
                    "status": "OK",
                    "dataset_build_id": "fixture",
                }
            )
    by_date = stock.groupby("grid_date").first().reset_index()
    for module in ("regime", "baseline_market_mean"):
        for row in by_date.itertuples(index=False):
            realized = 0.0 if np.isnan(row.y_spy) else row.y_spy
            value = (
                scale * realized + float(rng.normal(scale=0.002))
                if module in informative_market
                else float(rng.normal(scale=0.04))
            )
            records.append(
                {
                    "ticker": None,
                    "grid_date": row.grid_date,
                    "as_of": row.as_of,
                    "module": module,
                    "target_name": "y_spy",
                    "prediction": value,
                    "status": "OK",
                    "dataset_build_id": "fixture",
                }
            )
    return pd.DataFrame(records)


def _fit_table(result) -> pd.DataFrame:
    return result.weights.set_index(["fit_grid_date", "part", "module"])


def test_constraints_hold_in_every_fit_even_when_the_best_fit_wants_more() -> None:
    dataset = _fixture_dataset()
    # Predictions at half the realized value: the unconstrained optimum is w = 2.
    predictions = _fixture_predictions(dataset, scale=0.5)
    result = run_combine(dataset, predictions, _config(), "fixture")
    assert any(fit.status == "OK" for fit in result.fits)
    for fit in result.fits:
        weights = np.array(list(fit.weights.values()))
        assert (weights >= 0).all()
        assert weights.sum() <= 1.0 + 1e-12
        assert fit.w_zero >= 0
    sums = result.weights.groupby(["fit_grid_date", "part"])["weight"].sum()
    assert sums.max() == pytest.approx(1.0, abs=1e-6)  # the sum constraint binds


def test_weight_history_starts_with_prior_fits() -> None:
    dataset = _fixture_dataset()
    result = run_combine(dataset, _fixture_predictions(dataset), _config(), "fixture")
    first = result.fits[0]
    assert first.status == "PRIOR" and first.n_dates == 0
    assert sum(first.weights.values()) == pytest.approx(0.5)


def test_poisoned_labels_after_the_fit_cutoff_leave_the_weights_unchanged() -> None:
    dataset = _fixture_dataset()
    predictions = _fixture_predictions(dataset, informative_stock=("price", "valuation"))
    clean = run_combine(dataset, predictions, _config(), "fixture")
    ok_dates = [fit.fit_date for fit in clean.fits if fit.status == "OK"]
    fit_date = ok_dates[len(ok_dates) // 2]
    cutoff = pd.Timestamp(grid_as_of(fit_date))
    poisoned = dataset.copy()
    late = pd.to_datetime(poisoned["label_available_time"], utc=True) > cutoff
    assert late.any()
    for column in ("y_excess", "y_spy", "y_total"):
        poisoned.loc[late, column] = 99.0
    dirty = run_combine(poisoned, predictions, _config(), "fixture")
    before = _fit_table(clean).loc[fit_date]
    after = _fit_table(dirty).loc[fit_date]
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_missing_module_moves_its_weight_to_w_zero_and_lowers_coverage() -> None:
    fit = PartFit(
        part=PART_EXCESS,
        fit_date=FIRST_FRIDAY,
        modules=("price", "valuation"),
        weights={"price": 0.3, "valuation": 0.2},
        prior={"price": 0.25, "valuation": 0.25},
        coverage={"price": 1.0, "valuation": 1.0},
        eligible={"price": True, "valuation": True},
        n_rows=50,
        n_dates=50,
        train_label_until=None,
        status="OK",
    )
    values = pd.DataFrame({"price": [0.10, 0.10], "valuation": [0.05, np.nan]})
    applied = apply_weights(values, fit)
    assert applied.hat[0] == pytest.approx(0.3 * 0.10 + 0.2 * 0.05)
    assert applied.hat[1] == pytest.approx(0.3 * 0.10)  # not renormalized to 0.5 x 0.10
    assert applied.coverage[0] == pytest.approx(1.0)
    assert applied.coverage[1] == pytest.approx(0.6)

    spy_fit = PartFit(
        part=PART_SPY,
        fit_date=FIRST_FRIDAY,
        modules=("regime",),
        weights={"regime": 0.5},
        prior={"regime": 0.5},
        coverage={"regime": 1.0},
        eligible={"regime": True},
        n_rows=50,
        n_dates=50,
        train_label_until=None,
        status="OK",
    )
    stock = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "grid_date": [FIRST_FRIDAY, FIRST_FRIDAY],
            "as_of": [grid_as_of(FIRST_FRIDAY)] * 2,
            "base_close": [10.0, 20.0],
            "integrity_score": [1.0, 1.0],
            "price": [0.10, 0.10],
            "valuation": [0.05, np.nan],
        }
    )
    market = pd.DataFrame({"regime": [0.02]}, index=pd.Index([FIRST_FRIDAY], name="grid_date"))
    rows = combine_block(stock, market, fit, spy_fit, "fixture")
    assert rows[0]["weight_coverage"] == pytest.approx(1.0)
    assert rows[1]["weight_coverage"] == pytest.approx((0.3 + 0.5) / 1.0)
    assert rows[1]["contrib_valuation"] is None
    assert rows[1]["y_total_hat"] == pytest.approx(0.03 + 0.01)
    assert rows[1]["price_hat"] == pytest.approx(20.0 * np.exp(0.04))


def test_informative_module_gets_most_weight_and_noise_goes_to_w_zero() -> None:
    dataset = _fixture_dataset()
    informative = run_combine(
        dataset, _fixture_predictions(dataset, informative_stock=("valuation",)), _config(), "x"
    )
    last = [fit for fit in informative.fits if fit.part == PART_EXCESS][-1]
    assert last.status == "OK"
    others = sum(w for m, w in last.weights.items() if m != "valuation")
    assert last.weights["valuation"] > 0.8
    assert others < 0.1

    noise = run_combine(
        dataset,
        _fixture_predictions(dataset, informative_stock=(), informative_market=()),
        _config(),
        "x",
    )
    for part in (PART_EXCESS, PART_SPY):
        last = [fit for fit in noise.fits if fit.part == part][-1]
        assert last.status == "OK"
        assert last.w_zero > 0.8


# --------------------------------------------------------------------------- final model


def _final_model(dataset: pd.DataFrame) -> tuple[FinalModel, date]:
    config = _config()
    groups = {"f_signal": "price", "m_level": "regime"}
    walk = run_walk_forward(dataset, groups, config, available_modules(config), "fixture")
    combined = run_combine(dataset, walk.predictions, config, "fixture")
    fits = latest_fits(combined.weights)
    cutoff = grid_as_of(max(dataset["grid_date"]))
    predictors = train_final(dataset, groups, config, cutoff)
    assert predictors["price"].status == "OK" and predictors["regime"].status == "OK"
    return FinalModel(predictors=predictors, fits=fits), fits[PART_EXCESS].fit_date


def _save(root: Path, model: FinalModel, created_at: datetime) -> Path:
    return save_model(
        root, created_at, model, {"fixture": True}, {"created_at": created_at.isoformat()},
        {"count": 0, "quantiles": {}}, "# fixture card\n",
    )


def test_saved_model_reloads_and_repredicts_the_last_fold_identically(tmp_path: Path) -> None:
    dataset = _fixture_dataset()
    model, last_fit = _final_model(dataset)
    path = _save(tmp_path, model, datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    rows = dataset.loc[dataset["grid_date"] >= last_fit]
    before = model.predict(rows, "fixture")
    after = load_model(path).predict(rows, "fixture")
    assert before["y_total_hat"].notna().any()
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    for name in ("weights.json", "features.json", "info.json", "residuals.json", "model_card.md"):
        assert (path / name).is_file()


def test_second_save_creates_a_new_folder_and_leaves_the_old_one_untouched(
    tmp_path: Path,
) -> None:
    model, _ = _final_model(_fixture_dataset())
    first = _save(tmp_path, model, datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    digest = {
        item.relative_to(first): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in first.rglob("*")
        if item.is_file()
    }
    second = _save(tmp_path, model, datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc))
    assert second != first and second.is_dir()
    assert digest == {
        item.relative_to(first): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in first.rglob("*")
        if item.is_file()
    }
    assert '"model_20260102_030406"' in (tmp_path / "latest.json").read_text()
    with pytest.raises(ModelRegistryError):
        _save(tmp_path, model, datetime(2026, 1, 2, 3, 4, 6, tzinfo=timezone.utc))


def test_store_replaces_combined_tables_and_rejects_broken_weights(tmp_path: Path) -> None:
    dataset = _fixture_dataset()
    result = run_combine(dataset, _fixture_predictions(dataset), _config(), "fixture")
    with Store(tmp_path / "fixture_store") as store:
        assert store.replace_combined(result.weights, result.predictions) == (
            len(result.weights),
            len(result.predictions),
        )
        assert store.replace_combined(result.weights, result.predictions)[1] == len(
            store.read_combined_predictions()
        )
        broken = result.weights.copy()
        broken.loc[broken.index[0], "weight"] = 2.0
        with pytest.raises(ValueError):
            store.replace_combined(broken, result.predictions)
        assert len(store.read_combine_weights()) == len(result.weights)


def test_disabled_regime_gets_weight_zero_and_spy_part_is_the_market_mean_share() -> None:
    dataset = _fixture_dataset()
    # regime is the informative market module here, so a fit would want it.
    predictions = _fixture_predictions(dataset, informative_market=("regime",))
    config = _config()
    assert config.combine.disabled_modules == ["regime"]  # the configured default
    result = run_combine(dataset, predictions, config, "fixture")

    regime = result.weights.loc[result.weights["module"] == "regime"]
    assert len(regime) == len(result.schedule)
    assert (regime["weight"] == 0.0).all() and (regime["prior_weight"] == 0.0).all()
    assert not regime["eligible"].any()
    spy_fits = [fit for fit in result.fits if fit.part == "spy"]
    assert all(fit.disabled == ("regime",) for fit in spy_fits)
    assert any(fit.status == "OK" for fit in spy_fits)

    scored = result.predictions.loc[result.predictions["status"] != "SKIPPED"]
    assert (scored["contrib_regime"].fillna(0.0) == 0.0).all()
    pd.testing.assert_series_equal(
        scored["y_spy_hat"], scored["contrib_baseline_market_mean"], check_names=False
    )
    market = predictions.loc[predictions["module"] == "baseline_market_mean"].assign(
        grid_date=lambda frame: frame["grid_date"].map(lambda v: pd.Timestamp(v).date())
    ).set_index("grid_date")["prediction"]
    fit_by_date = {fit.fit_date: fit for fit in spy_fits}
    for row in scored.itertuples(index=False):
        weight = fit_by_date[row.weights_fit_grid_date].weights["baseline_market_mean"]
        assert row.y_spy_hat == pytest.approx(weight * market[row.grid_date], abs=1e-15)

    enabled = run_combine(
        dataset, predictions, _config(disabled_modules=[]), "fixture"
    ).weights
    assert enabled.loc[enabled["module"] == "regime", "weight"].max() > 0.0
