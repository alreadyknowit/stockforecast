"""Evaluation report tests (Prompt 14) on synthetic, clearly named fixtures (no network)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from stockforecast.calendar_utils import grid_as_of
from stockforecast.evaluate import intervals as iv
from stockforecast.evaluate.eval_report import (
    DateAxis,
    ablation,
    build_eval_report,
    render_markdown,
    scored_rows,
    universe_banner,
    write_tables,
)
from stockforecast.evaluate.stats import (
    BlockBootstrap,
    diebold_mariano,
    hac_standard_error,
    iid_bootstrap_mean_ci,
    iid_standard_error,
    percentile_ci,
    placebo_p_value,
)
from stockforecast.train.combine import run_combine
from stockforecast.train.model_config import (
    CombineConfig,
    EvaluateConfig,
    ModelConfig,
    PredictorConfig,
    TierThresholds,
    WalkForwardConfig,
)

FIRST_FRIDAY = date(2024, 1, 5)
HORIZON = 12


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


# --------------------------------------------------------------------------- HAC / bootstrap


def test_hac_and_block_bootstrap_are_wider_than_iid_on_autocorrelated_series() -> None:
    series = _ar1(400, 0.9, seed=1)  # synthetic AR(1) fixture, strong autocorrelation
    assert hac_standard_error(series, lag=11) > 2 * iid_standard_error(series)
    block = BlockBootstrap(len(series), 12, 2000, seed=0)
    block_low, block_high = percentile_ci(block.mean(series), 0.90)
    iid_low, iid_high = iid_bootstrap_mean_ci(series, 2000, 0, 0.90)
    assert (block_high - block_low) > 1.5 * (iid_high - iid_low)


def test_block_bootstrap_counts_cover_every_date_once_per_resample() -> None:
    boot = BlockBootstrap(41, 12, 50, seed=3)
    assert boot.counts.shape == (50, 41)
    assert np.allclose(boot.counts.sum(axis=1), 41)


# --------------------------------------------------------------------------- DM test


def test_dm_identical_forecasts_give_zero_and_better_forecast_is_significant() -> None:
    rng = np.random.default_rng(5)
    loss = rng.random(60)
    same = diebold_mariano(loss, loss.copy(), lag=11)
    assert same.statistic == 0.0
    assert same.p_value == pytest.approx(1.0)
    realized = rng.normal(size=60)
    good = (realized - (realized + rng.normal(scale=0.1, size=60))) ** 2
    bad = (realized - rng.normal(size=60)) ** 2
    better = diebold_mariano(good, bad, lag=11)
    assert better.statistic < 0
    assert better.p_value < 0.01


# --------------------------------------------------------------------------- placebo


def _ic_groups(signal: float, seed: int, dates: int = 40, tickers: int = 25):
    rng = np.random.default_rng(seed)
    groups = []
    for _ in range(dates):
        prediction = rng.normal(size=tickers)
        realized = signal * prediction + rng.normal(size=tickers)
        groups.append((prediction, realized))
    return groups


def test_placebo_detects_real_signal_and_not_pure_noise() -> None:
    _, p_signal, _ = placebo_p_value(_ic_groups(0.5, seed=7), 1000, seed=0)
    assert p_signal < 0.05
    _, p_noise, _ = placebo_p_value(_ic_groups(0.0, seed=8), 1000, seed=0)
    assert p_noise > 0.05


# --------------------------------------------------------------------------- ablation fixture

TICKERS = tuple(f"T{i:02d}" for i in range(6))


def _config(**evaluate: object) -> ModelConfig:
    return ModelConfig(
        tiers=TierThresholds(),
        module_groups={"price": ["technical"], "fundamental": ["fundamental"],
                       "regime": ["macro"]},
        walk_forward=WalkForwardConfig(min_train_rows=40),
        predictor=PredictorConfig(max_iter=30),
        combine=CombineConfig(),
        evaluate=EvaluateConfig(bootstrap_resamples=500, placebo_permutations=200, **evaluate),
    )


def _fixture_dataset(n_weeks: int = 90, seed: int = 3) -> pd.DataFrame:
    """Synthetic fixture: per-ticker y_excess and date-level y_spy, labels after 12 weeks."""
    rng = np.random.default_rng(seed)
    last = FIRST_FRIDAY + timedelta(weeks=n_weeks - 1)
    rows = []
    for week in range(n_weeks):
        grid_date = FIRST_FRIDAY + timedelta(weeks=week)
        label_date = grid_date + timedelta(weeks=HORIZON)
        pending = label_date > last
        y_spy = float(rng.normal(scale=0.04))
        for ticker in TICKERS:
            y_excess = float(rng.normal(scale=0.06))
            rows.append(
                {
                    "ticker": ticker,
                    "phase": "warmup" if week < 20 else "window",
                    "grid_date": grid_date,
                    "as_of": grid_as_of(grid_date),
                    "sector": "S1" if ticker < "T03" else "S2",
                    "target_days": [label_date],
                    "label_available_time": grid_as_of(label_date),
                    "label_status": "PENDING" if pending else "OK",
                    "y_excess": np.nan if pending else y_excess,
                    "y_spy": np.nan if pending else y_spy,
                    "y_total": np.nan if pending else y_excess + y_spy,
                    "base_close": 100.0,
                    "integrity_score": 0.9,
                }
            )
    return pd.DataFrame(rows)


def _fixture_predictions(dataset: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """price = realized y_excess + small noise (informative); fundamental = pure noise."""
    rng = np.random.default_rng(seed)
    dates = sorted(set(dataset["grid_date"]))[4:]
    stock = dataset.loc[dataset["grid_date"].isin(dates)]
    records = []

    def add(ticker, row, module, target, value):
        records.append(
            {"ticker": ticker, "grid_date": row.grid_date, "as_of": row.as_of, "module": module,
             "target_name": target, "prediction": value, "status": "OK",
             "dataset_build_id": "fixture"}
        )

    for row in stock.itertuples(index=False):
        realized = 0.0 if np.isnan(row.y_excess) else row.y_excess
        add(row.ticker, row, "price", "y_excess", 0.9 * realized + rng.normal(scale=0.01))
        add(row.ticker, row, "fundamental", "y_excess", float(rng.normal(scale=0.06)))
        add(row.ticker, row, "baseline_ticker_mean", "y_excess", 0.0)
        add(row.ticker, row, "baseline_zero", "y_excess", 0.0)
        add(row.ticker, row, "baseline_zero", "y_total", 0.0)
    for row in stock.groupby("grid_date").first().reset_index().itertuples(index=False):
        add(None, row, "regime", "y_spy", float(rng.normal(scale=0.04)))
        add(None, row, "baseline_market_mean", "y_spy", 0.0)
        add(None, row, "baseline_zero", "y_spy", 0.0)
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def fixture_run():
    dataset = _fixture_dataset()
    predictions = _fixture_predictions(dataset)
    config = _config()
    combined = run_combine(dataset, predictions, config, "fixture").predictions
    return dataset, predictions, combined, config


def test_ablation_noise_module_harmless_informative_module_needed(fixture_run) -> None:
    dataset, predictions, combined, config = fixture_run
    rows = scored_rows(combined, dataset)
    assert len(rows) > 100
    axis = DateAxis(sorted(set(rows["grid_date"])), HORIZON, 500, 0)
    table, _ = ablation(dataset, predictions, config, "fixture", rows, axis, 5, 0.90)
    by = table.set_index("variant")
    noise = by.loc["without fundamental"]
    assert not noise["removal_hurts"]
    assert noise["dRMSE_y_excess"] < 0.002  # within noise: no meaningful loss
    informative = by.loc["without price"]
    assert informative["removal_hurts"]
    assert informative["dRMSE_y_excess_ci_low"] > 0
    assert informative["dRMSE_y_excess"] > 0.01


# --------------------------------------------------------------------------- intervals


def _pool_and_targets(n: int, seed: int, integrity: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    friday = date(2025, 6, 6)
    pool = pd.DataFrame(
        {
            "phase": "window",
            "label_status": "OK",
            "status": "OK",
            "label_available_time": pd.Timestamp(grid_as_of(date(2025, 1, 3))),
            "y_total_hat": 0.0,
            "y_total": rng.normal(size=n),
        }
    )
    targets = pd.DataFrame(
        {
            "ticker": [f"T{i}" for i in range(n)],
            "grid_date": friday,
            "y_total_hat": 0.5,
            "y_total": 0.5 + rng.normal(size=n),
            "weight_coverage": 1.0,
            "integrity_score": 1.0 if integrity is None else integrity,
        }
    )
    return pool, targets


def test_lagged_intervals_ignore_residuals_labeled_after_the_cutoff() -> None:
    pool, targets = _pool_and_targets(200, seed=1)
    targets = targets.head(20)
    clean = iv.lagged_intervals(pool, targets, [0.5, 0.9], 30, 0.0)
    cutoff = pd.Timestamp(grid_as_of(targets["grid_date"].iloc[0]))
    poison = pd.DataFrame(
        {
            "phase": "window",
            "label_status": "OK",
            "status": "OK",
            "label_available_time": cutoff + pd.Timedelta(seconds=1),
            "y_total_hat": 0.0,
            "y_total": [1e6] * 50,
        }
    )
    dirty = iv.lagged_intervals(pd.concat([pool, poison]), targets, [0.5, 0.9], 30, 0.0)
    pd.testing.assert_frame_equal(clean, dirty)
    # Sanity: the same rows at the cutoff itself do enter the pool.
    poison["label_available_time"] = cutoff
    visible = iv.lagged_intervals(pd.concat([pool, poison]), targets, [0.5, 0.9], 30, 0.0)
    assert (visible["n_residuals"] == 250).all()


def test_too_few_lagged_residuals_give_no_interval() -> None:
    pool, targets = _pool_and_targets(10, seed=2)
    result = iv.lagged_intervals(pool, targets, [0.9], 30, 0.0)
    assert (result["status"] == iv.NO_INTERVAL).all()


def test_calibration_on_normal_residuals_is_close_to_nominal() -> None:
    pool, targets = _pool_and_targets(4000, seed=3)
    result = iv.lagged_intervals(pool, targets, [0.5, 0.8, 0.9], 30, 0.0)
    for level, tag in ((0.5, "50"), (0.8, "80"), (0.9, "90")):
        assert result[f"hit_{tag}"].mean() == pytest.approx(level, abs=0.03)
    counts = iv.pit_histogram(result["pit"].to_numpy(), 10)
    assert sum(counts) == 4000
    assert max(counts) < 1.3 * 400 and min(counts) > 0.7 * 400


def test_integrity_scaling_widens_only_low_integrity_rows() -> None:
    integrity = np.array([1.0, 0.3] * 50)
    pool, targets = _pool_and_targets(100, seed=4, integrity=integrity)
    base = iv.lagged_intervals(pool, targets, [0.8], 30, 0.0)
    scaled = iv.lagged_intervals(pool, targets, [0.8], 30, 1.0)
    full = integrity == 1.0
    assert np.allclose(scaled.loc[full, "width_80"], base.loc[full, "width_80"])
    assert (scaled.loc[~full, "width_80"] > base.loc[~full, "width_80"] * 1.5).all()


# --------------------------------------------------------------------------- banner


def test_small_universe_banner_below_min_universe(fixture_run, tmp_path) -> None:
    dataset, predictions, combined, config = fixture_run
    rows = scored_rows(combined, dataset)
    banner, _ = universe_banner(rows, min_universe=20)
    assert banner == (
        f"UNIVERSE TOO SMALL ({len(TICKERS)} tickers): cross-sectional results are not "
        "interpretable"
    )
    assert universe_banner(rows, min_universe=len(TICKERS))[0] is None

    report = build_eval_report(
        dataset, predictions, combined, config, HORIZON, 20, "fixture", run_ablation=False
    )
    assert report.banner == banner
    assert banner in render_markdown(report, "fixture")
    assert report.verdict[0] == banner and len(report.verdict) == 10
    for name in write_tables(report, tmp_path):
        assert (tmp_path / name).read_text().splitlines()[0] == f"# {banner}"
    ic = report.tables["ic"].set_index("model")
    assert np.isnan(ic.loc["combined", "IC_mean"])
    assert "xs.min_universe 20" in ic.loc["combined", "note"]

    roomy = build_eval_report(
        dataset, predictions, combined, config, HORIZON, 5, "fixture", run_ablation=False
    )
    assert roomy.banner is None
    assert roomy.tables["ic"].set_index("model").loc["combined", "IC_dates"] > 0
