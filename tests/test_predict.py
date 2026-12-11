"""`predict` tests on a small fixture store and a small saved model (no network)."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.calendar_utils import grid_as_of
from stockforecast.features.types import FeatureSpec
from stockforecast.infer import predict as pr
from stockforecast.models import registry as model_registry
from stockforecast.models.registry import save_model
from stockforecast.settings import ProjectSettings, TickerConfig
from stockforecast.store import Store
from stockforecast.train.combine import PartFit, combine_block, combined_frame, weights_frame
from stockforecast.train.dataset import build_dataset, write_dataset
from stockforecast.train.final import FinalModel, train_final
from stockforecast.train.model_config import (
    ModelConfig,
    PredictorConfig,
    TierThresholds,
    WalkForwardConfig,
    feature_groups,
    validate_module_groups,
)

UNIVERSE = ("FIXA", "FIXB")
OUTSIDE = "OUTS"
SECTOR, SECTOR_ETF = "Financials", "XLF"
TODAY = date(2025, 4, 25)  # last grid Friday of the fixture
HORIZON = 2
COMPUTED = datetime(2025, 5, 1, tzinfo=timezone.utc)  # after every fixture as_of
MISSING_DAY = date(2025, 4, 4)  # FIXA's f_val is MISSING on this grid date
NO_CLOSE_DAY = date(2025, 4, 11)  # FIXB has no stored close on this Friday
REGISTRY = {
    "f_tech": FeatureSpec("f_tech", "technical", "fixture", 1, ("price_daily",), False, False),
    "f_val": FeatureSpec("f_val", "valuation", "fixture", 1, ("edgar_fact",), False, False),
    "f_macro": FeatureSpec("f_macro", "macro", "fixture", 1, ("fred",), False, False),
}
CONFIG = ModelConfig(
    tiers=TierThresholds(),
    module_groups={"price": ["technical"], "valuation": ["valuation"], "regime": ["macro"]},
    walk_forward=WalkForwardConfig(min_train_dates=3, min_train_rows=6, min_ticker_labels=2),
    predictor=PredictorConfig(max_iter=20, min_samples_leaf_floor=2),
)
FIXTURE_FILE_HASHES = {"features.yaml": "fixture-features", "tickers.yaml": "fixture-tickers"}


def _weekdays(start: date, end: date) -> list[date]:
    days, day = [], start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _settings(data_dir: Path) -> ProjectSettings:
    return ProjectSettings(
        window_weeks=10,
        warmup_weeks=2,
        horizon_weeks=HORIZON,
        data_dir=data_dir,
        models_dir=data_dir,
        lag_weeks_for_weight_learning=0,
        grid_mode="rolling",
    )


def _tickers() -> list[TickerConfig]:
    return [TickerConfig(ticker=t, sector=SECTOR, sector_etf=SECTOR_ETF) for t in UNIVERSE]


def _close(key: str, day: date) -> float:
    offset = {"SPY": 500.0, "XLF": 40.0, "FIXA": 100.0, "FIXB": 60.0, OUTSIDE: 30.0}[key]
    return offset + 0.05 * (day.toordinal() % 37) + 0.01 * (day.toordinal() % 5)


def _price_rows(scope: str, key: str, days: list[date]) -> list[dict]:
    return [
        {
            "scope": scope,
            "dataset": "price_daily",
            "key": key,
            "field": "close",
            "event_time": day,
            "available_time": datetime.combine(day, time(21), tzinfo=timezone.utc),
            "value_num": _close(key, day),
            "value_text": None,
            "source": "test_fixture",
            "fetched_at": datetime(2025, 5, 2, tzinfo=timezone.utc),
        }
        for day in days
    ]


def _feature_row(
    grid_date: date, name: str, module: str, value: float | None, reason=None, computed=COMPUTED
):
    return {
        "grid_date": grid_date,
        "computed_at": computed,
        "run_id": "fixture",
        "feature": name,
        "module": module,
        "value": value,
        "status": "OK" if value is not None else "MISSING",
        "reason": reason,
    }


def _grid() -> list[date]:
    return [TODAY - timedelta(weeks=week) for week in range(11, -1, -1)]


def _fixture_store(data_dir: Path) -> Store:
    store = Store(data_dir)
    days = _weekdays(date(2025, 1, 6), TODAY)
    rows = _price_rows("global", "SPY", days) + _price_rows("sector", SECTOR_ETF, days)
    rows += _price_rows("ticker", "FIXA", days) + _price_rows("ticker", OUTSIDE, days)
    rows += _price_rows("ticker", "FIXB", [day for day in days if day != NO_CLOSE_DAY])
    store.write_observations(pd.DataFrame(rows, dtype=object), "fixture-run")
    run_id = store.begin_run("fixture coverage")
    store.record_coverage(
        "global", "price_daily", "SPY", "test_fixture", days[0], TODAY, "OK", None, 1, run_id
    )
    for index, grid_date in enumerate(_grid()):
        cutoff = grid_as_of(grid_date)
        for number, ticker in enumerate(UNIVERSE):
            val = 0.3 * index - number
            store.replace_feature_values(
                ticker,
                cutoff,
                [
                    _feature_row(grid_date, "f_tech", "technical", math.sin(index + 3 * number)),
                    _feature_row(grid_date, "f_val", "valuation", None, "fixture: no filing yet")
                    if (ticker == "FIXA" and grid_date == MISSING_DAY)
                    else _feature_row(grid_date, "f_val", "valuation", val),
                ],
            )
        store.replace_feature_values(
            "*", cutoff, [_feature_row(grid_date, "f_macro", "macro", 0.1 * (index % 4))]
        )
    return store


def _fits(fit_date: date) -> dict[str, PartFit]:
    def fit(part: str, weights: dict[str, float], disabled: tuple[str, ...] = ()) -> PartFit:
        return PartFit(
            part=part,
            fit_date=fit_date,
            modules=tuple(weights),
            weights=weights,
            prior=dict(weights),
            coverage={module: 1.0 for module in weights},
            eligible={module: module not in disabled for module in weights},
            n_rows=10,
            n_dates=5,
            train_label_until=None,
            status="OK",
            disabled=disabled,
        )

    return {
        "excess": fit(
            "excess",
            {"price": 0.3, "fundamental": 0.0, "valuation": 0.25, "events": 0.0, "news": 0.0,
             "baseline_ticker_mean": 0.1},
        ),
        "spy": fit("spy", {"regime": 0.0, "baseline_market_mean": 0.5}, ("regime",)),
    }


@pytest.fixture()
def world(tmp_path: Path):
    """A data dir with a fixture store, a written dataset and a saved fixture model."""
    data_dir = tmp_path / "data"
    with _fixture_store(data_dir) as store:
        build = build_dataset(
            store, _tickers(), _settings(data_dir), CONFIG, REGISTRY, TODAY,
            Path(__file__).resolve().parents[1] / "configs",
            built_at=datetime(2025, 5, 2, 12, tzinfo=timezone.utc),
        )
    paths = write_dataset(build, data_dir)
    build_id = paths["dataset"].stem
    groups = feature_groups(REGISTRY, validate_module_groups(CONFIG.module_groups, REGISTRY))
    cutoff = datetime.combine(TODAY, time(21), tzinfo=timezone.utc)
    predictors = train_final(build.frame, groups, CONFIG, cutoff)
    model = FinalModel(predictors=predictors, fits=_fits(_grid()[0]))
    # The "stored" combined predictions: the fixture model on every dataset row.
    stock, market = model.module_values(build.frame)
    records = combine_block(stock, market, model.fits["excess"], model.fits["spy"], build_id)
    combined = combined_frame(records)
    core = [n for n, i in build.manifest["features"].items() if i["tier_window"] == "core"]
    created = datetime(2025, 5, 2, 13, tzinfo=timezone.utc)
    info = {
        "created_at": created.isoformat(),
        "dataset_build_id": build_id,
        "label_until": cutoff.isoformat(),
        "config_hashes": dict(FIXTURE_FILE_HASHES),
        "integrity_core_features": core,
        "eval_summary": {
            "eval_id": "eval_fixture",
            "ci_level": 0.9,
            "skill": {"y_total": {"r2_vs_zero": -0.05, "r2_ci_low": -0.09, "r2_ci_high": -0.01,
                                  "beats_zero": False}},
            "coverage": {"0.5": {"coverage": 0.47, "n": 9}, "0.8": {"coverage": 0.75, "n": 9},
                         "0.9": {"coverage": 0.86, "n": 9}},
            "verdict": [],
        },
        "intervals": {"method": "lagged_residual_quantiles", "levels": [0.5, 0.8, 0.9],
                      "min_residuals": 3, "k": 1.0},
    }
    models_dir = tmp_path / "models"
    path = save_model(models_dir, created, model, {}, info, {"count": 0, "quantiles": {}}, "#\n")
    with Store(data_dir) as store:
        store.replace_combined(
            weights_frame(list(model.fits.values()), build_id), combined
        )
    return SimpleNamespace(
        data_dir=data_dir, models_dir=models_dir, path=path, build=build, build_id=build_id,
        combined=combined, core=core, tmp=tmp_path,
    )


def _specs(*tickers: str) -> list[pr.TickerSpec]:
    return pr.resolve_tickers(list(tickers), _tickers(), SECTOR, SECTOR_ETF)


def _forecasts(world, as_of: date, *tickers: str) -> tuple[list[pr.Forecast], pd.DataFrame]:
    bundle = pr.load_bundle(world.path)
    specs = _specs(*tickers)
    with Store(world.data_dir) as store:
        frame = pr.prediction_frame(store, specs, as_of, REGISTRY, HORIZON, world.core)
        status = pr.feature_status_rows(store, specs, as_of)
        pool = cli._interval_pool(store.read_combined_predictions(), world.build.frame)
        forecasts = pr.make_forecasts(
            store, bundle, specs, frame, status, REGISTRY, pool, "fixture", [],
            datetime(2025, 5, 3, tzinfo=timezone.utc),
        )
    return forecasts, frame


# --------------------------------------------------------------------------- as_of


def test_latest_grid_is_the_last_friday_whose_cutoff_passed() -> None:
    friday = date(2026, 12, 11)
    before = datetime(2026, 12, 11, 20, 59, tzinfo=timezone.utc)
    after = datetime(2026, 12, 11, 21, 0, tzinfo=timezone.utc)
    assert pr.resolve_as_of("latest-grid", before) == date(2026, 12, 4)
    assert pr.resolve_as_of("latest-grid", after) == friday
    assert pr.resolve_as_of("latest-grid", datetime(2026, 12, 14, 3, tzinfo=timezone.utc)) == (
        friday
    )
    assert pr.resolve_as_of("2026-12-04", before) == date(2026, 12, 4)
    with pytest.raises(pr.PredictError, match="Thursday"):
        pr.resolve_as_of("2026-12-10", after)
    with pytest.raises(pr.PredictError, match="has not passed"):
        pr.resolve_as_of("2026-12-11", before)
    assert pr.target_week(date(2026, 12, 4), 12) == (date(2027, 2, 22), date(2027, 2, 26))


# --------------------------------------------------------------------------- same features


def test_predicting_a_dataset_row_reproduces_the_stored_combined_prediction(world) -> None:
    as_of = date(2025, 3, 28)
    forecasts, frame = _forecasts(world, as_of, "FIXA", "FIXB")
    dataset = world.build.frame
    for forecast in forecasts:
        assert forecast.status == "OK"
        stored = world.combined.loc[
            (world.combined["ticker"] == forecast.ticker)
            & (world.combined["grid_date"] == as_of)
        ].iloc[0]
        assert forecast.y_total_hat == stored["y_total_hat"]  # exact
        assert forecast.y_spy_hat == stored["y_spy_hat"]
        assert forecast.integrity_score == stored["integrity_score"]
        row = dataset.loc[(dataset["ticker"] == forecast.ticker) & (dataset["grid_date"] == as_of)]
        mine = frame.loc[frame["ticker"] == forecast.ticker]
        for column in ("base_day", "base_close", "f_tech", "f_val", "f_macro", "integrity_score"):
            assert mine[column].iloc[0] == row[column].iloc[0]
        assert forecast.price_hat == pytest.approx(stored["base_close"] * math.exp(
            stored["y_total_hat"]), rel=1e-15)
        assert forecast.intervals["status"] == "OK"
        assert forecast.coverage_history["0.9"] == 0.86
    assert "did NOT beat the no-change forecast" in forecasts[0].disclaimer
    assert "-0.050" in forecasts[0].disclaimer and "-0.090..-0.010" in forecasts[0].disclaimer


def test_missing_feature_stays_nan_and_is_listed_with_its_reason(world) -> None:
    forecasts, frame = _forecasts(world, MISSING_DAY, "FIXA")
    assert math.isnan(frame["f_val"].iloc[0])
    forecast = forecasts[0]
    assert forecast.status == "OK"
    assert {"feature": "f_val", "module": "valuation", "reason": "fixture: no filing yet"} in (
        forecast.missing_used
    )
    assert forecast.module_presence["valuation"]["present"] == 0
    stored = world.combined.loc[
        (world.combined["ticker"] == "FIXA") & (world.combined["grid_date"] == MISSING_DAY)
    ].iloc[0]
    assert forecast.y_total_hat == stored["y_total_hat"]


def test_missing_base_close_refuses(world) -> None:
    forecasts, _ = _forecasts(world, NO_CLOSE_DAY, "FIXA", "FIXB")
    by_ticker = {forecast.ticker: forecast for forecast in forecasts}
    assert by_ticker["FIXA"].status == "OK"
    assert by_ticker["FIXB"].status == "REFUSED"
    assert by_ticker["FIXB"].y_total_hat is None and by_ticker["FIXB"].price_hat is None
    assert "no close of FIXB" in by_ticker["FIXB"].reason


# --------------------------------------------------------------------------- model checks


def test_registry_mismatch_refuses_and_config_hash_mismatch_warns(world) -> None:
    bundle = pr.load_bundle(world.path)
    assert pr.registry_problems(bundle, REGISTRY) == []
    smaller = {name: spec for name, spec in REGISTRY.items() if name != "f_val"}
    problems = pr.registry_problems(bundle, smaller)
    assert problems and "f_val" in problems[0]
    assert pr.config_warnings(bundle, FIXTURE_FILE_HASHES) == []
    warnings = pr.config_warnings(bundle, {**FIXTURE_FILE_HASHES, "tickers.yaml": "changed"})
    assert len(warnings) == 1 and "configs/tickers.yaml changed" in warnings[0]


def test_outside_ticker_needs_sector_arguments() -> None:
    with pytest.raises(pr.PredictError, match="--sector and --sector-etf"):
        pr.resolve_tickers([OUTSIDE], _tickers(), None, None)
    specs = pr.resolve_tickers(["fixa", OUTSIDE], _tickers(), "Energy", "xle")
    assert [(s.ticker, s.outside) for s in specs] == [("FIXA", False), (OUTSIDE, True)]
    assert specs[1].config.sector_etf == "XLE"


def test_universe_features_are_built_once_when_an_as_of_is_missing(world) -> None:
    calls: list[date] = []
    new_day = TODAY + timedelta(weeks=1)

    with Store(world.data_dir) as store:

        def builder(day: date) -> str:
            calls.append(day)
            later = grid_as_of(day) + timedelta(days=1)
            for ticker in UNIVERSE:
                store.replace_feature_values(
                    ticker, grid_as_of(day),
                    [_feature_row(day, "f_tech", "technical", 0.1, computed=later),
                     _feature_row(day, "f_val", "valuation", 0.2, computed=later)],
                )
            store.replace_feature_values(
                "*", grid_as_of(day), [_feature_row(day, "f_macro", "macro", 0.3, computed=later)]
            )
            return "fixture build"

        # Rows computed before their own as_of do not count as present.
        early = grid_as_of(new_day) - timedelta(hours=1)
        for ticker in UNIVERSE:
            store.replace_feature_values(
                ticker, grid_as_of(new_day),
                [_feature_row(new_day, "f_tech", "technical", 0.0, computed=early),
                 _feature_row(new_day, "f_val", "valuation", 0.0, computed=early)],
            )

        note = pr.ensure_universe_features(store, list(UNIVERSE), new_day, REGISTRY, builder)
        assert calls == [new_day] and "fixture build" in note
        assert "computed before the as_of" in note
        note = pr.ensure_universe_features(store, list(UNIVERSE), new_day, REGISTRY, builder)
        assert calls == [new_day] and "no build needed" in note


# --------------------------------------------------------------------------- log and score


def test_prediction_log_is_idempotent_and_score_marks_coverage(world) -> None:
    as_of = date(2025, 3, 28)
    forecasts, _ = _forecasts(world, as_of, "FIXA")
    forecast = forecasts[0]
    week = pr.target_week(as_of, HORIZON)
    days = _weekdays(*week)
    realized = sum(_close("FIXA", day) for day in days) / len(days)
    # Known intervals: 50% misses (above the realized price), 80% and 90% cover it.
    forecast.intervals = {
        "price_lower_50": realized + 1.0, "price_upper_50": realized + 2.0,
        "price_lower_80": realized - 1.0, "price_upper_80": realized + 1.0,
        "price_lower_90": realized - 2.0, "price_upper_90": realized + 2.0,
    }
    created = datetime(2025, 5, 3, tzinfo=timezone.utc)
    with Store(world.data_dir) as store:
        inserted, first = store.log_prediction(pr.log_row(forecast, created))
        again, second = store.log_prediction(pr.log_row(forecast, created + timedelta(hours=1)))
        assert inserted and not again
        assert first["prediction_id"] == second["prediction_id"]
        later = pr.Forecast(**{**forecast.__dict__, "as_of": TODAY,
                               "as_of_time": grid_as_of(TODAY),
                               "target_week_start": TODAY + timedelta(days=10),
                               "target_week_end": TODAY + timedelta(days=14)})
        store.log_prediction(pr.log_row(later, created))
        log = store.read_prediction_log()
        assert len(log) == 2
        from stockforecast.train.dataset import price_context

        result = pr.score_log(
            store, log, price_context(store), {forecast.model_id: "2025-04-25T21:00:00+00:00"}
        )
    assert len(result.scored) == 1 and len(result.pending) == 1
    row = result.scored.iloc[0]
    assert row["realized_avg_close"] == pytest.approx(realized)
    assert (row["covered_50"], row["covered_80"], row["covered_90"]) == (False, True, True)
    assert bool(row["in_sample"]) and result.totals["in_sample"] == 1
    assert row["error_pct"] == pytest.approx((forecast.price_hat / realized - 1) * 100)
    assert row["no_change_error_pct"] == pytest.approx((forecast.base_close / realized - 1) * 100)
    assert result.totals["coverage_50"]["covered"] == 0.0
    assert result.totals["coverage_90"]["covered"] == 1.0
    assert result.pending.iloc[0]["scorable_from"] == "2025-05-09 21:00 UTC"


# --------------------------------------------------------------------------- CLI


def _cli_env(world, monkeypatch) -> CliRunner:
    namespace = SimpleNamespace(
        settings=_settings(world.data_dir), tickers=_tickers(), secrets={}
    )
    monkeypatch.setattr(cli, "load_settings", lambda: namespace)
    monkeypatch.setattr(cli, "_dataset_registry", lambda: REGISTRY)
    monkeypatch.setattr(cli, "PREDICTIONS_DIR", world.tmp / "predictions")
    monkeypatch.setattr(model_registry, "MODELS_DIR", world.models_dir)
    monkeypatch.setattr(
        "stockforecast.train.dataset.config_hashes", lambda _dir: dict(FIXTURE_FILE_HASHES)
    )

    def no_fetch(*_args, **_kwargs):
        raise AssertionError("predict --no-fetch must not fetch")

    monkeypatch.setattr(cli, "_predict_fetch", no_fetch)
    return CliRunner()


def test_cli_predict_prints_every_section_and_logs_once(world, monkeypatch) -> None:
    runner = _cli_env(world, monkeypatch)
    args = ["predict", "FIXA", "--no-fetch", "--as-of", "2025-03-28"]
    first = runner.invoke(cli.app, args)
    assert first.exit_code == 0, first.output
    for text in ("-- Forecast --", "-- Contributions --", "-- Integrity --",
                 "-- Data freshness (visible at as_of) --", "-- Skill --",
                 "90% interval:", "historically covered 86%", "w_zero",
                 "regime                 w 0.000", "(disabled)",
                 "did NOT beat the no-change forecast", ": identical.",
                 "prediction_log: added"):
        assert text in first.output, text
    written = sorted((world.tmp / "predictions").iterdir())
    assert [p.suffix for p in written] == [".json", ".md"]
    payload = json.loads(written[0].read_text())
    assert payload["ticker"] == "FIXA" and payload["status"] == "OK"

    second = runner.invoke(cli.app, args)
    assert second.exit_code == 0, second.output
    assert "already logged" in second.output and "no new row" in second.output
    with Store(world.data_dir, read_only=True) as store:
        assert len(store.read_prediction_log()) == 1

    scored = runner.invoke(cli.app, ["predict", "score"])
    assert scored.exit_code == 0, scored.output
    assert "Totals: 1 scored" in scored.output


def test_cli_outside_ticker_needs_sector_and_prints_the_warning(world, monkeypatch) -> None:
    runner = _cli_env(world, monkeypatch)
    refused = runner.invoke(cli.app, ["predict", OUTSIDE, "--no-fetch", "--as-of", "2025-03-28"])
    assert refused.exit_code == 1
    assert "--sector and --sector-etf" in refused.output

    def fake_rows(store, service, spec, as_of, sectors):
        assert spec.ticker == OUTSIDE and set(sectors) == set(UNIVERSE)
        return [_feature_row(as_of, "f_tech", "technical", 0.4),
                _feature_row(as_of, "f_val", "valuation", None, "fixture: outside")]

    monkeypatch.setattr(pr, "outside_feature_rows", fake_rows)
    monkeypatch.setattr(cli, "FeatureService", lambda store: None)
    result = runner.invoke(
        cli.app,
        ["predict", OUTSIDE, "--no-fetch", "--as-of", "2025-03-28",
         "--sector", SECTOR, "--sector-etf", SECTOR_ETF],
    )
    assert result.exit_code == 0, result.output
    assert "outside the training universe: the model never saw this company" in result.output
    assert "f_val [valuation]: fixture: outside" in result.output


def test_cli_registry_mismatch_refuses(world, monkeypatch) -> None:
    runner = _cli_env(world, monkeypatch)
    monkeypatch.setattr(
        cli, "_dataset_registry", lambda: {k: v for k, v in REGISTRY.items() if k != "f_tech"}
    )
    result = runner.invoke(cli.app, ["predict", "FIXA", "--no-fetch", "--as-of", "2025-03-28"])
    assert result.exit_code == 1
    assert "refusing to predict" in result.output and "f_tech" in result.output


def test_cli_config_hash_mismatch_warns(world, monkeypatch) -> None:
    runner = _cli_env(world, monkeypatch)
    monkeypatch.setattr(
        "stockforecast.train.dataset.config_hashes",
        lambda _dir: {**FIXTURE_FILE_HASHES, "features.yaml": "edited"},
    )
    result = runner.invoke(cli.app, ["predict", "FIXA", "--no-fetch", "--as-of", "2025-03-28"])
    assert result.exit_code == 0, result.output
    assert "WARNING: configs/features.yaml changed since the model was trained" in result.output
