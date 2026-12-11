"""`report visual` on a small fixture store, dataset, model and evaluation report (no network)."""

from __future__ import annotations

import base64
import hashlib
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.calendar_utils import grid_as_of
from stockforecast.evaluate.eval_report import build_eval_report, write_tables
from stockforecast.evaluate.module_report import evaluation_frame
from stockforecast.evaluate.visual import system
from stockforecast.evaluate.visual.context import Context
from stockforecast.evaluate.visual.inputs import load_inputs
from stockforecast.evaluate.visual.report import figure_specs, render_figures, render_html
from stockforecast.features.types import FeatureSpec
from stockforecast.models import registry as model_registry
from stockforecast.models.registry import save_model
from stockforecast.settings import ProjectSettings, TickerConfig
from stockforecast.store import Store
from stockforecast.train.combine import run_combine
from stockforecast.train.dataset import build_dataset, write_dataset
from stockforecast.train.final import FinalModel, train_final
from stockforecast.train.model_config import (
    CombineConfig,
    EvaluateConfig,
    ModelConfig,
    PredictorConfig,
    TierThresholds,
    WalkForwardConfig,
    feature_groups,
    validate_module_groups,
)
from stockforecast.train.walk_forward import available_modules, run_walk_forward

UNIVERSE = ("AAPL", "FIXB", "FIXC", "FIXD", "FIXE", "FIXF")
SECTOR, SECTOR_ETF = "Technology", "XLK"
TODAY = date(2025, 6, 27)
HORIZON = 2
WINDOW, WARMUP = 18, 6
MIN_UNIVERSE = 5
COMPUTED = datetime(2025, 7, 1, tzinfo=timezone.utc)
REGISTRY = {
    "f_tech": FeatureSpec("f_tech", "technical", "fixture", 1, ("price_daily",), False, False),
    "f_mom": FeatureSpec("f_mom", "technical", "fixture", 1, ("price_daily",), False, False),
    "f_fund": FeatureSpec("f_fund", "fundamental", "fixture", 1, ("edgar_fact",), False, False),
    "f_val": FeatureSpec("f_val", "valuation", "fixture", 1, ("edgar_fact", "price_daily"),
                         False, False),
    "f_macro": FeatureSpec("f_macro", "macro", "fixture", 1, ("fred_series",), False, False),
}
CONFIG = ModelConfig(
    tiers=TierThresholds(),
    module_groups={"price": ["technical"], "fundamental": ["fundamental"],
                   "valuation": ["valuation"], "regime": ["macro"]},
    walk_forward=WalkForwardConfig(min_train_dates=3, min_train_rows=12, min_ticker_labels=2,
                                   retrain_every_weeks=2),
    predictor=PredictorConfig(max_iter=15, min_samples_leaf_floor=3),
    combine=CombineConfig(min_weight_dates=3, retrain_every_weeks=2),
    evaluate=EvaluateConfig(bootstrap_resamples=60, placebo_permutations=30, min_residuals=5),
)
TICKERS_ARG = "AAPL,FIXB"


def _weekdays(start: date, end: date) -> list[date]:
    days, day = [], start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _close(key: str, day: date) -> float:
    base = {"SPY": 500.0, SECTOR_ETF: 200.0}.get(key, 50.0 + 10.0 * (sum(map(ord, key)) % 7))
    n = day.toordinal()
    seed = sum(map(ord, key))
    return base * (1 + 0.04 * math.sin(n / 9.0 + seed) + 0.0004 * (n % 300))


def _price_rows(scope: str, key: str, days: list[date]) -> list[dict]:
    return [
        {
            "scope": scope, "dataset": "price_daily", "key": key, "field": "close",
            "event_time": day,
            "available_time": datetime.combine(day, time(21), tzinfo=timezone.utc),
            "value_num": _close(key, day), "value_text": None, "source": "test_fixture",
            "fetched_at": COMPUTED,
        }
        for day in days
    ]


def _feature(grid_date: date, name: str, module: str, value: float | None) -> dict:
    return {
        "grid_date": grid_date, "computed_at": COMPUTED, "run_id": "fixture", "feature": name,
        "module": module, "value": value, "status": "OK" if value is not None else "MISSING",
        "reason": None if value is not None else "fixture: missing",
    }


def _grid() -> list[date]:
    return [TODAY - timedelta(weeks=week) for week in range(WINDOW + WARMUP - 1, -1, -1)]


def _settings(data_dir: Path) -> ProjectSettings:
    return ProjectSettings(
        window_weeks=WINDOW, warmup_weeks=WARMUP, horizon_weeks=HORIZON, data_dir=data_dir,
        models_dir=data_dir, lag_weeks_for_weight_learning=0, grid_mode="rolling",
    )


def _tickers() -> list[TickerConfig]:
    return [TickerConfig(ticker=t, sector=SECTOR, sector_etf=SECTOR_ETF) for t in UNIVERSE]


def _fixture_store(data_dir: Path) -> None:
    days = _weekdays(date(2024, 11, 1), TODAY)
    with Store(data_dir) as store:
        rows = _price_rows("global", "SPY", days) + _price_rows("sector", SECTOR_ETF, days)
        for ticker in UNIVERSE:
            rows += _price_rows("ticker", ticker, days)
        store.write_observations(pd.DataFrame(rows, dtype=object), "fixture-run")
        run_id = store.begin_run("fixture coverage")
        store.record_coverage(
            "global", "price_daily", "SPY", "test_fixture", days[0], TODAY, "OK", None, 1, run_id
        )
        for index, grid_date in enumerate(_grid()):
            cutoff = grid_as_of(grid_date)
            for number, ticker in enumerate(UNIVERSE):
                store.replace_feature_values(
                    ticker,
                    cutoff,
                    [
                        _feature(grid_date, "f_tech", "technical", math.sin(index + 2 * number)),
                        _feature(grid_date, "f_mom", "technical", math.cos(index * number)),
                        _feature(grid_date, "f_fund", "fundamental", 0.1 * number - 0.01 * index),
                        _feature(grid_date, "f_val", "valuation",
                                 None if (index + number) % 9 == 0 else 0.2 * index - number),
                    ],
                )
            store.replace_feature_values(
                "*", cutoff, [_feature(grid_date, "f_macro", "macro", 0.1 * (index % 5))]
            )


def _log_row(model_id: str, ticker: str, as_of: date, base: float, y_hat: float) -> dict:
    weeks = timedelta(weeks=HORIZON)
    start = as_of + weeks - timedelta(days=4)
    row = {
        "prediction_id": f"pred_fixture_{ticker}_{as_of}", "created_at": COMPUTED,
        "model_id": model_id, "ticker": ticker,
        "as_of": grid_as_of(as_of), "base_day": as_of, "base_close": base,
        "target_week_start": start, "target_week_end": as_of + weeks,
        "y_total_hat": y_hat, "price_hat": base * math.exp(y_hat),
        "weight_coverage": 1.0, "integrity_score": 1.0, "outside_universe": False,
    }
    for tag, width in (("50", 0.03), ("80", 0.06), ("90", 0.09)):
        row[f"price_lower_{tag}"] = base * math.exp(y_hat - width)
        row[f"price_upper_{tag}"] = base * math.exp(y_hat + width)
    return row


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("visual")
    data_dir = tmp / "data"
    _fixture_store(data_dir)
    with Store(data_dir) as store:
        build = build_dataset(
            store, _tickers(), _settings(data_dir), CONFIG, REGISTRY, TODAY,
            Path(__file__).resolve().parents[1] / "configs",
            built_at=datetime(2025, 7, 2, 12, tzinfo=timezone.utc),
        )
    paths = write_dataset(build, data_dir)
    build_id = paths["dataset"].stem
    groups = feature_groups(REGISTRY, validate_module_groups(CONFIG.module_groups, REGISTRY))
    walk = run_walk_forward(build.frame, groups, CONFIG, available_modules(CONFIG), build_id)
    combined = run_combine(build.frame, walk.predictions, CONFIG, build_id)
    with Store(data_dir) as store:
        store.replace_module_predictions(available_modules(CONFIG), walk.predictions)
        store.replace_combined(combined.weights, combined.predictions)
    cutoff = datetime.combine(TODAY, time(21), tzinfo=timezone.utc)
    final = FinalModel(
        predictors=train_final(build.frame, groups, CONFIG, cutoff),
        fits={fit.part: fit for fit in combined.fits[-2:]},
    )
    created = datetime(2025, 7, 2, 13, tzinfo=timezone.utc)
    info = {
        "created_at": created.isoformat(), "dataset_build_id": build_id,
        "label_until": cutoff.isoformat(), "eval_id": "eval_fixture",
        "intervals": {"method": "lagged_residual_quantiles", "levels": [0.5, 0.8, 0.9],
                      "min_residuals": 5, "k": 1.0},
    }
    models_dir = tmp / "models"
    path = save_model(models_dir, created, final, {}, info, {"count": 0, "quantiles": {}}, "#\n")
    frame, _, _ = evaluation_frame(build.frame, "window", WINDOW)
    report = build_eval_report(frame, walk.predictions, combined.predictions, CONFIG, HORIZON,
                               MIN_UNIVERSE, build_id)
    reports_dir = tmp / "reports"
    (reports_dir / "eval_fixture").mkdir(parents=True)
    write_tables(report, reports_dir / "eval_fixture")
    grid = _grid()
    with Store(data_dir) as store:
        # one scorable (target week passed) and one pending forecast
        store.log_prediction(_log_row(path.name, "AAPL", grid[8], 60.0, 0.01))
        store.log_prediction(_log_row(path.name, "AAPL", grid[-1], 61.0, 0.02))
        store.log_prediction(_log_row(path.name, "FIXB", grid[-1], 55.0, -0.01))
    return SimpleNamespace(data_dir=data_dir, models_dir=models_dir, reports_dir=reports_dir,
                           model_path=path, build=build)


def _inputs(world, tickers=("AAPL", "FIXB")):
    return load_inputs(world.data_dir, world.models_dir, world.reports_dir, "latest",
                       list(tickers), REGISTRY, CONFIG, WINDOW, MIN_UNIVERSE)


def _folder_hash(folder: Path) -> dict[str, str]:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*")) if p.is_file()
    }


def _cli(world, monkeypatch) -> CliRunner:
    namespace = SimpleNamespace(settings=_settings(world.data_dir), tickers=_tickers(), secrets={})
    monkeypatch.setattr(cli, "load_settings", lambda: namespace)
    monkeypatch.setattr(cli, "_dataset_registry", lambda: REGISTRY)
    monkeypatch.setattr(cli, "load_model_config", lambda: CONFIG)
    monkeypatch.setattr(cli, "load_feature_config", lambda: {"xs": {"min_universe": MIN_UNIVERSE}})
    monkeypatch.setattr(cli, "REPORTS_DIR", world.reports_dir)
    monkeypatch.setattr(model_registry, "MODELS_DIR", world.models_dir)
    return CliRunner()


def test_report_visual_writes_every_figure_into_one_offline_page(world, monkeypatch) -> None:
    runner = _cli(world, monkeypatch)
    model_before = _folder_hash(world.model_path)
    with Store(world.data_dir, read_only=True) as store:
        log_before = len(store.read_prediction_log())
        combined_before = len(store.read_combined_predictions())
    result = runner.invoke(
        cli.app, ["report", "visual", "--model", "latest", "--tickers", TICKERS_ARG]
    )
    assert result.exit_code == 0, result.output
    folders = sorted(world.reports_dir.glob("visual_*"))
    assert len(folders) == 1
    folder = folders[0]
    page = (folder / "index.html").read_text(encoding="utf-8")
    expected = {f"{spec.key}.png" for spec in figure_specs(TICKERS_ARG.split(","))}
    written = {p.name for p in folder.glob("*.png")}
    assert written == expected, result.output
    assert "http" not in page
    assert "<script" not in page.lower()
    assert page.count("data:image/png;base64,") == len(expected)
    flat = page.replace("\n", "")
    for name in expected:
        assert base64.b64encode((folder / name).read_bytes()).decode("ascii") in flat
    assert "İçindekiler" in page
    # read-only: the model folder (no illustrative tree saved) and the store are unchanged
    assert _folder_hash(world.model_path) == model_before
    assert not list(world.model_path.rglob("*tree*"))
    with Store(world.data_dir, read_only=True) as store:
        assert len(store.read_prediction_log()) == log_before
        assert len(store.read_combined_predictions()) == combined_before


def test_missing_inputs_give_turkish_placeholders(world) -> None:
    inputs = _inputs(world)
    inputs.eval_tables = {}
    inputs.eval_dir = None
    inputs.prediction_log = inputs.prediction_log.iloc[0:0]
    inputs.live, inputs.live_note = None, "prediction_log boş"
    results = {r.key: r for r in render_figures(inputs, ["AAPL"])}
    for key in ("r2_forest", "ablation_forest", "calibration", "live_track_record",
                "waterfall_AAPL"):
        assert results[key].png is None
        assert results[key].note
    assert "Değerlendirme raporunda accuracy.csv yok" in results["r2_forest"].note
    assert results["system_pipeline"].png is not None
    page = render_html(list(results.values()), [], datetime(2025, 7, 3, tzinfo=timezone.utc))
    assert results["r2_forest"].note in page.replace("&#x27;", "'")
    assert "(çizilmedi)" in page


def test_pending_only_log_reports_pending_count_and_first_scorable_date(world) -> None:
    inputs = _inputs(world)
    log = inputs.prediction_log
    pending = log.loc[pd.to_datetime(log["as_of"]).dt.date == _grid()[-1]]
    with Store(world.data_dir, read_only=True) as store:
        from stockforecast.evaluate.visual.inputs import score_live

        inputs.live, _ = score_live(store, pending, world.models_dir)
    inputs.prediction_log = pending
    results = {r.key: r for r in render_figures(inputs, [])}
    note = results["live_track_record"].note
    assert results["live_track_record"].png is None
    assert f"{len(pending)} tahmin bekliyor" in note
    assert "İlk puanlanabilir zaman" in note


def test_caption_numbers_follow_the_data(world) -> None:
    inputs = _inputs(world)
    _, before = system.missingness_lines(Context(inputs))
    changed = inputs.dataset.copy()
    last = changed["grid_date"] == max(changed["grid_date"])
    changed.loc[last, "f_fund"] = np.nan
    inputs.dataset = changed
    _, after = system.missingness_lines(Context(inputs))
    assert before != after
    assert "en eksik grup temel (%100)" in after
    assert "en eksik grup temel (%100)" not in before
