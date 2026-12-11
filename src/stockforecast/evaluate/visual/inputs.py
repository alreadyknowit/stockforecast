"""Everything the visual report reads, gathered once (read-only).

Sources: the latest dataset (parquet + manifest), the derived store tables
(module_predictions, combine_weights, combined_predictions, prediction_log)
through the Store read API, raw closes and the total-return index through the
as-of layer, the model folder, the latest evaluation report CSVs and configs.
Nothing here writes anything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from stockforecast.features.types import FeatureSpec
from stockforecast.train.model_config import ModelConfig

EVAL_TABLES = (
    "accuracy",
    "ablation",
    "calibration_coverage",
    "calibration_pit",
    "comparisons",
    "ic",
    "interval_rows",
    "placebo",
    "quintiles",
)


@dataclass
class TickerPrices:
    """Raw closes and total-return index levels of one ticker (as-of the latest price time)."""

    ticker: str
    close: dict[date, float] = field(default_factory=dict)
    tr_index: dict[date, float] = field(default_factory=dict)


@dataclass
class VisualInputs:
    dataset: pd.DataFrame
    manifest: dict[str, Any]
    build_id: str
    feature_groups: dict[str, str]
    registry: dict[str, FeatureSpec]
    model_config: ModelConfig
    window_weeks: int
    min_universe: int
    module_predictions: pd.DataFrame
    combine_weights: pd.DataFrame
    combined: pd.DataFrame
    prediction_log: pd.DataFrame
    tickers: list[str]
    example_ticker: str = "AAPL"
    model_path: Path | None = None
    model_info: dict[str, Any] = field(default_factory=dict)
    model_weights: dict[str, Any] = field(default_factory=dict)
    eval_dir: Path | None = None
    eval_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    prices: dict[str, TickerPrices] = field(default_factory=dict)
    price_time: datetime | None = None
    live: Any = None  # infer.predict.ScoreResult or None
    live_note: str | None = None
    # ticker -> dataset-shaped row rebuilt from stored features at the as_of of its latest
    # prediction_log entry (the `predict` code path, read-only), for the waterfall.
    latest_frames: dict[str, pd.DataFrame] = field(default_factory=dict)


def read_eval_tables(folder: Path | None) -> dict[str, pd.DataFrame]:
    """The evaluation CSVs of one report folder (a '# ...' banner line is skipped)."""
    tables: dict[str, pd.DataFrame] = {}
    if folder is None:
        return tables
    for name in EVAL_TABLES:
        path = Path(folder) / f"{name}.csv"
        if path.is_file():
            tables[name] = pd.read_csv(path, comment="#")
    return tables


def find_eval_dir(reports_dir: Path, model_info: dict[str, Any]) -> Path | None:
    """The model's own evaluation folder if it exists, else the newest reports/eval_*."""
    reports_dir = Path(reports_dir)
    own = model_info.get("eval_id")
    if own and (reports_dir / own).is_dir():
        return reports_dir / own
    folders = sorted(p for p in reports_dir.glob("eval_*") if p.is_dir())
    return folders[-1] if folders else None


def read_model_folder(path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    if path is None:
        return {}, {}
    info_path = Path(path) / "info.json"
    weights_path = Path(path) / "weights.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    weights = (
        json.loads(weights_path.read_text(encoding="utf-8")) if weights_path.is_file() else {}
    )
    return info, weights


def load_ticker_prices(store: Any, tickers: list[str]) -> tuple[dict[str, TickerPrices],
                                                                datetime | None]:
    """Raw closes and TR index levels via the as-of layer, at the latest stored SPY price time."""
    from stockforecast.asof import AsOfPanel
    from stockforecast.asof.ledger import LedgerView
    from stockforecast.train.dataset import DatasetError, price_context
    from stockforecast.train.target import PriceSeries

    try:
        context = price_context(store)
    except DatasetError:
        return {}, None
    prices: dict[str, TickerPrices] = {}
    for ticker in tickers:
        series = PriceSeries.from_panel(
            AsOfPanel(store, "ticker", "price_daily", ticker),
            context.latest_price_time,
            context.calendar,
            LedgerView(store, "ticker", "price_daily", ticker),
        )
        prices[ticker] = TickerPrices(
            ticker=ticker,
            close=dict(series.close),
            tr_index={row.day: float(row.level) for row in series.index.rows},
        )
    return prices, context.latest_price_time


def score_live(store: Any, log: pd.DataFrame, models_dir: Path) -> tuple[Any, str | None]:
    """Score the prediction log with the predict step's own rules (read-only)."""
    from stockforecast.infer.predict import score_log
    from stockforecast.train.dataset import DatasetError, price_context

    if log.empty:
        return None, "prediction_log boş"
    try:
        context = price_context(store)
    except DatasetError as error:
        return None, f"fiyat bağlamı yok: {error}"
    until: dict[str, Any] = {}
    for model_id in sorted(set(log["model_id"])):
        info, _ = read_model_folder(Path(models_dir) / str(model_id))
        if info.get("label_until"):
            until[str(model_id)] = info["label_until"]
    return score_log(store, log, context, until), None


def latest_log_rows(log: pd.DataFrame, model_id: str | None) -> dict[str, pd.Series]:
    """Per ticker: the newest prediction_log row of this model (else of any model)."""
    result: dict[str, pd.Series] = {}
    if log.empty:
        return result
    for ticker, rows in log.groupby("ticker"):
        own = rows.loc[rows["model_id"] == model_id] if model_id else rows.iloc[0:0]
        chosen = own if not own.empty else rows
        result[str(ticker)] = chosen.sort_values(["as_of", "created_at"]).iloc[-1]
    return result


def latest_prediction_frames(
    store: Any,
    log: pd.DataFrame,
    tickers: list[str],
    manifest: dict[str, Any],
    registry: dict[str, FeatureSpec],
    model_id: str | None,
    core: list[str] | None,
) -> dict[str, pd.DataFrame]:
    """The `predict` input row of each ticker's latest logged forecast (stored features only)."""
    from stockforecast.infer.predict import TickerSpec, prediction_frame
    from stockforecast.settings import TickerConfig

    configs = {
        str(item["ticker"]): TickerConfig(
            ticker=str(item["ticker"]), sector=str(item["sector"]),
            sector_etf=str(item["sector_etf"]),
        )
        for item in manifest.get("tickers", [])
    }
    rows = latest_log_rows(log, model_id)
    frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        if ticker not in rows or ticker not in configs:
            continue
        as_of = pd.Timestamp(rows[ticker]["as_of"]).date()
        frames[ticker] = prediction_frame(
            store, [TickerSpec(configs[ticker], outside=False)], as_of, registry,
            int(manifest.get("horizon_weeks", 12)), core,
        )
    return frames


def load_inputs(
    data_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    model: str | None,
    tickers: list[str],
    registry: dict[str, FeatureSpec],
    model_config: ModelConfig,
    window_weeks: int,
    min_universe: int,
    example_ticker: str = "AAPL",
) -> VisualInputs:
    """Read every input of the visual report (never writes)."""
    from stockforecast.models.registry import resolve
    from stockforecast.store import Store
    from stockforecast.train.dataset import load_latest

    loaded = load_latest(data_dir)
    model_path = resolve(models_dir, model) if model else None
    info, weights = read_model_folder(model_path)
    eval_dir = find_eval_dir(reports_dir, info)
    groups = {name: str(item["group"]) for name, item in loaded.manifest["features"].items()}
    in_dataset = set(loaded.frame["ticker"])
    example = example_ticker if example_ticker in in_dataset else sorted(in_dataset)[0]
    wanted = sorted({*[t for t in tickers if t in in_dataset], example})
    with Store(data_dir, read_only=True) as store:
        module_predictions = store.read_module_predictions()
        combine_weights = store.read_combine_weights()
        combined = store.read_combined_predictions()
        log = store.read_prediction_log()
        prices, price_time = load_ticker_prices(store, wanted)
        live, live_note = score_live(store, log, models_dir)
        latest_frames = latest_prediction_frames(
            store, log, [t for t in tickers if t in in_dataset], loaded.manifest, registry,
            model_path.name if model_path else None, info.get("integrity_core_features"),
        )
    return VisualInputs(
        dataset=loaded.frame,
        manifest=loaded.manifest,
        build_id=loaded.paths["dataset"].stem,
        feature_groups=groups,
        registry=registry,
        model_config=model_config,
        window_weeks=window_weeks,
        min_universe=min_universe,
        module_predictions=module_predictions,
        combine_weights=combine_weights,
        combined=combined,
        prediction_log=log,
        tickers=tickers,
        example_ticker=example,
        model_path=model_path,
        model_info=info,
        model_weights=weights,
        eval_dir=eval_dir,
        eval_tables=read_eval_tables(eval_dir),
        prices=prices,
        price_time=price_time,
        live=live,
        live_note=live_note,
        latest_frames=latest_frames,
    )


__all__ = [
    "EVAL_TABLES",
    "TickerPrices",
    "VisualInputs",
    "find_eval_dir",
    "latest_log_rows",
    "load_inputs",
    "read_eval_tables",
]
