"""Forecast one or more tickers with a saved final model, honestly.

The prediction row of a ticker is assembled with the same code as the modeling
dataset (``train.dataset``): stored feature_values at exactly grid_as_of(as_of),
the Prompt 11 target rules for base_day / base close / target week, and the
integrity score over the core features of the model's dataset. Missing features
stay NaN, exactly as in training. Stored facts are read through the asof
package only; this module never opens DuckDB itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.asof import AsOfPanel, LedgerView, news_items, stored_feature_values
from stockforecast.calendar_utils import grid_as_of
from stockforecast.evaluate.intervals import NO_INTERVAL, forecast_interval, level_tag
from stockforecast.features.types import GLOBAL_TICKER, FeatureSpec
from stockforecast.settings import TickerConfig
from stockforecast.store import Store
from stockforecast.train.combine import MARKET_MODULES, PART_EXCESS, PART_SPY, STOCK_MODULES
from stockforecast.train.dataset import (
    DATASETS_DIR,
    META_COLUMNS,
    PriceContext,
    assemble_frame,
    feature_columns,
    grid_feature_rows,
    integrity_scores,
    missing_feature_pairs,
    price_context,
    target_records,
    wide_features,
)
from stockforecast.train.final import FinalModel
from stockforecast.train.target import PriceSeries, week_bounds

LATEST_GRID = "latest-grid"
PREDICT_PHASE = "predict"
OUTSIDE_WARNING = "outside the training universe: the model never saw this company"
WATCHED_HASHES = ("features.yaml", "tickers.yaml")
PRICE_DATASET = "price_daily"
FILING_DATASET = "edgar_filing"
NEWS_DATASET = "news_company"
NEWS_RECENT_DAYS = 7
PERIODIC_FORMS = ("10-K", "10-Q")
CURRENT_FORMS = ("8-K",)


class PredictError(RuntimeError):
    """A prediction cannot be made honestly (the message says why)."""


# --------------------------------------------------------------------------- as_of


def resolve_as_of(value: str, now: datetime) -> date:
    """Grid Friday of a prediction.

    ``latest-grid``: the most recent Friday whose grid_as_of (21:00 UTC) has passed.
    A date must be a Friday whose grid_as_of has passed.
    """
    now = now.astimezone(timezone.utc)
    if value == LATEST_GRID:
        friday = now.date() - timedelta(days=(now.date().weekday() - 4) % 7)
        if grid_as_of(friday) > now:
            friday -= timedelta(weeks=1)
        return friday
    try:
        day = date.fromisoformat(value)
    except ValueError as error:
        raise PredictError(f"--as-of must be {LATEST_GRID} or YYYY-MM-DD, got {value!r}") from error
    if day.weekday() != 4:
        raise PredictError(f"--as-of {day} is a {day:%A}; it must be a grid Friday")
    if grid_as_of(day) > now:
        raise PredictError(
            f"--as-of {day}: grid_as_of {grid_as_of(day):%Y-%m-%d %H:%M} UTC has not passed yet"
        )
    return day


def target_week(as_of: date, horizon_weeks: int) -> tuple[date, date]:
    """Monday..Friday week ending Friday as_of + horizon weeks (Prompt 11)."""
    return week_bounds(as_of + timedelta(weeks=horizon_weeks))


# --------------------------------------------------------------------------- tickers


@dataclass(frozen=True)
class TickerSpec:
    config: TickerConfig
    outside: bool

    @property
    def ticker(self) -> str:
        return self.config.ticker.upper()


def resolve_tickers(
    requested: list[str],
    universe: list[TickerConfig],
    sector: str | None,
    sector_etf: str | None,
) -> list[TickerSpec]:
    """Universe tickers as configured; others only with --sector and --sector-etf."""
    by_symbol = {item.ticker.upper(): item for item in universe}
    specs: list[TickerSpec] = []
    for raw in dict.fromkeys(symbol.strip().upper() for symbol in requested if symbol.strip()):
        if raw in by_symbol:
            specs.append(TickerSpec(by_symbol[raw], outside=False))
            continue
        if not sector or not sector_etf:
            raise PredictError(
                f"{raw} is not in configs/tickers.yaml; a ticker outside the training universe "
                "needs --sector and --sector-etf"
            )
        specs.append(
            TickerSpec(
                TickerConfig(ticker=raw, sector=sector, sector_etf=sector_etf.upper()),
                outside=True,
            )
        )
    if not specs:
        raise PredictError("no ticker given")
    return specs


# --------------------------------------------------------------------------- model


@dataclass
class ModelBundle:
    model_id: str
    path: Path
    model: FinalModel
    info: dict[str, Any]
    features: dict[str, Any]
    eval_text: str | None

    @property
    def created_at(self) -> datetime | None:
        value = self.info.get("created_at")
        return None if value is None else datetime.fromisoformat(value)

    def age_days(self, now: datetime) -> float | None:
        created = self.created_at
        return None if created is None else (now - created).total_seconds() / 86400.0

    @property
    def build_id(self) -> str:
        return str(self.info.get("dataset_build_id") or self.model_id)

    def used_features(self) -> dict[str, list[str]]:
        """Module -> features its predictor uses (only predictors with a fitted model)."""
        return {
            module: list(predictor.features_used)
            for module, predictor in self.model.predictors.items()
            if predictor.features_used
        }


def load_bundle(path: Path) -> ModelBundle:
    from stockforecast.models.registry import EVAL_FILE, load_model

    path = Path(path)
    info = json.loads((path / "info.json").read_text(encoding="utf-8"))
    features_path = path / "features.json"
    features = (
        json.loads(features_path.read_text(encoding="utf-8")) if features_path.is_file() else {}
    )
    eval_path = path / EVAL_FILE
    return ModelBundle(
        model_id=str(info.get("model_id") or path.name),
        path=path,
        model=load_model(path),
        info=info,
        features=features,
        eval_text=eval_path.read_text(encoding="utf-8") if eval_path.is_file() else None,
    )


def registry_problems(bundle: ModelBundle, registry: dict[str, FeatureSpec]) -> list[str]:
    """Features a predictor uses that the current registry no longer defines."""
    problems = []
    for module, names in bundle.used_features().items():
        absent = sorted(set(names) - set(registry))
        if absent:
            problems.append(f"{module}: {', '.join(absent)}")
    return problems


def config_warnings(bundle: ModelBundle, current: dict[str, str]) -> list[str]:
    saved = bundle.info.get("config_hashes") or {}
    warnings = []
    for name in WATCHED_HASHES:
        if name not in saved:
            warnings.append(f"WARNING: the model's info.json has no hash of configs/{name}")
        elif saved[name] != current.get(name):
            warnings.append(
                f"WARNING: configs/{name} changed since the model was trained "
                f"(model {saved[name][:12]}, now {str(current.get(name))[:12]})"
            )
    return warnings


def core_features(bundle: ModelBundle, data_dir: Path) -> tuple[list[str] | None, str]:
    """Core features of the integrity score: info.json, else the model's dataset manifest."""
    listed = bundle.info.get("integrity_core_features")
    if listed is not None:
        return list(listed), "model info.json"
    manifest = Path(data_dir) / DATASETS_DIR / f"{bundle.build_id}.manifest.json"
    if not manifest.is_file():
        return None, f"no {manifest.name} (integrity score is NULL)"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    core = [
        name for name, item in payload.get("features", {}).items()
        if item.get("tier_window") == "core"
    ]
    return core, f"dataset manifest {manifest.name}"


def skill_disclaimer(bundle: ModelBundle) -> str:
    """Always-printed sentence built from the model's evaluation verdict."""
    tail = " Treat the number as an experiment, not advice."
    summary = bundle.info.get("eval_summary")
    if not summary:
        return (
            "This model has no evaluation attached (run `report eval --model <id>`), so its "
            "skill is unknown." + tail
        )
    level = float(summary.get("ci_level", 0.9))
    skill = (summary.get("skill") or {}).get("y_total") or {}
    if "r2_vs_zero" in skill and "beats_zero" in skill:
        verb = "beat" if skill["beats_zero"] else "did NOT beat"
        return (
            f"In evaluation ({summary.get('eval_id')}) this model {verb} the no-change forecast "
            f"(y_total R2 vs zero {_signed(skill['r2_vs_zero'], 3)}, {level:.0%} CI "
            f"{_signed(skill.get('r2_ci_low'), 3)}..{_signed(skill.get('r2_ci_high'), 3)})." + tail
        )
    for line in summary.get("verdict", []):
        match = re.search(
            r"y_total: combined beats baseline_zero: (YES|NO) \(R2 diff ([-+0-9.]+), "
            r"(\d+)% CI ([-+0-9.]+)\.\.([-+0-9.]+)",
            line,
        )
        if match:
            verb = "beat" if match.group(1) == "YES" else "did NOT beat"
            return (
                f"In evaluation ({summary.get('eval_id')}) this model {verb} the no-change "
                f"forecast (y_total R2 vs zero {match.group(2)}, {match.group(3)}% CI "
                f"{match.group(4)}..{match.group(5)})." + tail
            )
    return (
        f"The model's evaluation ({summary.get('eval_id')}) has no y_total comparison with the "
        "no-change forecast, so its skill is unknown." + tail
    )


def historical_coverage(bundle: ModelBundle) -> dict[str, float]:
    """Nominal level (e.g. '0.9') -> realized coverage from the model's evaluation."""
    summary = bundle.info.get("eval_summary") or {}
    coverage = summary.get("coverage")
    if coverage:
        return {
            f"{float(level):g}": float(item["coverage"])
            for level, item in coverage.items()
            if item.get("coverage") is not None
        }
    text = "\n".join(summary.get("verdict", [])) + "\n" + (bundle.eval_text or "")
    match = re.search(r"nominal->actual ((?:\d+%->\d+%(?:, )?)+)", text)
    if not match:
        return {}
    return {
        f"{int(a) / 100:g}": int(b) / 100
        for a, b in re.findall(r"(\d+)%->(\d+)%", match.group(1))
    }


# --------------------------------------------------------------------------- features


def stale_or_missing_pairs(
    store: Store,
    universe: list[str],
    as_of: date,
    registry: dict[str, FeatureSpec],
) -> tuple[list[tuple[str, date, list[str], int]], int]:
    """(pairs lacking registry features at grid_as_of(as_of), rows computed before as_of).

    A stored row computed before its own cutoff may lack data that became visible
    before the cutoff, so it does not count as present.
    """
    cutoff = grid_as_of(as_of)
    naive = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
    ticker_features, global_features = feature_columns(registry)
    used = grid_feature_rows(store, universe, {as_of: naive}, [*ticker_features, *global_features])
    early = 0
    if not used.empty and "computed_at" in used.columns:
        computed = pd.to_datetime(used["computed_at"], utc=True)
        too_early = computed < pd.Timestamp(cutoff)
        early = int(too_early.sum())
        used = used.loc[~too_early]
    return missing_feature_pairs(used, universe, [as_of], registry), early


FeatureBuilder = Callable[[date], str]


def ensure_universe_features(
    store: Store,
    universe: list[str],
    as_of: date,
    registry: dict[str, FeatureSpec],
    builder: FeatureBuilder,
) -> str:
    """Build features (and xs) for the whole universe at as_of when any are missing."""
    problems, early = stale_or_missing_pairs(store, universe, as_of, registry)
    if not problems:
        return (
            f"feature_values complete for {len(universe)} universe tickers and the global row at "
            f"{grid_as_of(as_of):%Y-%m-%d %H:%M} UTC (no build needed)"
        )
    reason = f"{len(problems)} (ticker, as_of) pair(s) lack features"
    if early:
        reason += f" ({early} stored rows were computed before the as_of)"
    note = builder(as_of)
    remaining, _ = stale_or_missing_pairs(store, universe, as_of, registry)
    if remaining:
        listed = ", ".join(f"{t} ({n} missing)" for t, _, _, n in remaining[:10])
        raise PredictError(
            f"features still missing after building as_of {as_of}: {listed}"
        )
    return f"{reason}; built features for the whole universe at that as_of: {note}"


def feature_status_rows(store: Store, specs: list[TickerSpec], as_of: date) -> pd.DataFrame:
    """Stored feature rows (status, reason) of the requested universe tickers and '*'."""
    naive = grid_as_of(as_of).astimezone(timezone.utc).replace(tzinfo=None)
    symbols = [spec.ticker for spec in specs if not spec.outside]
    stored = stored_feature_values(store, [*symbols, GLOBAL_TICKER])
    if stored.empty:
        return stored
    return stored.loc[pd.to_datetime(stored["as_of"]) == naive].reset_index(drop=True)


def outside_feature_rows(
    store: Store,
    service: Any,
    spec: TickerSpec,
    as_of: date,
    universe_sectors: dict[str, str],
) -> list[dict[str, Any]]:
    """Feature rows of a ticker outside the universe, computed in memory (never stored).

    Per-ticker modules use the same FeatureService code as training; its xs features
    are ranked among the universe tickers' stored base values on that date plus itself
    (the universe's own stored xs values are not changed).
    """
    from stockforecast.features.build import XS_BASE_MODULES, base_values, xs_base_features
    from stockforecast.features.service import rows_for_storage, xs_rows_for_storage
    from stockforecast.features.types import TICKER_MODULES

    cutoff = grid_as_of(as_of)
    computation = service.compute(
        spec.ticker,
        cutoff,
        spec.config.sector,
        sector_etf=spec.config.sector_etf,
        aliases=spec.config.aliases or None,
    )
    rows = rows_for_storage(
        spec.ticker, as_of, cutoff, computation, set(TICKER_MODULES), "predict-outside"
    )
    modules = set(XS_BASE_MODULES)
    wanted = set(xs_base_features(service, modules))
    naive = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
    stored = stored_feature_values(store, list(universe_sectors))
    if not stored.empty:
        stored = stored.loc[
            (pd.to_datetime(stored["as_of"]) == naive) & stored["feature"].isin(wanted)
        ]
    sectors = {**universe_sectors, spec.ticker: spec.config.sector}
    base = base_values(stored, sectors) if not stored.empty else {}
    base[spec.ticker] = {
        row["feature"]: (row["value"], row["reason"]) for row in rows if row["feature"] in wanted
    }
    from stockforecast.features.build import service_cross_section

    xs = service_cross_section(service, base, sectors, modules)
    return [*rows, *xs_rows_for_storage(as_of, xs.get(spec.ticker, {}), "predict-outside")]


# --------------------------------------------------------------------------- rows


def prediction_frame(
    store: Store,
    specs: list[TickerSpec],
    as_of: date,
    registry: dict[str, FeatureSpec],
    horizon_weeks: int,
    core: list[str] | None,
    outside_rows: dict[str, list[dict[str, Any]]] | None = None,
    context: PriceContext | None = None,
) -> pd.DataFrame:
    """One dataset-shaped row per ticker at grid date ``as_of`` (training code path).

    ``outside_rows`` holds computed (never stored) feature rows of tickers outside
    the universe, in feature_values row shape.
    """
    ticker_features, global_features = feature_columns(registry)
    all_features = [*ticker_features, *global_features]
    naive = grid_as_of(as_of).astimezone(timezone.utc).replace(tzinfo=None)
    used = grid_feature_rows(
        store, [spec.ticker for spec in specs if not spec.outside], {as_of: naive}, all_features
    )
    extra = []
    for ticker, rows in (outside_rows or {}).items():
        for row in rows:
            if row["feature"] in set(all_features):
                extra.append({**row, "ticker": ticker, "grid_date": as_of})
    if extra:
        used = pd.concat([used, pd.DataFrame(extra)], ignore_index=True)
    ticker_wide, global_wide = wide_features(used)
    context = context or price_context(store)
    records: list[dict[str, Any]] = []
    for spec in specs:
        records.extend(
            target_records(store, spec.config, [(as_of, PREDICT_PHASE)], horizon_weeks, context)
        )
    frame = assemble_frame(records, ticker_wide, global_wide, all_features)
    integrity = integrity_scores(frame, core) if core is not None else float("nan")
    return frame.assign(integrity_score=integrity)[[*META_COLUMNS, *all_features]].copy()


def visible_base_close(store: Store, ticker: str, base_day: date | None, cutoff: datetime) -> (
    float | None
):
    """The raw close of base_day as the market could see it at the cutoff (None if not)."""
    if base_day is None:
        return None
    rows = AsOfPanel(store, "ticker", PRICE_DATASET, ticker).at(cutoff)
    if rows.empty:
        return None
    rows = rows.loc[
        rows["field"].eq("close")
        & (pd.to_datetime(rows["event_time"]).dt.date == base_day)
        & rows["value_num"].notna()
    ]
    return None if rows.empty else float(rows["value_num"].iloc[-1])


# --------------------------------------------------------------------------- freshness


def freshness(store: Store, ticker: str, cutoff: datetime, macro_series: list[str]) -> dict:
    """Latest stored facts visible at the cutoff (dates only, nothing filled)."""
    result: dict[str, Any] = {}
    prices = AsOfPanel(store, "ticker", PRICE_DATASET, ticker).at(cutoff)
    closes = prices.loc[prices["field"].eq("close")] if not prices.empty else prices
    result["latest_price_date"] = (
        None if closes.empty else str(pd.Timestamp(closes["event_time"].max()).date())
    )
    filings = AsOfPanel(store, "ticker", FILING_DATASET, ticker).at(cutoff)
    for label, forms in (("latest_10k_10q", PERIODIC_FORMS), ("latest_8k", CURRENT_FORMS)):
        result[label] = None
        if filings.empty:
            continue
        form = filings["field"].astype(str).str.partition(":")[0]
        chosen = filings.loc[form.str.replace("/A", "", regex=False).isin(forms)]
        if not chosen.empty:
            latest = chosen.loc[pd.to_datetime(chosen["available_time"]).idxmax()]
            result[label] = (
                f"{pd.Timestamp(latest['available_time']).date()} "
                f"({str(latest['field']).partition(':')[0]})"
            )
    latest_macro: tuple[date, str] | None = None
    for series in macro_series:
        rows = AsOfPanel(store, "global", "fred_series", series).at(cutoff)
        if rows.empty:
            continue
        day = pd.Timestamp(rows["event_time"].max()).date()
        if latest_macro is None or day > latest_macro[0]:
            latest_macro = (day, series)
    result["latest_macro_observation"] = (
        None if latest_macro is None else f"{latest_macro[0]} ({latest_macro[1]})"
    )
    items = news_items(AsOfPanel(store, "ticker", NEWS_DATASET, ticker).at(cutoff))
    naive = pd.Timestamp(cutoff).tz_convert("UTC").tz_localize(None)
    if items.empty:
        result["news_last_7_days"] = 0
        result["news_history_start"] = None
    else:
        times = pd.to_datetime(items["available_time"])
        result["news_last_7_days"] = int(
            (times > naive - pd.Timedelta(days=NEWS_RECENT_DAYS)).sum()
        )
        result["news_history_start"] = str(times.min().date())
    return result


# --------------------------------------------------------------------------- forecast


@dataclass
class Forecast:
    ticker: str
    sector: str
    sector_etf: str
    outside: bool
    model_id: str
    model_age_days: float | None
    as_of: date
    as_of_time: datetime
    base_day: date | None
    base_close: float | None
    target_week_start: date
    target_week_end: date
    y_total_hat: float | None = None
    y_spy_hat: float | None = None
    y_excess_hat: float | None = None
    price_hat: float | None = None
    intervals: dict[str, Any] = field(default_factory=dict)
    coverage_history: dict[str, float] = field(default_factory=dict)
    contributions: dict[str, Any] = field(default_factory=dict)
    weight_coverage: float | None = None
    integrity_score: float | None = None
    integrity_source: str = ""
    module_presence: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_used: list[dict[str, Any]] = field(default_factory=list)
    missing_other: list[dict[str, Any]] = field(default_factory=list)
    freshness: dict[str, Any] = field(default_factory=dict)
    disclaimer: str = ""
    warnings: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    status: str = "OK"
    reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = {key: value for key, value in self.__dict__.items()}
        return json.loads(json.dumps(payload, default=str))


def _value(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _signed(value: Any, digits: int = 4) -> str:
    number = _value(value)
    return "NA" if number is None else f"{number:+.{digits}f}"


def missing_features(
    row: pd.Series,
    used: dict[str, list[str]],
    status: pd.DataFrame,
    registry: dict[str, FeatureSpec],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(missing features the model uses, other missing registry features, per-module presence)."""
    ticker = str(row["ticker"])
    reasons: dict[str, str] = {}
    if not status.empty:
        mine = status.loc[status["ticker"].isin([ticker, GLOBAL_TICKER])]
        for item in mine.itertuples(index=False):
            reasons[str(item.feature)] = str(item.reason or item.status)
    used_names = {name for names in used.values() for name in names}
    missing_used, missing_other = [], []
    ticker_features, global_features = feature_columns(registry)
    for name in [*ticker_features, *global_features]:
        if name in row.index and pd.isna(row[name]):
            record = {
                "feature": name,
                "module": registry[name].module,
                "reason": reasons.get(name, "no stored row for this as_of"),
            }
            (missing_used if name in used_names else missing_other).append(record)
    presence = {}
    for module, names in used.items():
        present = sum(1 for name in names if name in row.index and not pd.isna(row[name]))
        presence[module] = {
            "present": present,
            "used": len(names),
            "share": present / len(names) if names else None,
        }
    return missing_used, missing_other, presence


def contributions(
    bundle: ModelBundle, stock_row: pd.Series, market_row: pd.Series | None
) -> dict[str, Any]:
    """Per part: module weight, prediction and weight x prediction; w_zero."""
    result: dict[str, Any] = {}
    for part, modules, values in (
        (PART_EXCESS, STOCK_MODULES, stock_row),
        (PART_SPY, MARKET_MODULES, market_row),
    ):
        fit = bundle.model.fits[part]
        entries = []
        for module in modules:
            weight = float(fit.weights.get(module, 0.0))
            prediction = None if values is None else _value(values.get(module))
            entries.append(
                {
                    "module": module,
                    "weight": weight,
                    "prediction": prediction,
                    "contribution": None if prediction is None else weight * prediction + 0.0,
                    "disabled": module in fit.disabled,
                }
            )
        result[part] = {
            "fit_grid_date": fit.fit_date.isoformat(),
            "status": fit.status,
            "modules": entries,
            "w_zero": fit.w_zero,
        }
    return result


def interval_block(
    bundle: ModelBundle,
    pool: pd.DataFrame,
    as_of: date,
    y_total_hat: float,
    base_close: float,
    weight_coverage: Any,
    integrity_score: Any,
) -> dict[str, Any]:
    rule = bundle.info.get("intervals")
    if not rule:
        return {
            "status": NO_INTERVAL,
            "reason": "the model has no evaluation attached (no interval rule in info.json)",
        }
    levels = [float(level) for level in rule["levels"]]
    block = forecast_interval(
        pool,
        as_of,
        y_total_hat,
        weight_coverage,
        integrity_score,
        levels,
        int(rule["min_residuals"]),
        float(rule["k"]),
    )
    block["method"] = rule.get("method")
    block["k"] = float(rule["k"])
    block["levels"] = levels
    if block["status"] == "OK":
        for level in levels:
            tag = level_tag(level)
            block[f"price_lower_{tag}"] = base_close * math.exp(block[f"lower_{tag}"])
            block[f"price_upper_{tag}"] = base_close * math.exp(block[f"upper_{tag}"])
    return block


def forecast_rows(
    bundle: ModelBundle,
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(combined rows, stock module values, market module values) from the saved model."""
    combined = bundle.model.predict(frame, bundle.build_id)
    stock, market = bundle.model.module_values(frame)
    return combined, stock, market


def make_forecasts(
    store: Store,
    bundle: ModelBundle,
    specs: list[TickerSpec],
    frame: pd.DataFrame,
    status: pd.DataFrame,
    registry: dict[str, FeatureSpec],
    pool: pd.DataFrame,
    integrity_source: str,
    macro_series: list[str],
    now: datetime,
) -> list[Forecast]:
    """One Forecast per requested ticker (status REFUSED when the base close is not visible)."""
    as_of = pd.Timestamp(frame["grid_date"].iloc[0]).date()
    cutoff = grid_as_of(as_of)
    used = bundle.used_features()
    disclaimer = skill_disclaimer(bundle)
    coverage = historical_coverage(bundle)
    combined, stock, market = forecast_rows(bundle, frame)
    forecasts: list[Forecast] = []
    for spec in specs:
        rows = frame.loc[frame["ticker"] == spec.ticker]
        row = rows.iloc[0]
        week_start, week_end = row["target_week_start"], row["target_week_end"]
        base_day = None if row["base_day"] is None or pd.isna(row["base_day"]) else (
            pd.Timestamp(row["base_day"]).date()
        )
        forecast = Forecast(
            ticker=spec.ticker,
            sector=spec.config.sector,
            sector_etf=spec.config.sector_etf,
            outside=spec.outside,
            model_id=bundle.model_id,
            model_age_days=bundle.age_days(now),
            as_of=as_of,
            as_of_time=cutoff,
            base_day=base_day,
            base_close=_value(row["base_close"]),
            target_week_start=pd.Timestamp(week_start).date(),
            target_week_end=pd.Timestamp(week_end).date(),
            disclaimer=disclaimer,
            coverage_history=coverage,
            integrity_source=integrity_source,
        )
        if spec.outside:
            forecast.warnings.append(OUTSIDE_WARNING)
        forecast.freshness = freshness(store, spec.ticker, cutoff, macro_series)
        missing_used, missing_other, presence = missing_features(row, used, status, registry)
        forecast.missing_used, forecast.missing_other = missing_used, missing_other
        forecast.module_presence = presence
        visible = visible_base_close(store, spec.ticker, base_day, cutoff)
        if visible is None or forecast.base_close is None:
            forecast.status = "REFUSED"
            forecast.reason = (
                f"no close of {spec.ticker} for base day {base_day} is visible at "
                f"{cutoff:%Y-%m-%d %H:%M} UTC"
            )
            forecasts.append(forecast)
            continue
        if visible != forecast.base_close:
            forecast.warnings.append(
                f"base close visible at as_of {visible} differs from the latest stored "
                f"{forecast.base_close} (a later vintage)"
            )
        result = combined.loc[combined["ticker"] == spec.ticker].iloc[0]
        forecast.integrity_score = _value(result["integrity_score"])
        forecast.weight_coverage = _value(result["weight_coverage"])
        if result["status"] == "SKIPPED":
            forecast.status = "SKIPPED"
            forecast.reason = str(result["reason"])
            forecasts.append(forecast)
            continue
        forecast.y_total_hat = float(result["y_total_hat"])
        forecast.y_spy_hat = float(result["y_spy_hat"])
        forecast.y_excess_hat = float(result["y_excess_hat"])
        forecast.price_hat = forecast.base_close * math.exp(forecast.y_total_hat)
        stock_row = stock.loc[stock["ticker"] == spec.ticker].iloc[0]
        market_row = market.loc[as_of] if as_of in market.index else None
        forecast.contributions = contributions(bundle, stock_row, market_row)
        forecast.intervals = interval_block(
            bundle,
            pool,
            as_of,
            forecast.y_total_hat,
            forecast.base_close,
            forecast.weight_coverage,
            forecast.integrity_score,
        )
        forecasts.append(forecast)
    return forecasts


# --------------------------------------------------------------------------- log


LOG_LEVELS = (0.5, 0.8, 0.9)


def prediction_id(model_id: str, ticker: str, as_of: date) -> str:
    digest = hashlib.sha256(f"{model_id}|{ticker}|{as_of.isoformat()}".encode()).hexdigest()
    return f"pred_{digest[:16]}"


def log_row(forecast: Forecast, created_at: datetime) -> dict[str, Any]:
    row: dict[str, Any] = {
        "prediction_id": prediction_id(forecast.model_id, forecast.ticker, forecast.as_of),
        "created_at": created_at,
        "model_id": forecast.model_id,
        "ticker": forecast.ticker,
        "as_of": forecast.as_of_time,
        "base_day": forecast.base_day,
        "base_close": forecast.base_close,
        "target_week_start": forecast.target_week_start,
        "target_week_end": forecast.target_week_end,
        "y_total_hat": forecast.y_total_hat,
        "price_hat": forecast.price_hat,
    }
    for level in LOG_LEVELS:
        tag = level_tag(level)
        for side in ("lower", "upper"):
            row[f"price_{side}_{tag}"] = (
                forecast.intervals.get(f"price_{side}_{tag}") if forecast.intervals else None
            )
    row.update(
        weight_coverage=forecast.weight_coverage,
        integrity_score=forecast.integrity_score,
        outside_universe=forecast.outside,
    )
    return row


# --------------------------------------------------------------------------- scoring


@dataclass
class ScoreResult:
    scored: pd.DataFrame
    pending: pd.DataFrame
    unscorable: pd.DataFrame
    totals: dict[str, Any]


def realized_average_close(
    store: Store, ticker: str, week_start: date, week_end: date, context: PriceContext
) -> tuple[float | None, list[date], str | None]:
    """Mean raw close over the SPY trading days of the target week (every day required)."""
    gap = context.spy_ledger.window_reason(week_start, week_end)
    if gap is not None:
        return None, [], f"SPY calendar unknown for target week: {gap}"
    days = [day for day in context.calendar if week_start <= day <= week_end]
    if not days:
        return None, [], f"target week {week_start}..{week_end} has no SPY trading days"
    series = PriceSeries.from_panel(
        AsOfPanel(store, "ticker", PRICE_DATASET, ticker),
        context.latest_price_time,
        context.calendar,
        LedgerView(store, "ticker", PRICE_DATASET, ticker),
    )
    missing = [day for day in days if day not in series.close]
    if missing:
        return None, days, f"no stored close of {ticker} on {missing[0]}"
    return sum(series.close[day] for day in days) / len(days), days, None


def score_log(
    store: Store,
    log: pd.DataFrame,
    context: PriceContext,
    label_until: dict[str, Any] | None = None,
) -> ScoreResult:
    """Score logged predictions whose target week has passed and whose prices are stored.

    ``label_until`` (model id -> training cutoff) marks rows whose label the model
    was trained on (in_sample); their error says nothing about skill.
    """
    scored, pending, unscorable = [], [], []
    for row in log.sort_values(["as_of", "ticker"], kind="stable").itertuples(index=False):
        week_start = pd.Timestamp(row.target_week_start).date()
        week_end = pd.Timestamp(row.target_week_end).date()
        ready_at = grid_as_of(week_end)
        base = {
            "prediction_id": row.prediction_id,
            "model_id": row.model_id,
            "ticker": row.ticker,
            "as_of": pd.Timestamp(row.as_of).date(),
            "target_week": f"{week_start}..{week_end}",
        }
        if ready_at > context.latest_price_time:
            pending.append(
                {
                    **base,
                    "scorable_from": f"{ready_at:%Y-%m-%d %H:%M} UTC",
                    "note": "target week not over in stored prices yet (fetch prices after this "
                    "time)",
                }
            )
            continue
        if _value(row.price_hat) is None:
            unscorable.append({**base, "reason": "no price_hat was logged"})
            continue
        realized, _, reason = realized_average_close(
            store, str(row.ticker), week_start, week_end, context
        )
        if realized is None:
            unscorable.append({**base, "reason": reason})
            continue
        record = {
            **base,
            "base_close": float(row.base_close),
            "price_hat": float(row.price_hat),
            "realized_avg_close": realized,
            "error_pct": (float(row.price_hat) / realized - 1.0) * 100.0,
            "no_change_error_pct": (float(row.base_close) / realized - 1.0) * 100.0,
        }
        until = (label_until or {}).get(str(row.model_id))
        record["in_sample"] = (
            None if until is None else bool(ready_at <= pd.Timestamp(until))
        )
        for level in LOG_LEVELS:
            tag = level_tag(level)
            low = _value(getattr(row, f"price_lower_{tag}"))
            high = _value(getattr(row, f"price_upper_{tag}"))
            record[f"covered_{tag}"] = (
                None if low is None or high is None else bool(low <= realized <= high)
            )
        scored.append(record)
    scored_frame = pd.DataFrame(scored)
    totals: dict[str, Any] = {"count": len(scored), "pending": len(pending)}
    if scored:
        totals["in_sample"] = int(sum(1 for item in scored if item["in_sample"]))
        totals["mae_pct"] = float(np.mean(np.abs(scored_frame["error_pct"])))
        totals["no_change_mae_pct"] = float(np.mean(np.abs(scored_frame["no_change_error_pct"])))
        for level in LOG_LEVELS:
            tag = level_tag(level)
            hits = scored_frame[f"covered_{tag}"].dropna()
            totals[f"coverage_{tag}"] = {
                "nominal": level,
                "n": int(len(hits)),
                "covered": None if hits.empty else float(hits.astype(bool).mean()),
            }
    return ScoreResult(scored_frame, pd.DataFrame(pending), pd.DataFrame(unscorable), totals)


__all__ = [
    "Forecast",
    "LATEST_GRID",
    "ModelBundle",
    "OUTSIDE_WARNING",
    "PredictError",
    "ScoreResult",
    "TickerSpec",
    "config_warnings",
    "core_features",
    "ensure_universe_features",
    "feature_status_rows",
    "forecast_rows",
    "freshness",
    "historical_coverage",
    "load_bundle",
    "log_row",
    "make_forecasts",
    "prediction_frame",
    "prediction_id",
    "registry_problems",
    "resolve_as_of",
    "resolve_tickers",
    "score_log",
    "skill_disclaimer",
    "stale_or_missing_pairs",
    "target_week",
    "visible_base_close",
]
