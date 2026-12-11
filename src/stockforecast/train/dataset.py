"""Build the modeling dataset: one row per (ticker, grid Friday) with targets and features.

The builder never computes features: it reads stored feature_values (through
the asof package) and fails if any (ticker, grid_date) lacks them. Prices for
targets are read through ``AsOfPanel`` at the latest stored SPY price time,
which is at or after every non-pending row's label_available_time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from stockforecast.asof import (
    AsOfPanel,
    LedgerView,
    latest_available_time,
    stored_feature_values,
)
from stockforecast.calendar_utils import grid_as_of, grid_lengths, project_grid
from stockforecast.features.types import GLOBAL_MODULES, GLOBAL_TICKER, XS_MODULE, FeatureSpec
from stockforecast.settings import ProjectSettings, TickerConfig
from stockforecast.store import Store
from stockforecast.train.model_config import (
    ModelConfig,
    feature_groups,
    validate_module_groups,
)
from stockforecast.train.target import PENDING, TARGET_COLUMNS, PriceSeries, compute_target
from stockforecast.train.tiers import CORE, feature_tiers

DATASETS_DIR = "datasets"
LATEST_FILE = "latest.json"
META_COLUMNS = [
    "ticker",
    "phase",
    "grid_date",
    "as_of",
    "sector",
    "sector_etf",
    "base_day",
    "base_close",
    "base_tr_index",
    "target_week_start",
    "target_week_end",
    "target_days",
    "target_tr_index",
    "avg_tr_index",
    *TARGET_COLUMNS,
    "label_available_time",
    "label_status",
    "label_reason",
    "sector_label_status",
    "sector_label_reason",
    "integrity_score",
]
MAX_LISTED_PAIRS = 40


class DatasetError(RuntimeError):
    """The dataset cannot be built from what is stored."""


@dataclass
class DatasetBuild:
    frame: pd.DataFrame
    status: pd.DataFrame
    manifest: dict[str, Any]


def _naive(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def feature_columns(registry: dict[str, FeatureSpec]) -> tuple[list[str], list[str]]:
    """Return (per-ticker feature names incl. xs, global feature names) in registry order."""
    ticker_features = [
        name for name, spec in registry.items() if spec.module not in GLOBAL_MODULES
    ]
    global_features = [name for name, spec in registry.items() if spec.module in GLOBAL_MODULES]
    return ticker_features, global_features


def _missing_pairs(
    used: pd.DataFrame,
    tickers: list[str],
    grid_dates: list[date],
    ticker_features: list[str],
    global_features: list[str],
    registry: dict[str, FeatureSpec],
) -> list[tuple[str, date, list[str], int]]:
    present: dict[tuple[str, date], set[str]] = {
        (str(ticker), grid_date): set(group["feature"])
        for (ticker, grid_date), group in used.groupby(["ticker", "grid_date"], sort=False)
    }
    problems: list[tuple[str, date, list[str], int]] = []
    for ticker in [*tickers, GLOBAL_TICKER]:
        needed = global_features if ticker == GLOBAL_TICKER else ticker_features
        for grid_date in grid_dates:
            missing = [name for name in needed if name not in present.get((ticker, grid_date), ())]
            if missing:
                modules = sorted({registry[name].module for name in missing})
                problems.append((ticker, grid_date, modules, len(missing)))
    return problems


def _missing_message(problems: list[tuple[str, date, list[str], int]]) -> str:
    lines = [
        f"feature_values is missing rows for {len(problems)} (ticker, grid_date) pair(s) "
        "of the grid ('*' = global features). The dataset builder never computes features."
    ]
    by_ticker: dict[str, list[date]] = {}
    for ticker, grid_date, _, _ in problems:
        by_ticker.setdefault(ticker, []).append(grid_date)
    for ticker, dates in by_ticker.items():
        lines.append(f"  {ticker}: {len(dates)} grid date(s), {min(dates)}..{max(dates)}")
    lines.append("Missing pairs:")
    for ticker, grid_date, modules, count in problems[:MAX_LISTED_PAIRS]:
        lines.append(
            f"  ({ticker}, {grid_date}): {count} feature(s) missing, modules {','.join(modules)}"
        )
    if len(problems) > MAX_LISTED_PAIRS:
        lines.append(f"  ... and {len(problems) - MAX_LISTED_PAIRS} more")
    lines.append(
        "Run `python -m stockforecast features build` (full grid by default), then "
        "`python -m stockforecast features build-xs` for the xs features."
    )
    return "\n".join(lines)


def grid_feature_rows(
    store: Store,
    symbols: list[str],
    grid_cutoffs: dict[date, datetime],
    all_features: list[str],
) -> pd.DataFrame:
    """Stored feature_values rows whose as_of is exactly the grid cutoff of their grid date.

    ``grid_cutoffs`` maps grid date -> naive UTC grid_as_of. The global row ('*') is
    always included. Nothing is computed or filled here.
    """
    stored = stored_feature_values(store, [*symbols, GLOBAL_TICKER])
    if stored.empty:
        return stored.assign(grid_date=pd.Series(dtype="object"))
    stored = stored.assign(
        grid_date=pd.to_datetime(stored["grid_date"]).dt.date,
        as_of=pd.to_datetime(stored["as_of"]),
    )
    expected = stored["grid_date"].map(grid_cutoffs)
    return stored.loc[
        expected.notna()
        & (stored["as_of"] == expected)
        & stored["feature"].isin(set(all_features))
    ].copy()


def missing_feature_pairs(
    used: pd.DataFrame,
    tickers: list[str],
    grid_dates: list[date],
    registry: dict[str, FeatureSpec],
) -> list[tuple[str, date, list[str], int]]:
    """(ticker, grid_date, modules, count) of every pair lacking registry features."""
    ticker_features, global_features = feature_columns(registry)
    return _missing_pairs(used, tickers, grid_dates, ticker_features, global_features, registry)


def wide_features(used: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ticker rows indexed by ticker, grid_date; global rows indexed by grid_date)."""
    ticker_wide = used.loc[used["ticker"] != GLOBAL_TICKER].pivot(
        index=["ticker", "grid_date"], columns="feature", values="value"
    )
    global_wide = used.loc[used["ticker"] == GLOBAL_TICKER].pivot(
        index="grid_date", columns="feature", values="value"
    )
    return ticker_wide, global_wide


@dataclass
class PriceContext:
    """The SPY calendar and the latest stored SPY price time every target is read at."""

    latest_price_time: datetime
    spy_ledger: LedgerView
    spy: PriceSeries
    calendar: list[date]


def price_context(store: Store) -> PriceContext:
    latest_price_time = latest_available_time(store, "global", "price_daily", "SPY", "close")
    if latest_price_time is None:
        raise DatasetError("no stored SPY prices; run `python -m stockforecast fetch prices`")
    spy_ledger = LedgerView(store, "global", "price_daily", "SPY")
    spy = PriceSeries.from_panel(
        AsOfPanel(store, "global", "price_daily", "SPY"), latest_price_time, ledger=spy_ledger
    )
    return PriceContext(latest_price_time, spy_ledger, spy, spy.trading_days())


def ticker_prices(
    store: Store, item: TickerConfig, context: PriceContext
) -> tuple[PriceSeries, PriceSeries | None]:
    """The stock's and its sector ETF's price series at the context's price time."""
    symbol = item.ticker.upper()
    stock = PriceSeries.from_panel(
        AsOfPanel(store, "ticker", "price_daily", symbol),
        context.latest_price_time,
        context.calendar,
        LedgerView(store, "ticker", "price_daily", symbol),
    )
    sector = (
        PriceSeries.from_panel(
            AsOfPanel(store, "sector", "price_daily", item.sector_etf.upper()),
            context.latest_price_time,
            context.calendar,
            LedgerView(store, "sector", "price_daily", item.sector_etf.upper()),
        )
        if item.sector_etf
        else None
    )
    return stock, sector


def target_records(
    store: Store,
    item: TickerConfig,
    weeks: list[tuple[date, str]],
    horizon: int,
    context: PriceContext,
) -> list[dict[str, Any]]:
    """Meta and target columns of one ticker for (grid_date, phase) weeks."""
    stock, sector = ticker_prices(store, item, context)
    records: list[dict[str, Any]] = []
    for grid_date, phase in weeks:
        target = compute_target(
            grid_date,
            horizon,
            stock,
            context.spy,
            sector,
            context.latest_price_time,
            context.spy_ledger,
        )
        records.append(
            {
                "ticker": item.ticker.upper(),
                "phase": phase,
                "grid_date": grid_date,
                "sector": item.sector,
                "sector_etf": item.sector_etf,
                **target,
            }
        )
    return records


def assemble_frame(
    records: list[dict[str, Any]],
    ticker_wide: pd.DataFrame,
    global_wide: pd.DataFrame,
    all_features: list[str],
) -> pd.DataFrame:
    """Join feature columns onto target records; features become float64 (NULL stays NaN)."""
    frame = pd.DataFrame.from_records(records)
    frame = frame.join(ticker_wide, on=["ticker", "grid_date"]).join(
        global_wide, on="grid_date"
    )
    for name in all_features:
        if name not in frame.columns:
            frame[name] = None
    return pd.concat(
        [
            frame.drop(columns=all_features),
            frame[all_features].apply(pd.to_numeric, errors="raise").astype("float64"),
        ],
        axis=1,
    )


def integrity_scores(frame: pd.DataFrame, core: list[str]) -> pd.Series | float:
    """Share of the core features present in each row (NaN when there are no core features)."""
    return frame[core].notna().mean(axis=1) if core else float("nan")


def config_hashes(config_dir: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(config_dir.glob("*.yaml"))
    }


def build_dataset(
    store: Store,
    tickers: list[TickerConfig],
    settings: ProjectSettings,
    model_config: ModelConfig,
    registry: dict[str, FeatureSpec],
    today: date,
    config_dir: Path,
    built_at: datetime | None = None,
) -> DatasetBuild:
    module_to_group = validate_module_groups(model_config.module_groups, registry)
    groups = feature_groups(registry, module_to_group)
    grid = project_grid(settings, today)
    if not grid:
        raise DatasetError("the configured weekly grid is empty")
    symbols = [item.ticker.upper() for item in tickers]
    ticker_features, global_features = feature_columns(registry)
    all_features = [*ticker_features, *global_features]

    # ---- feature values: exactly the grid as_of of each grid date
    grid_cutoffs = {week.date: _naive(grid_as_of(week.date)) for week in grid}
    used = grid_feature_rows(store, symbols, grid_cutoffs, all_features)
    problems = _missing_pairs(
        used, symbols, list(grid_cutoffs), ticker_features, global_features, registry
    )
    if problems:
        raise DatasetError(_missing_message(problems))
    ticker_wide, global_wide = wide_features(used)

    # ---- targets
    context = price_context(store)
    latest_price_time = context.latest_price_time
    horizon = settings.horizon_weeks
    weeks = [(week.date, week.phase) for week in grid]
    records: list[dict[str, Any]] = []
    for item in tickers:
        records.extend(target_records(store, item, weeks, horizon, context))
    frame = assemble_frame(records, ticker_wide, global_wide, all_features)

    # ---- tiers (window rows, information only) and integrity score
    window_rows = frame.loc[frame["phase"] == "window"]
    tiers = feature_tiers(window_rows, all_features, model_config.tiers)
    core = [name for name, info in tiers.items() if info["tier"] == CORE]
    frame = frame.assign(integrity_score=integrity_scores(frame, core))[
        [*META_COLUMNS, *all_features]
    ].copy()

    status = used[
        ["ticker", "grid_date", "as_of", "feature", "module", "status", "reason"]
    ].reset_index(drop=True)

    built = built_at or datetime.now(timezone.utc)
    by_phase_status = (
        frame.groupby(["phase", "label_status"]).size().sort_index()
        if not frame.empty
        else pd.Series(dtype="int64")
    )
    manifest: dict[str, Any] = {
        "built_at": built.isoformat(),
        "config_hashes": config_hashes(config_dir),
        "tickers": [
            {"ticker": item.ticker.upper(), "sector": item.sector, "sector_etf": item.sector_etf}
            for item in tickers
        ],
        "grid": {
            "today": today.isoformat(),
            "first": grid[0].date.isoformat(),
            "last": grid[-1].date.isoformat(),
            "weeks": len(grid),
            "mode": getattr(settings, "grid_mode", "rolling"),
            "grid_start": (
                start.isoformat() if (start := getattr(settings, "grid_start", None)) else None
            ),
            "warmup_weeks": grid_lengths(settings, today)[0],
            "window_weeks": grid_lengths(settings, today)[1],
            "evaluation_window_weeks": settings.window_weeks,
            "window_first": next(
                (week.date.isoformat() for week in grid if week.phase == "window"), None
            ),
        },
        "horizon_weeks": horizon,
        "price_as_of": latest_price_time.isoformat(),
        "rows": {
            "total": int(len(frame)),
            "by_phase": {k: int(v) for k, v in frame["phase"].value_counts().sort_index().items()},
            "by_label_status": {
                k: int(v) for k, v in frame["label_status"].value_counts().sort_index().items()
            },
            "by_sector_label_status": {
                k: int(v)
                for k, v in frame["sector_label_status"].value_counts().sort_index().items()
            },
            "by_phase_and_label_status": {
                f"{phase}/{label}": int(count)
                for (phase, label), count in by_phase_status.items()
            },
        },
        "tier_thresholds": model_config.tiers.model_dump(),
        "tiers_computed_over": f"window-phase rows ({len(window_rows)})",
        "module_groups": model_config.module_groups,
        "xs_group_rule": "xs features follow the group of their base feature",
        "features": {
            name: {
                "module": registry[name].module,
                "group": groups[name],
                "missing_share_window": tiers[name]["missing_share"],
                "tier_window": tiers[name]["tier"],
            }
            for name in all_features
        },
        "tier_counts_window": {
            tier: sum(1 for info in tiers.values() if info["tier"] == tier)
            for tier in ("core", "flagged", "experimental")
        },
        "core_features_for_integrity": len(core),
    }
    return DatasetBuild(frame=frame, status=status, manifest=manifest)


def write_dataset(build: DatasetBuild, data_dir: Path) -> dict[str, Path]:
    """Write parquet, feature status parquet, manifest, and latest.json (derived files)."""
    directory = Path(data_dir) / DATASETS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(build.manifest["built_at"]).strftime("%Y%m%dT%H%M%SZ")
    dataset_path = directory / f"dataset_{stamp}.parquet"
    status_path = directory / f"dataset_{stamp}.feature_status.parquet"
    manifest_path = directory / f"dataset_{stamp}.manifest.json"
    build.frame.to_parquet(dataset_path, index=False)
    build.status.to_parquet(status_path, index=False)
    manifest = {
        **build.manifest,
        "dataset_file": dataset_path.name,
        "feature_status_file": status_path.name,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    latest = {
        "dataset": dataset_path.name,
        "feature_status": status_path.name,
        "manifest": manifest_path.name,
        "built_at": build.manifest["built_at"],
    }
    (directory / LATEST_FILE).write_text(json.dumps(latest, indent=2), encoding="utf-8")
    return {"dataset": dataset_path, "feature_status": status_path, "manifest": manifest_path}


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    status: pd.DataFrame
    manifest: dict[str, Any]
    paths: dict[str, Path]


def _as_date(value: Any) -> date | None:
    if value is None or (not isinstance(value, (list, tuple)) and pd.isna(value)):
        return None
    return pd.Timestamp(value).date()


def load_latest(data_dir: Path) -> LoadedDataset:
    directory = Path(data_dir) / DATASETS_DIR
    pointer = directory / LATEST_FILE
    if not pointer.is_file():
        raise DatasetError(
            f"no dataset built yet ({pointer} missing); run `python -m stockforecast dataset build`"
        )
    latest = json.loads(pointer.read_text(encoding="utf-8"))
    paths = {key: directory / latest[key] for key in ("dataset", "feature_status", "manifest")}
    frame = pd.read_parquet(paths["dataset"])
    status = pd.read_parquet(paths["feature_status"])
    for column in ("grid_date", "base_day", "target_week_start", "target_week_end"):
        frame[column] = frame[column].map(_as_date)
    status["grid_date"] = status["grid_date"].map(_as_date)
    frame["target_days"] = frame["target_days"].map(
        lambda days: None if days is None else [_as_date(day) for day in days]
    )
    frame["target_tr_index"] = frame["target_tr_index"].map(
        lambda values: None if values is None else [None if pd.isna(v) else v for v in values]
    )
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    return LoadedDataset(frame=frame, status=status, manifest=manifest, paths=paths)


def leak_check(
    frame: pd.DataFrame,
    status: pd.DataFrame,
    horizon_weeks: int,
    latest_price_time: datetime | None,
    ticker_features: list[str],
    global_features: list[str],
) -> dict[str, Any]:
    """Return check counts and violations (expected: none)."""
    violations: list[str] = []
    counts = {
        "rows": int(len(frame)),
        "label_time_checked": 0,
        "target_day_rows_checked": 0,
        "target_days_checked": 0,
        "feature_rows_checked": 0,
        "pending_rows_checked": 0,
    }
    horizon = timedelta(weeks=horizon_weeks)
    latest = None if latest_price_time is None else pd.Timestamp(latest_price_time)

    status_as_of = pd.to_datetime(status["as_of"])
    status = status.assign(as_of=status_as_of)
    by_pair = {
        (str(ticker), grid_date): group
        for (ticker, grid_date), group in status.groupby(["ticker", "grid_date"], sort=False)
    }

    for row in frame.itertuples(index=False):
        label = f"({row.ticker}, {row.grid_date})"
        as_of = pd.Timestamp(row.as_of)
        label_time = pd.Timestamp(row.label_available_time)
        counts["label_time_checked"] += 1
        if label_time != as_of + horizon:
            violations.append(
                f"{label}: label_available_time {label_time} != as_of {as_of} + {horizon_weeks}w"
            )
        if row.target_days is not None and len(row.target_days) > 0:
            counts["target_day_rows_checked"] += 1
            for day in row.target_days:
                counts["target_days_checked"] += 1
                if row.base_day is None or day <= row.base_day:
                    violations.append(f"{label}: target day {day} <= base_day {row.base_day}")
        as_of_naive = as_of.tz_convert("UTC").tz_localize(None) if as_of.tzinfo else as_of
        for ticker, wanted in ((row.ticker, ticker_features), (GLOBAL_TICKER, global_features)):
            group = by_pair.get((ticker, row.grid_date))
            if group is None:
                violations.append(f"{label}: no feature_values rows recorded for '{ticker}'")
                continue
            counts["feature_rows_checked"] += len(group) if ticker != GLOBAL_TICKER else 0
            wrong = group.loc[group["as_of"] != as_of_naive]
            if not wrong.empty:
                violations.append(
                    f"{label}: {len(wrong)} feature_values row(s) for '{ticker}' carry as_of "
                    f"{sorted({str(v) for v in wrong['as_of']})} instead of {as_of_naive}"
                )
            absent = set(wanted) - set(group["feature"])
            if absent:
                violations.append(
                    f"{label}: {len(absent)} feature(s) for '{ticker}' have no recorded source row"
                )
        if latest is not None and label_time > latest:
            counts["pending_rows_checked"] += 1
            if row.label_status != PENDING:
                violations.append(
                    f"{label}: label_available_time {label_time} after latest stored price "
                    f"{latest} but label_status is {row.label_status}"
                )
        if row.label_status == PENDING:
            filled = [name for name in TARGET_COLUMNS if not pd.isna(getattr(row, name))]
            if filled:
                violations.append(f"{label}: PENDING row has targets {','.join(filled)}")
    global_rows = status.loc[status["ticker"] == GLOBAL_TICKER]
    counts["feature_rows_checked"] += int(len(global_rows))
    xs_rows = status.loc[status["module"] == XS_MODULE]
    counts["xs_feature_rows"] = int(len(xs_rows))
    return {"counts": counts, "violations": violations}


__all__ = [
    "DatasetBuild",
    "DatasetError",
    "PriceContext",
    "assemble_frame",
    "grid_feature_rows",
    "integrity_scores",
    "missing_feature_pairs",
    "price_context",
    "target_records",
    "ticker_prices",
    "wide_features",
    "LoadedDataset",
    "META_COLUMNS",
    "build_dataset",
    "config_hashes",
    "feature_columns",
    "leak_check",
    "load_latest",
    "write_dataset",
]
