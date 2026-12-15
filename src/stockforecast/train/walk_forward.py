"""Honest walk-forward training of one predictor per module group, plus baselines.

Schedule (see configs/model.yaml ``walk_forward``):

- Prediction dates T are every grid Friday of the dataset (warmup and window).
- The training set at a date R holds the rows with label_status OK, a non-NULL
  target and ``label_available_time <= grid_as_of(R)``; nothing else.
- The first retrain date is the first grid Friday whose training set has at
  least ``min_train_dates`` distinct label dates and, for pooled stock jobs
  only, ``min_train_rows`` rows. Date-level jobs (the regime group and the
  date-level baselines) have one row per grid date, so only
  ``min_train_dates`` applies to them.
  Later retrains follow every ``retrain_every_weeks`` grid weeks. A prediction
  for T uses the model of the latest retrain date R <= T, so a model trained at
  R only predicts rows with grid_date >= R.
- Feature selection per fold: ``feature_tiers`` over that fold's training rows;
  core + flagged features of the module are used, experimental ones excluded.
- NULL feature values reach the model as NaN (no imputation).

Stock modules are pooled across tickers on ``stock_target`` (y_excess). The
regime group (date-level macro/fed/market features) is trained on one row per
grid date with ``regime_target`` (y_spy). This module reads only the dataset
frame it is given; it never opens the store.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.calendar_utils import grid_as_of
from stockforecast.train.model_config import ModelConfig, PredictorConfig
from stockforecast.train.target import OK
from stockforecast.train.tiers import CORE, EXPERIMENTAL, FLAGGED, feature_tiers

STATUS_OK = "OK"
STATUS_SKIPPED = "SKIPPED"
BASELINE_ZERO = "baseline_zero"
BASELINE_TICKER_MEAN = "baseline_ticker_mean"
BASELINE_MARKET_MEAN = "baseline_market_mean"
BASELINES = (BASELINE_ZERO, BASELINE_TICKER_MEAN, BASELINE_MARKET_MEAN)
ALL_FEATURES_EXPERIMENTAL = "all features experimental in this fold"
PREDICTION_COLUMNS = [
    "ticker",
    "grid_date",
    "as_of",
    "module",
    "target_name",
    "prediction",
    "trained_at_grid_date",
    "train_label_until",
    "n_train_rows",
    "n_train_dates",
    "features_used",
    "features_excluded",
    "status",
    "reason",
    "dataset_build_id",
]


class WalkForwardError(RuntimeError):
    """The dataset cannot be used for walk-forward training as given."""


class RegimeConsistencyError(WalkForwardError):
    """Date-level (regime) features differ across tickers on the same grid date."""


# --------------------------------------------------------------------------- frames


def _utc(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series)
    if values.dt.tz is None:
        return values.dt.tz_localize("UTC")
    return values.dt.tz_convert("UTC")


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with grid_date as date and as_of / label_available_time as UTC."""
    prepared = frame.copy()
    prepared["grid_date"] = prepared["grid_date"].map(lambda value: pd.Timestamp(value).date())
    prepared["as_of"] = _utc(prepared["as_of"])
    prepared["label_available_time"] = _utc(prepared["label_available_time"])
    return prepared.sort_values(["grid_date", "ticker"], kind="stable").reset_index(drop=True)


def _same(a: Any, b: Any) -> bool:
    a_missing = a is None or (isinstance(a, float) and math.isnan(a))
    b_missing = b is None or (isinstance(b, float) and math.isnan(b))
    if a_missing or b_missing:
        return a_missing and b_missing
    return a == b


def regime_frame(frame: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    """Collapse a per-ticker frame to one row per grid date for date-level features.

    Fails loudly (RegimeConsistencyError) if a feature, the target of the label-OK
    rows, or label_available_time differ across tickers for the same date.
    NULL equals NULL here; NULL never equals a value.
    """
    problems: list[str] = []
    records: list[dict[str, Any]] = []
    for grid_date, group in frame.groupby("grid_date", sort=True):
        first = group.iloc[0]
        for name in features:
            values = group[name].tolist()
            if not all(_same(values[0], value) for value in values[1:]):
                shown = ", ".join(
                    f"{ticker}={value}" for ticker, value in zip(group["ticker"], values)
                )
                problems.append(f"{grid_date} {name}: {shown}")
        label_times = set(group["label_available_time"])
        if len(label_times) > 1:
            problems.append(f"{grid_date} label_available_time differs: {sorted(label_times)}")
        labeled = group.loc[(group["label_status"] == OK) & group[target].notna()]
        targets = labeled[target].tolist()
        if targets and not all(_same(targets[0], value) for value in targets[1:]):
            problems.append(f"{grid_date} {target} differs across label-OK tickers: {targets}")
        record = {
            "ticker": None,
            "grid_date": grid_date,
            "phase": first["phase"],
            "as_of": first["as_of"],
            "label_available_time": first["label_available_time"],
            "label_status": OK if targets else str(first["label_status"]),
            target: targets[0] if targets else math.nan,
        }
        record.update({name: first[name] for name in features})
        records.append(record)
    if problems:
        listed = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise RegimeConsistencyError(
            f"date-level features are not identical across tickers on "
            f"{len(problems)} (date, column) pair(s):\n  {listed}{more}"
        )
    columns = ["ticker", "grid_date", "phase", "as_of", "label_available_time", "label_status"]
    result = pd.DataFrame.from_records(records, columns=[*columns, target, *features])
    result[target] = result[target].astype("float64")
    for name in features:
        result[name] = pd.to_numeric(result[name], errors="raise").astype("float64")
    return result


def module_features(feature_groups: dict[str, str], group: str) -> list[str]:
    """Feature names of one group, in dataset (registry) order."""
    return [name for name, owner in feature_groups.items() if owner == group]


# --------------------------------------------------------------------------- schedule


@dataclass
class TrainingSet:
    cutoff: datetime
    rows: pd.DataFrame
    # Set by summarized(): the counts of the dropped rows (rows is then empty).
    summary: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def n_rows(self) -> int:
        if self.summary is not None:
            return self.summary["n_rows"]
        return int(len(self.rows))

    @property
    def n_dates(self) -> int:
        if self.summary is not None:
            return self.summary["n_dates"]
        return int(self.rows["grid_date"].nunique())

    @property
    def label_until(self) -> pd.Timestamp | None:
        if self.summary is not None:
            return self.summary["label_until"]
        if self.rows.empty:
            return None
        return self.rows["label_available_time"].max()

    @property
    def first_date(self) -> date | None:
        if self.summary is not None:
            return self.summary["first_date"]
        return None if self.rows.empty else min(self.rows["grid_date"])

    @property
    def last_date(self) -> date | None:
        if self.summary is not None:
            return self.summary["last_date"]
        return None if self.rows.empty else max(self.rows["grid_date"])

    def summarized(self) -> TrainingSet:
        """The same counts without the row copy (keeps memory flat over many folds)."""
        if self.summary is not None:
            return self
        summary = {
            "n_rows": self.n_rows,
            "n_dates": self.n_dates,
            "label_until": self.label_until,
            "first_date": self.first_date,
            "last_date": self.last_date,
        }
        # .copy(): an iloc slice is a view that would keep the full row copy alive.
        return TrainingSet(self.cutoff, self.rows.iloc[0:0].copy(), summary)


def training_set(rows: pd.DataFrame, target: str, retrain_date: date) -> TrainingSet:
    """Rows with label OK, a target, and label_available_time <= grid_as_of(retrain_date)."""
    return training_set_until(rows, target, grid_as_of(retrain_date))


def training_set_until(rows: pd.DataFrame, target: str, cutoff: datetime) -> TrainingSet:
    """Rows with label OK, a target, and label_available_time <= cutoff (UTC-aware)."""
    mask = (
        (rows["label_status"] == OK)
        & rows[target].notna()
        & (rows["label_available_time"] <= pd.Timestamp(cutoff))
    )
    return TrainingSet(cutoff=cutoff, rows=rows.loc[mask])


def minimum_reason(train: TrainingSet, min_dates: int, min_rows: int | None) -> str | None:
    """Reason the training set is below the minimums, or None when it meets them.

    ``min_rows`` None means a date-level job: only the distinct label dates count.
    """
    if train.n_dates >= min_dates and (min_rows is None or train.n_rows >= min_rows):
        return None
    if min_rows is None:
        return (
            f"not enough training data at {train.cutoff:%Y-%m-%d}: {train.n_dates} distinct "
            f"label dates (min {min_dates}; date-level, min_train_rows not applied)"
        )
    return (
        f"not enough training data at {train.cutoff:%Y-%m-%d}: {train.n_dates} distinct "
        f"grid dates (min {min_dates}), {train.n_rows} rows (min {min_rows})"
    )


def level_minimums(level: str, config: ModelConfig) -> tuple[int, int | None]:
    """(min_dates, min_rows) for a job level: min_train_rows only for pooled stock jobs."""
    walk = config.walk_forward
    if level == "stock":
        return walk.min_train_dates, walk.min_train_rows
    return walk.min_train_dates, None


def retrain_dates(
    rows: pd.DataFrame, target: str, min_dates: int, min_rows: int | None, every_weeks: int
) -> list[date]:
    """First grid date meeting both minimums, then every ``every_weeks`` grid weeks."""
    dates = sorted(set(rows["grid_date"]))
    for index, candidate in enumerate(dates):
        train = training_set(rows, target, candidate)
        if minimum_reason(train, min_dates, min_rows) is None:
            return dates[index::every_weeks]
    return []


def fold_for(schedule: list[date], day: date) -> date | None:
    """Latest retrain date <= day (None before the first retrain)."""
    eligible = [item for item in schedule if item <= day]
    return eligible[-1] if eligible else None


# --------------------------------------------------------------------------- models


def make_regressor(config: PredictorConfig, n_rows: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    leaf = max(
        config.min_samples_leaf_floor, int(math.ceil(config.min_samples_leaf_share * n_rows))
    )
    return HistGradientBoostingRegressor(
        loss=config.loss,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        min_samples_leaf=leaf,
        l2_regularization=config.l2_regularization,
        early_stopping=config.early_stopping,
        random_state=config.random_state,
    )


def _matrix(rows: pd.DataFrame, features: list[str]) -> np.ndarray:
    return rows[features].to_numpy(dtype="float64", na_value=np.nan)


@dataclass
class Fold:
    """One trained fold: who, when, on what, and a predict function (or a skip reason)."""

    module: str
    target: str
    retrain_date: date
    train: TrainingSet
    status: str
    reason: str | None = None
    used: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    tiers: dict[str, dict[str, object]] = field(default_factory=dict)
    model: Any = None
    predict: Callable[[pd.DataFrame], list[tuple[float | None, str | None]]] | None = None

    @property
    def used_text(self) -> str:
        """Comma-joined used features, built once per fold (shared by its prediction rows)."""
        if getattr(self, "_used_text", None) is None:
            self._used_text = _join(self.used)
        return self._used_text

    @property
    def excluded_text(self) -> str:
        if getattr(self, "_excluded_text", None) is None:
            self._excluded_text = _join(self.excluded)
        return self._excluded_text


def fit_module_fold(
    module: str,
    target: str,
    rows: pd.DataFrame,
    features: list[str],
    retrain_date: date,
    config: ModelConfig,
) -> Fold:
    train = training_set(rows, target, retrain_date)
    return fit_module_on(module, target, train, features, retrain_date, config)


def fit_module_on(
    module: str,
    target: str,
    train: TrainingSet,
    features: list[str],
    retrain_date: date,
    config: ModelConfig,
) -> Fold:
    """Fit one module predictor on a given training set (same tier rules as every fold)."""
    tiers = feature_tiers(train.rows, features, config.tiers)
    used = [name for name in features if tiers[name]["tier"] in (CORE, FLAGGED)]
    excluded = [name for name in features if tiers[name]["tier"] == EXPERIMENTAL]
    fold = Fold(module, target, retrain_date, train, STATUS_OK, None, used, excluded, tiers)
    if not used:
        fold.status = STATUS_SKIPPED
        fold.reason = ALL_FEATURES_EXPERIMENTAL
        return fold
    model = make_regressor(config.predictor, train.n_rows)
    model.fit(_matrix(train.rows, used), train.rows[target].to_numpy(dtype="float64"))
    fold.model = model

    def predict(targets: pd.DataFrame) -> list[tuple[float | None, str | None]]:
        values = model.predict(_matrix(targets, used))
        return [(float(value), None) for value in values]

    fold.predict = predict
    return fold


def fit_baseline_fold(
    module: str,
    target: str,
    rows: pd.DataFrame,
    retrain_date: date,
    config: ModelConfig,
) -> Fold:
    train = training_set(rows, target, retrain_date)
    fold = Fold(module, target, retrain_date, train, STATUS_OK)
    if module == BASELINE_ZERO:
        fold.predict = lambda targets: [(0.0, None)] * len(targets)
    elif module == BASELINE_MARKET_MEAN:
        mean = float(train.rows[target].mean())
        fold.predict = lambda targets: [(mean, None)] * len(targets)
    elif module == BASELINE_TICKER_MEAN:
        minimum = config.walk_forward.min_ticker_labels
        stats = train.rows.groupby("ticker")[target].agg(["mean", "count"])

        def predict(targets: pd.DataFrame) -> list[tuple[float | None, str | None]]:
            result: list[tuple[float | None, str | None]] = []
            for ticker in targets["ticker"]:
                count = int(stats.loc[ticker, "count"]) if ticker in stats.index else 0
                if count < minimum:
                    result.append(
                        (None, f"ticker has {count} training labels (< {minimum})")
                    )
                else:
                    result.append((float(stats.loc[ticker, "mean"]), None))
            return result

        fold.predict = predict
    else:
        raise WalkForwardError(f"unknown baseline {module}")
    return fold


# --------------------------------------------------------------------------- runner


@dataclass
class ModuleJob:
    module: str
    target: str
    level: str  # "stock" (per ticker) or "regime" (per grid date)
    features: list[str] = field(default_factory=list)


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    folds: list[Fold]


def _join(names: list[str]) -> str:
    return ",".join(names)


def available_modules(config: ModelConfig) -> list[str]:
    return [*config.module_groups, *BASELINES]


def jobs_for(
    modules: list[str], config: ModelConfig, feature_groups: dict[str, str]
) -> list[ModuleJob]:
    walk = config.walk_forward
    jobs: list[ModuleJob] = []
    for module in modules:
        if module in config.module_groups:
            level = "regime" if module == walk.regime_group else "stock"
            target = walk.regime_target if level == "regime" else walk.stock_target
            jobs.append(ModuleJob(module, target, level, module_features(feature_groups, module)))
        elif module == BASELINE_ZERO:
            jobs.append(ModuleJob(module, walk.stock_target, "stock"))
            jobs.append(ModuleJob(module, "y_total", "stock"))
            jobs.append(ModuleJob(module, walk.regime_target, "regime"))
        elif module == BASELINE_TICKER_MEAN:
            jobs.append(ModuleJob(module, walk.stock_target, "stock"))
        elif module == BASELINE_MARKET_MEAN:
            jobs.append(ModuleJob(module, walk.regime_target, "regime"))
        else:
            known = ", ".join(available_modules(config))
            raise WalkForwardError(f"unknown module {module}; known: {known}")
    return jobs


def regime_features(config: ModelConfig, feature_groups: dict[str, str]) -> list[str]:
    return module_features(feature_groups, config.walk_forward.regime_group)


def level_rows(
    frame: pd.DataFrame, level: str, config: ModelConfig, feature_groups: dict[str, str]
) -> pd.DataFrame:
    if level == "stock":
        return frame
    return regime_frame(
        frame, regime_features(config, feature_groups), config.walk_forward.regime_target
    )


def fit_fold(job: ModuleJob, rows: pd.DataFrame, retrain_date: date, config: ModelConfig) -> Fold:
    if job.module in BASELINES:
        return fit_baseline_fold(job.module, job.target, rows, retrain_date, config)
    return fit_module_fold(job.module, job.target, rows, job.features, retrain_date, config)


def _record(
    job: ModuleJob,
    row: Any,
    prediction: float | None,
    status: str,
    reason: str | None,
    fold: Fold | None,
    train: TrainingSet,
    build_id: str,
) -> dict[str, Any]:
    is_model = job.module not in BASELINES
    return {
        "ticker": row.ticker if job.level == "stock" else None,
        "grid_date": row.grid_date,
        "as_of": row.as_of,
        "module": job.module,
        "target_name": job.target,
        "prediction": prediction,
        "trained_at_grid_date": None if fold is None else fold.retrain_date,
        "train_label_until": train.label_until,
        "n_train_rows": train.n_rows,
        "n_train_dates": train.n_dates,
        "features_used": fold.used_text if fold is not None and is_model else None,
        "features_excluded": fold.excluded_text if fold is not None and is_model else None,
        "status": status,
        "reason": reason,
        "dataset_build_id": build_id,
    }


# Columns every job reads besides its target and features (records, training sets,
# ticker baselines).
JOB_COLUMNS = ("ticker", "grid_date", "as_of", "label_status", "label_available_time")


def run_job(
    job: ModuleJob,
    rows: pd.DataFrame,
    config: ModelConfig,
    build_id: str,
    keep_training_rows: bool = False,
) -> tuple[list[dict[str, Any]], list[Fold]]:
    walk = config.walk_forward
    min_dates, min_rows = level_minimums(job.level, config)
    # Only the columns this job reads: every fold copies its training rows, and
    # full-width copies (~200 columns) on long grids fragment memory until the OS
    # kills the process.
    needed = [*JOB_COLUMNS, job.target, *job.features]
    rows = rows[[name for name in dict.fromkeys(needed) if name in rows.columns]]
    schedule = retrain_dates(rows, job.target, min_dates, min_rows, walk.retrain_every_weeks)
    folds: dict[date, Fold] = {}
    records: list[dict[str, Any]] = []
    for grid_date, targets in rows.groupby("grid_date", sort=True):
        retrain = fold_for(schedule, grid_date)
        if retrain is None:
            train = training_set(rows, job.target, grid_date)
            reason = minimum_reason(train, min_dates, min_rows)
            for row in targets.itertuples(index=False):
                records.append(
                    _record(job, row, None, STATUS_SKIPPED, reason, None, train, build_id)
                )
            continue
        if retrain not in folds:
            fitted = fit_fold(job, rows, retrain, config)
            # A fold's predict closure never reads its training rows; keep only their
            # counts, or ~150 retrains x the full training copy exhaust memory.
            if not keep_training_rows:
                fitted.train = fitted.train.summarized()
            folds[retrain] = fitted
        fold = folds[retrain]
        if fold.status != STATUS_OK or fold.predict is None:
            for row in targets.itertuples(index=False):
                records.append(
                    _record(
                        job, row, None, STATUS_SKIPPED, fold.reason, fold, fold.train, build_id
                    )
                )
            continue
        outputs = fold.predict(targets)
        for row, (value, reason) in zip(targets.itertuples(index=False), outputs, strict=True):
            status = STATUS_OK if value is not None else STATUS_SKIPPED
            records.append(_record(job, row, value, status, reason, fold, fold.train, build_id))
    return records, list(folds.values())


def run_walk_forward(
    frame: pd.DataFrame,
    feature_groups: dict[str, str],
    config: ModelConfig,
    modules: list[str],
    build_id: str,
    keep_training_rows: bool = False,
) -> WalkForwardResult:
    """Train and predict every requested module / baseline over the whole grid.

    Folds keep only the counts of their training rows unless ``keep_training_rows``
    (tests that inspect the rows); the full copies do not fit in memory on long grids.
    """
    prepared = prepare_frame(frame)
    jobs = jobs_for(modules, config, feature_groups)
    by_level: dict[str, pd.DataFrame] = {}
    records: list[dict[str, Any]] = []
    folds: list[Fold] = []
    for job in jobs:
        if job.level not in by_level:
            by_level[job.level] = level_rows(prepared, job.level, config, feature_groups)
        job_records, job_folds = run_job(
            job, by_level[job.level], config, build_id, keep_training_rows
        )
        records.extend(job_records)
        folds.extend(job_folds)
    predictions = pd.DataFrame.from_records(records, columns=PREDICTION_COLUMNS)
    predictions["prediction"] = predictions["prediction"].astype("float64")
    return WalkForwardResult(predictions=predictions, folds=folds)


# --------------------------------------------------------------------------- explain


@dataclass
class FoldExplanation:
    module: str
    target: str
    requested_date: date
    retrain_date: date
    is_retrain_date: bool
    schedule_note: str
    fold: Fold
    minimum_reason: str | None
    rows_by_ticker: dict[str, int]
    importances: list[tuple[str, float, float]]


def explain_fold(
    frame: pd.DataFrame,
    feature_groups: dict[str, str],
    config: ModelConfig,
    module: str,
    day: date,
) -> FoldExplanation:
    if module not in config.module_groups:
        raise WalkForwardError(
            f"--explain-fold takes a module group ({', '.join(config.module_groups)})"
        )
    prepared = prepare_frame(frame)
    job = jobs_for([module], config, feature_groups)[0]
    rows = level_rows(prepared, job.level, config, feature_groups)
    dates = sorted(set(rows["grid_date"]))
    if day not in dates:
        raise WalkForwardError(f"{day} is not a grid date of the dataset ({dates[0]}..{dates[-1]})")
    walk = config.walk_forward
    min_dates, min_rows = level_minimums(job.level, config)
    schedule = retrain_dates(rows, job.target, min_dates, min_rows, walk.retrain_every_weeks)
    retrain = fold_for(schedule, day)
    if retrain is None:
        retrain = day
        note = (
            "no retrain date <= this date (training minimums not yet met); "
            "showing the training set as of this date"
        )
        if schedule:
            note += f"; first retrain date is {schedule[0]}"
    else:
        note = f"retrain every {walk.retrain_every_weeks} grid weeks from {schedule[0]}"
    train = training_set(rows, job.target, retrain)
    reason = minimum_reason(train, min_dates, min_rows)
    if reason is None:
        fold = fit_fold(job, rows, retrain, config)
    else:
        tiers = feature_tiers(train.rows, job.features, config.tiers)
        fold = Fold(
            module,
            job.target,
            retrain,
            train,
            STATUS_SKIPPED,
            reason,
            [name for name in job.features if tiers[name]["tier"] in (CORE, FLAGGED)],
            [name for name in job.features if tiers[name]["tier"] == EXPERIMENTAL],
            tiers,
        )
    by_ticker = (
        {str(k): int(v) for k, v in fold.train.rows["ticker"].value_counts().sort_index().items()}
        if job.level == "stock"
        else {}
    )
    importances: list[tuple[str, float, float]] = []
    if fold.model is not None:
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            fold.model,
            _matrix(fold.train.rows, fold.used),
            fold.train.rows[job.target].to_numpy(dtype="float64"),
            scoring="neg_mean_squared_error",
            n_repeats=config.explain.permutation_repeats,
            random_state=config.explain.random_state,
        )
        ranked = sorted(
            zip(fold.used, result.importances_mean, result.importances_std, strict=True),
            key=lambda item: (-item[1], item[0]),
        )
        importances = [
            (name, float(mean), float(std))
            for name, mean, std in ranked[: config.explain.top_importances]
        ]
    return FoldExplanation(
        module=module,
        target=job.target,
        requested_date=day,
        retrain_date=retrain,
        is_retrain_date=retrain == day,
        schedule_note=note,
        fold=fold,
        minimum_reason=reason,
        rows_by_ticker=by_ticker,
        importances=importances,
    )


__all__ = [
    "ALL_FEATURES_EXPERIMENTAL",
    "BASELINES",
    "BASELINE_MARKET_MEAN",
    "BASELINE_TICKER_MEAN",
    "BASELINE_ZERO",
    "PREDICTION_COLUMNS",
    "STATUS_OK",
    "STATUS_SKIPPED",
    "Fold",
    "FoldExplanation",
    "ModuleJob",
    "RegimeConsistencyError",
    "WalkForwardError",
    "WalkForwardResult",
    "available_modules",
    "explain_fold",
    "fit_module_on",
    "fold_for",
    "jobs_for",
    "level_minimums",
    "make_regressor",
    "module_features",
    "prepare_frame",
    "regime_frame",
    "retrain_dates",
    "run_walk_forward",
    "training_set",
    "training_set_until",
]
