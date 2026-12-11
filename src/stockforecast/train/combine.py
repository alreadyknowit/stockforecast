"""Constrained, 12-week-lagged combination of the walk-forward module predictions.

Two parts are combined separately (see configs/model.yaml ``combine``):

- excess: ``y_excess_hat = sum_m w_m * pred_m`` over STOCK_MODULES (per ticker row)
- spy:    ``y_spy_hat = a * pred_regime + b * pred_baseline_market_mean`` (per grid date)

``y_total_hat = y_spy_hat + y_excess_hat`` and ``price_hat = base_close *
exp(y_total_hat)``. price_hat is a documented approximation: base_close is the
raw close at base_day and y_total is a log return of the average adjusted close
over the target week, so dividends paid inside the horizon are not removed.

Disabled modules (``combine.disabled_modules``) keep their column and a weight
of exactly 0: they are not fit, not eligible, and do not decide which rows or
dates a part is fit on. Their module predictors are still trained elsewhere.

Constraints: every weight >= 0 and the weights of a part sum to <= 1; the
remainder ``w_zero`` is the weight of the implicit zero ("no change") forecast.

Lag rule: a fit at grid date T only uses rows with label_status OK and
``label_available_time <= grid_as_of(T)``; their module predictions are already
out of sample (Prompt 12). Weights fit at T apply to grid dates in
[T, next fit date). When an eligible module has no OK prediction for a row, its
weight moves to w_zero for that row (never renormalized onto other modules).

This module only works on the frames it is given; it never opens the store.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.calendar_utils import grid_as_of
from stockforecast.train.model_config import CombineConfig, ModelConfig
from stockforecast.train.target import OK
from stockforecast.train.walk_forward import (
    BASELINE_MARKET_MEAN,
    BASELINE_TICKER_MEAN,
    STATUS_OK,
    fold_for,
    prepare_frame,
    regime_frame,
)

STOCK_MODULES = ("price", "fundamental", "valuation", "events", "news", BASELINE_TICKER_MEAN)
MARKET_MODULES = ("regime", BASELINE_MARKET_MEAN)
PART_EXCESS = "excess"
PART_SPY = "spy"
FIT_OK = "OK"
FIT_PRIOR = "PRIOR"
ROW_OK = "OK"
ROW_PRIOR = "PRIOR"
ROW_SKIPPED = "SKIPPED"
CONTRIB_COLUMNS = [f"contrib_{name}" for name in (*STOCK_MODULES, *MARKET_MODULES)]
WEIGHT_COLUMNS = [
    "fit_grid_date",
    "part",
    "module",
    "weight",
    "prior_weight",
    "coverage",
    "eligible",
    "w_zero",
    "n_rows",
    "n_dates",
    "train_label_until",
    "status",
    "reason",
    "dataset_build_id",
]
COMBINED_COLUMNS = [
    "ticker",
    "grid_date",
    "as_of",
    "y_excess_hat",
    "y_spy_hat",
    "y_total_hat",
    "price_hat",
    "base_close",
    *CONTRIB_COLUMNS,
    "excess_weight_coverage",
    "spy_weight_coverage",
    "weight_coverage",
    "integrity_score",
    "weights_fit_grid_date",
    "status",
    "reason",
    "dataset_build_id",
]
BEFORE_FIRST_FIT = "before the first combine fit (no OK module prediction yet)"
# Weights below this (in absolute value) after SLSQP are numerical noise.
WEIGHT_TOLERANCE = 1e-8


class CombineError(RuntimeError):
    """The combination cannot be fit as configured (e.g. the solver did not converge)."""


@dataclass(frozen=True)
class PartSpec:
    name: str
    modules: tuple[str, ...]
    target: str
    level: str  # "stock" (ticker rows) or "regime" (one row per grid date)
    disabled: tuple[str, ...] = ()

    @property
    def active(self) -> tuple[str, ...]:
        return tuple(name for name in self.modules if name not in self.disabled)


def part_specs(
    config: ModelConfig, modules: Collection[str] | None = None
) -> tuple[PartSpec, PartSpec]:
    """The two parts; ``modules`` (optional) keeps only those modules (ablation)."""
    walk = config.walk_forward
    known = set(STOCK_MODULES) | set(MARKET_MODULES)
    if modules is not None:
        unknown = set(modules) - known
        if unknown:
            raise CombineError(f"unknown combine module(s) {sorted(unknown)}")
    disabled = set(config.combine.disabled_modules)
    if disabled - known:
        raise CombineError(
            f"combine.disabled_modules has unknown module(s) {sorted(disabled - known)}"
        )

    def keep(names: tuple[str, ...]) -> tuple[str, ...]:
        return names if modules is None else tuple(name for name in names if name in modules)

    def off(names: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(name for name in names if name in disabled)

    excess, spy = keep(STOCK_MODULES), keep(MARKET_MODULES)
    return (
        PartSpec(PART_EXCESS, excess, walk.stock_target, "stock", off(excess)),
        PartSpec(PART_SPY, spy, walk.regime_target, "regime", off(spy)),
    )


@dataclass
class PartFit:
    """The weights of one part fit at one grid date (or the prior)."""

    part: str
    fit_date: date
    modules: tuple[str, ...]
    weights: dict[str, float]
    prior: dict[str, float]
    coverage: dict[str, float | None]
    eligible: dict[str, bool]
    n_rows: int
    n_dates: int
    train_label_until: pd.Timestamp | None
    status: str
    reason: str | None = None
    disabled: tuple[str, ...] = ()

    @property
    def w_zero(self) -> float:
        return max(0.0, 1.0 - sum(self.weights.values()))

    def to_json(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "fit_grid_date": self.fit_date.isoformat(),
            "modules": list(self.modules),
            "weights": self.weights,
            "w_zero": self.w_zero,
            "prior": self.prior,
            "coverage": self.coverage,
            "eligible": self.eligible,
            "n_rows": self.n_rows,
            "n_dates": self.n_dates,
            "train_label_until": None
            if self.train_label_until is None
            else pd.Timestamp(self.train_label_until).isoformat(),
            "status": self.status,
            "reason": self.reason,
            "disabled": list(self.disabled),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PartFit:
        until = data.get("train_label_until")
        return cls(
            part=data["part"],
            fit_date=date.fromisoformat(data["fit_grid_date"]),
            modules=tuple(data["modules"]),
            weights={k: float(v) for k, v in data["weights"].items()},
            prior={k: float(v) for k, v in data["prior"].items()},
            coverage=dict(data["coverage"]),
            eligible={k: bool(v) for k, v in data["eligible"].items()},
            n_rows=int(data["n_rows"]),
            n_dates=int(data["n_dates"]),
            train_label_until=None if until is None else pd.Timestamp(until),
            status=data["status"],
            reason=data.get("reason"),
            disabled=tuple(data.get("disabled", ())),
        )


# --------------------------------------------------------------------------- frames


def _keys(level: str) -> list[str]:
    return ["ticker", "grid_date"] if level == "stock" else ["grid_date"]


def prediction_wide(predictions: pd.DataFrame, part: PartSpec) -> pd.DataFrame:
    """OK module predictions of a part, one column per module, indexed by the row keys.

    A module with no OK prediction for a row is NaN in that row (nothing filled).
    """
    keys = _keys(part.level)
    empty_index = (
        pd.MultiIndex.from_tuples([], names=keys) if len(keys) > 1 else pd.Index([], name=keys[0])
    )
    if predictions.empty:
        return pd.DataFrame(index=empty_index, columns=list(part.modules), dtype="float64")
    frame = predictions.assign(
        grid_date=predictions["grid_date"].map(lambda value: pd.Timestamp(value).date())
    )
    level_mask = frame["ticker"].notna() if part.level == "stock" else frame["ticker"].isna()
    chosen = frame.loc[
        level_mask
        & frame["module"].isin(part.modules)
        & (frame["target_name"] == part.target)
        & (frame["status"] == STATUS_OK)
        & frame["prediction"].notna()
    ]
    duplicated = chosen.duplicated([*keys, "module"])
    if duplicated.any():
        raise CombineError(
            f"{int(duplicated.sum())} duplicate module predictions for part {part.name}"
        )
    if chosen.empty:
        return pd.DataFrame(index=empty_index, columns=list(part.modules), dtype="float64")
    index = keys if len(keys) > 1 else keys[0]
    wide = chosen.pivot(index=index, columns="module", values="prediction")
    for module in part.modules:
        if module not in wide.columns:
            wide[module] = np.nan
    return wide[list(part.modules)].astype("float64")


def level_frame(prepared: pd.DataFrame, part: PartSpec) -> pd.DataFrame:
    """Dataset rows of a part's level (stock rows, or one row per grid date)."""
    if part.level == "stock":
        return prepared
    return regime_frame(prepared, [], part.target)


def joined_rows(prepared: pd.DataFrame, predictions: pd.DataFrame, part: PartSpec) -> pd.DataFrame:
    """Level rows with the part's module predictions as columns."""
    rows = level_frame(prepared, part)
    wide = prediction_wide(predictions, part)
    keys = _keys(part.level)
    return rows.drop(columns=[m for m in part.modules if m in rows.columns]).join(
        wide, on=keys if len(keys) > 1 else keys[0]
    )


# --------------------------------------------------------------------------- fitting


def solve_weights(
    x: np.ndarray,
    y: np.ndarray,
    prior: np.ndarray,
    penalty: float,
    max_iter: int,
    ftol: float,
) -> np.ndarray:
    """argmin MSE(y, x w) + penalty * ||w - prior||^2 s.t. w >= 0, sum(w) <= 1 (SLSQP).

    The objective is scaled internally by 1 / mean(y^2) for conditioning; the
    minimizer is unchanged. Raises CombineError if SLSQP does not converge.
    """
    from scipy.optimize import minimize

    n, k = x.shape
    scale = float(np.mean(y**2))
    scale = 1.0 / scale if scale > 0 else 1.0

    def objective(w: np.ndarray) -> float:
        residual = x @ w - y
        diff = w - prior
        return scale * (float(residual @ residual) / n + penalty * float(diff @ diff))

    def gradient(w: np.ndarray) -> np.ndarray:
        return scale * (2.0 * x.T @ (x @ w - y) / n + 2.0 * penalty * (w - prior))

    result = minimize(
        objective,
        x0=prior.copy(),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[
            {"type": "ineq", "fun": lambda w: 1.0 - float(np.sum(w)), "jac": lambda w: -np.ones(k)}
        ],
        options={"maxiter": max_iter, "ftol": ftol},
    )
    if not result.success:
        raise CombineError(f"SLSQP did not converge: {result.message} (nit={result.nit})")
    weights = np.asarray(result.x, dtype="float64")
    if (weights < -WEIGHT_TOLERANCE).any() or weights.sum() > 1.0 + WEIGHT_TOLERANCE:
        raise CombineError(f"SLSQP returned weights outside the constraints: {weights}")
    weights = np.where(weights < 0.0, 0.0, weights)
    total = float(weights.sum())
    if total > 1.0:
        weights = weights / total
    return weights


def fit_part(
    joined: pd.DataFrame, part: PartSpec, fit_date: date, config: CombineConfig
) -> PartFit:
    """Fit a part's weights at grid date ``fit_date`` from lagged, label-OK rows only."""
    cutoff = pd.Timestamp(grid_as_of(fit_date))
    modules = list(part.modules)
    active = list(part.active)
    labeled = joined.loc[
        (joined["label_status"] == OK)
        & joined[part.target].notna()
        & (joined["label_available_time"] <= cutoff)
    ]
    present = labeled[modules].notna()
    # Disabled modules never decide which rows are informative.
    informative = labeled.loc[present[active].any(axis=1)] if active else labeled.iloc[0:0]
    coverage: dict[str, float | None] = {}
    for module in modules:
        coverage[module] = (
            float(present.loc[informative.index, module].mean()) if len(informative) else None
        )
    if len(informative):
        eligible = [m for m in active if (coverage[m] or 0.0) >= config.min_module_coverage]
    else:
        # Nothing to judge coverage on yet: every enabled module keeps its prior weight.
        eligible = list(active)
    fit_rows = (
        informative.loc[informative[eligible].notna().all(axis=1)]
        if eligible
        else informative.iloc[0:0]
    )
    n_rows = int(len(fit_rows))
    n_dates = int(fit_rows["grid_date"].nunique())
    until = fit_rows["label_available_time"].max() if n_rows else None
    prior = {m: (config.prior_total / len(eligible) if m in eligible else 0.0) for m in modules}
    flags = {m: m in eligible for m in modules}
    fit = PartFit(
        part=part.name,
        fit_date=fit_date,
        modules=part.modules,
        weights=dict(prior),
        prior=prior,
        coverage=coverage,
        eligible=flags,
        n_rows=n_rows,
        n_dates=n_dates,
        train_label_until=until,
        status=FIT_PRIOR,
        disabled=part.disabled,
    )
    if not eligible:
        fit.reason = (
            f"no module has OK predictions on >= {config.min_module_coverage:.0%} of the "
            f"{len(informative)} training rows; all weight on w_zero"
        )
        return fit
    if n_dates < config.min_weight_dates:
        fit.reason = (
            f"{n_dates} distinct label dates with every eligible module present "
            f"(< min_weight_dates {config.min_weight_dates}); using w_prior"
        )
        return fit
    x = fit_rows[eligible].to_numpy(dtype="float64")
    y = fit_rows[part.target].to_numpy(dtype="float64")
    solved = solve_weights(
        x,
        y,
        np.array([prior[m] for m in eligible]),
        config.penalty,
        config.solver_max_iter,
        config.solver_ftol,
    )
    fit.weights = {m: 0.0 for m in modules}
    fit.weights.update({m: float(w) for m, w in zip(eligible, solved, strict=True)})
    fit.status = FIT_OK
    return fit


# --------------------------------------------------------------------------- applying


@dataclass
class Applied:
    hat: np.ndarray
    contributions: dict[str, np.ndarray]
    coverage: np.ndarray  # share of non-zero weight available (NaN if no non-zero weight)
    nonzero_total: float
    available_nonzero: np.ndarray
    any_present: np.ndarray


def apply_weights(values: pd.DataFrame, fit: PartFit) -> Applied:
    """Combine one part for each row; an unavailable module's weight goes to w_zero."""
    n = len(values)
    hat = np.zeros(n)
    available_nonzero = np.zeros(n)
    contributions: dict[str, np.ndarray] = {}
    nonzero_total = 0.0
    for module in fit.modules:
        column = (
            values[module].to_numpy(dtype="float64") if module in values else np.full(n, np.nan)
        )
        present = ~np.isnan(column)
        weight = fit.weights.get(module, 0.0)
        # "+ 0.0" turns -0.0 (zero weight x negative prediction) into 0.0.
        contribution = np.where(present, weight * np.where(present, column, 0.0) + 0.0, np.nan)
        contributions[module] = contribution
        hat += np.where(present, contribution, 0.0)
        if weight > 0:
            nonzero_total += weight
            available_nonzero += np.where(present, weight, 0.0)
    coverage = (
        available_nonzero / nonzero_total if nonzero_total > 0 else np.full(n, np.nan)
    )
    enabled = [m for m in fit.modules if m in values and m not in fit.disabled]
    any_present = (
        values[enabled].notna().any(axis=1).to_numpy()
        if n
        else np.zeros(0, dtype=bool)
    )
    return Applied(hat, contributions, coverage, nonzero_total, available_nonzero, any_present)


def combine_block(
    stock: pd.DataFrame,
    market: pd.DataFrame,
    excess_fit: PartFit | None,
    spy_fit: PartFit | None,
    build_id: str,
) -> list[dict[str, Any]]:
    """Combined rows for stock rows sharing one pair of fits.

    ``stock`` holds ticker rows with the STOCK_MODULES columns (and base_close,
    integrity_score); ``market`` is indexed by grid_date with MARKET_MODULES.
    """
    records: list[dict[str, Any]] = []
    if excess_fit is None or spy_fit is None:
        for row in stock.itertuples(index=False):
            records.append(_skipped(row, build_id, BEFORE_FIRST_FIT))
        return records
    market_rows = market.reindex(list(stock["grid_date"]))
    excess = apply_weights(stock, excess_fit)
    spy = apply_weights(market_rows.reset_index(drop=True), spy_fit)
    nonzero_total = excess.nonzero_total + spy.nonzero_total
    for index, row in enumerate(stock.itertuples(index=False)):
        available = excess.available_nonzero[index] + spy.available_nonzero[index]
        if nonzero_total > 0:
            skip = available == 0
            coverage = available / nonzero_total
        else:
            skip = not (excess.any_present[index] or spy.any_present[index])
            coverage = math.nan
        if skip:
            records.append(
                _skipped(
                    row,
                    build_id,
                    "no OK prediction of any module with a non-zero weight for this row",
                    excess_fit.fit_date,
                )
            )
            continue
        y_excess = float(excess.hat[index])
        y_spy = float(spy.hat[index])
        y_total = y_excess + y_spy
        base_close = _float(row.base_close)
        prior_parts = [f.part for f in (excess_fit, spy_fit) if f.status != FIT_OK]
        record = {
            "ticker": row.ticker,
            "grid_date": row.grid_date,
            "as_of": row.as_of,
            "y_excess_hat": y_excess,
            "y_spy_hat": y_spy,
            "y_total_hat": y_total,
            "price_hat": base_close * math.exp(y_total) if not math.isnan(base_close) else None,
            "base_close": None if math.isnan(base_close) else base_close,
            "excess_weight_coverage": _nan_none(excess.coverage[index]),
            "spy_weight_coverage": _nan_none(spy.coverage[index]),
            "weight_coverage": _nan_none(coverage),
            "integrity_score": _nan_none(_float(row.integrity_score)),
            "weights_fit_grid_date": excess_fit.fit_date,
            "status": ROW_PRIOR if prior_parts else ROW_OK,
            "reason": (
                "weights of part(s) " + ", ".join(prior_parts) + " are the prior (status PRIOR)"
                if prior_parts
                else None
            ),
            "dataset_build_id": build_id,
        }
        for applied, modules in ((excess, STOCK_MODULES), (spy, MARKET_MODULES)):
            for module in modules:
                values = applied.contributions.get(module)
                record[f"contrib_{module}"] = None if values is None else _nan_none(values[index])
        records.append(record)
    return records


def _float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _nan_none(value: Any) -> float | None:
    value = _float(value)
    return None if math.isnan(value) else value


def _skipped(row: Any, build_id: str, reason: str, fit_date: date | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {column: None for column in COMBINED_COLUMNS}
    record.update(
        ticker=row.ticker,
        grid_date=row.grid_date,
        as_of=row.as_of,
        base_close=_nan_none(row.base_close),
        integrity_score=_nan_none(row.integrity_score),
        weights_fit_grid_date=fit_date,
        status=ROW_SKIPPED,
        reason=reason,
        dataset_build_id=build_id,
    )
    return record


def combined_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records, columns=COMBINED_COLUMNS)
    numeric = [
        "y_excess_hat",
        "y_spy_hat",
        "y_total_hat",
        "price_hat",
        "base_close",
        *CONTRIB_COLUMNS,
        "excess_weight_coverage",
        "spy_weight_coverage",
        "weight_coverage",
        "integrity_score",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column]).astype("float64")
    return frame


# --------------------------------------------------------------------------- runner


@dataclass
class CombineResult:
    weights: pd.DataFrame
    predictions: pd.DataFrame
    fits: list[PartFit] = field(default_factory=list)
    schedule: list[date] = field(default_factory=list)


def weights_frame(fits: list[PartFit], build_id: str) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for fit in fits:
        for module in fit.modules:
            records.append(
                {
                    "fit_grid_date": fit.fit_date,
                    "part": fit.part,
                    "module": module,
                    "weight": fit.weights.get(module, 0.0),
                    "prior_weight": fit.prior.get(module, 0.0),
                    "coverage": fit.coverage.get(module),
                    "eligible": fit.eligible.get(module, False),
                    "w_zero": fit.w_zero,
                    "n_rows": fit.n_rows,
                    "n_dates": fit.n_dates,
                    "train_label_until": fit.train_label_until,
                    "status": fit.status,
                    "reason": fit.reason,
                    "dataset_build_id": build_id,
                }
            )
    frame = pd.DataFrame.from_records(records, columns=WEIGHT_COLUMNS)
    frame["coverage"] = pd.to_numeric(frame["coverage"]).astype("float64")
    return frame


def fit_schedule(dates: list[date], first: date, every_weeks: int) -> list[date]:
    """Grid dates from ``first`` on, every ``every_weeks`` grid weeks."""
    return [day for day in sorted(dates) if day >= first][::every_weeks]


def run_combine(
    dataset: pd.DataFrame,
    module_predictions: pd.DataFrame,
    config: ModelConfig,
    build_id: str,
    modules: Collection[str] | None = None,
) -> CombineResult:
    """Fit lagged weights on the grid schedule and combine every dataset row.

    ``modules`` restricts both parts to a subset of STOCK_MODULES / MARKET_MODULES
    (ablation, Prompt 14); None uses every module.
    """
    prepared = prepare_frame(dataset)
    excess_part, spy_part = part_specs(config, modules)
    excess_rows = joined_rows(prepared, module_predictions, excess_part)
    spy_rows = joined_rows(prepared, module_predictions, spy_part)
    spy_modules = list(spy_part.modules)
    excess_active, spy_active = list(excess_part.active), list(spy_part.active)
    with_prediction = sorted(
        set(excess_rows.loc[excess_rows[excess_active].notna().any(axis=1), "grid_date"])
        | set(spy_rows.loc[spy_rows[spy_active].notna().any(axis=1), "grid_date"])
    )
    if not with_prediction:
        raise CombineError(
            "no OK module prediction to combine; run `python -m stockforecast train modules --all`"
        )
    dates = sorted(set(prepared["grid_date"]))
    schedule = fit_schedule(dates, with_prediction[0], config.combine.retrain_every_weeks)
    fits: dict[tuple[str, date], PartFit] = {}
    for day in schedule:
        fits[(PART_EXCESS, day)] = fit_part(excess_rows, excess_part, day, config.combine)
        fits[(PART_SPY, day)] = fit_part(spy_rows, spy_part, day, config.combine)
    market = spy_rows.set_index("grid_date")[spy_modules]
    records: list[dict[str, Any]] = []
    fold_of = excess_rows["grid_date"].map(lambda day: fold_for(schedule, day))
    for fit_date, block in excess_rows.groupby(fold_of, sort=True, dropna=False):
        fit_date = None if pd.isna(fit_date) else fit_date
        records.extend(
            combine_block(
                block,
                market,
                None if fit_date is None else fits[(PART_EXCESS, fit_date)],
                None if fit_date is None else fits[(PART_SPY, fit_date)],
                build_id,
            )
        )
    predictions = combined_frame(records).sort_values(["grid_date", "ticker"], kind="stable")
    ordered = [fits[(part, day)] for day in schedule for part in (PART_EXCESS, PART_SPY)]
    return CombineResult(
        weights=weights_frame(ordered, build_id),
        predictions=predictions.reset_index(drop=True),
        fits=ordered,
        schedule=schedule,
    )


def latest_fits(
    weights: pd.DataFrame, disabled: Collection[str] = ()
) -> dict[str, PartFit]:
    """Rebuild the latest PartFit of each part from stored combine_weights rows.

    ``disabled`` (combine.disabled_modules) is recorded on the fits; the stored
    weights of those modules are already 0.
    """
    if weights.empty:
        raise CombineError("no combine weights stored; run `python -m stockforecast train combine`")
    frame = weights.assign(
        fit_grid_date=weights["fit_grid_date"].map(lambda value: pd.Timestamp(value).date())
    )
    result: dict[str, PartFit] = {}
    for part, group in frame.groupby("part", sort=True):
        last = group.loc[group["fit_grid_date"] == group["fit_grid_date"].max()]
        order = {m: i for i, m in enumerate((*STOCK_MODULES, *MARKET_MODULES))}
        last = last.sort_values("module", key=lambda col: col.map(order), kind="stable")
        first = last.iloc[0]
        until = first["train_label_until"]
        result[str(part)] = PartFit(
            part=str(part),
            fit_date=first["fit_grid_date"],
            modules=tuple(last["module"]),
            weights={r.module: float(r.weight) for r in last.itertuples()},
            prior={r.module: float(r.prior_weight) for r in last.itertuples()},
            coverage={
                r.module: None if pd.isna(r.coverage) else float(r.coverage)
                for r in last.itertuples()
            },
            eligible={r.module: bool(r.eligible) for r in last.itertuples()},
            n_rows=int(first["n_rows"]),
            n_dates=int(first["n_dates"]),
            train_label_until=None if pd.isna(until) else pd.Timestamp(until),
            status=str(first["status"]),
            reason=None if pd.isna(first["reason"]) else str(first["reason"]),
            disabled=tuple(m for m in last["module"] if m in set(disabled)),
        )
        if any(result[str(part)].weights.get(m, 0.0) != 0.0 for m in result[str(part)].disabled):
            raise CombineError(
                f"stored combine weights give a disabled module of part {part} a non-zero "
                "weight; rerun `python -m stockforecast train combine`"
            )
    missing = {PART_EXCESS, PART_SPY} - set(result)
    if missing:
        raise CombineError(f"combine weights lack part(s) {sorted(missing)}")
    return result


__all__ = [
    "COMBINED_COLUMNS",
    "CONTRIB_COLUMNS",
    "MARKET_MODULES",
    "PART_EXCESS",
    "PART_SPY",
    "STOCK_MODULES",
    "WEIGHT_COLUMNS",
    "CombineError",
    "CombineResult",
    "PartFit",
    "PartSpec",
    "apply_weights",
    "combine_block",
    "fit_part",
    "joined_rows",
    "latest_fits",
    "part_specs",
    "run_combine",
    "solve_weights",
]
