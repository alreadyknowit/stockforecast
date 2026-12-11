"""Final model: every module predictor trained on all labeled rows, plus the latest weights.

Training rows of every predictor: label_status OK, a non-NULL target and
``label_available_time <= cutoff``, where the caller passes the latest stored
SPY price time as the cutoff. Feature tiers, the training minimums and the
predictor parameters are the same as in the walk-forward folds (Prompt 12).
The combination uses the latest fitted combine weights unchanged.

This module works on the frames it is given; it never opens the store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.train.combine import (
    MARKET_MODULES,
    PART_EXCESS,
    PART_SPY,
    STOCK_MODULES,
    PartFit,
    combine_block,
    combined_frame,
)
from stockforecast.train.model_config import ModelConfig
from stockforecast.train.walk_forward import (
    BASELINE_MARKET_MEAN,
    BASELINE_TICKER_MEAN,
    STATUS_OK,
    STATUS_SKIPPED,
    _matrix,
    fit_module_on,
    jobs_for,
    level_minimums,
    level_rows,
    minimum_reason,
    prepare_frame,
    regime_frame,
    training_set_until,
)

FINAL_MODULES_EXTRA = (BASELINE_TICKER_MEAN, BASELINE_MARKET_MEAN)


@dataclass
class FinalPredictor:
    """One trained module predictor or baseline of the final model."""

    module: str
    target: str
    level: str
    status: str
    reason: str | None
    n_rows: int
    n_dates: int
    first_grid_date: date | None
    last_grid_date: date | None
    label_until: str | None
    features_used: list[str] = field(default_factory=list)
    features_excluded: list[str] = field(default_factory=list)
    tiers: dict[str, dict[str, Any]] = field(default_factory=dict)
    model: Any = None
    market_mean: float | None = None
    ticker_means: dict[str, float] = field(default_factory=dict)
    ticker_counts: dict[str, int] = field(default_factory=dict)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Predictions for level rows; NaN where this predictor gives none."""
        n = len(rows)
        if self.status != STATUS_OK:
            return np.full(n, np.nan)
        if self.model is not None:
            values = self.model.predict(_matrix(rows, self.features_used))
            return np.asarray(values, dtype="float64")
        if self.module == BASELINE_MARKET_MEAN and self.market_mean is not None:
            return np.full(n, float(self.market_mean))
        if self.module == BASELINE_TICKER_MEAN:
            return np.array(
                [self.ticker_means.get(str(ticker), np.nan) for ticker in rows["ticker"]],
                dtype="float64",
            )
        return np.full(n, np.nan)


def _range(train_rows: pd.DataFrame) -> tuple[date | None, date | None, str | None]:
    if train_rows.empty:
        return None, None, None
    until = pd.Timestamp(train_rows["label_available_time"].max()).isoformat()
    return min(train_rows["grid_date"]), max(train_rows["grid_date"]), until


def train_final(
    frame: pd.DataFrame,
    feature_groups: dict[str, str],
    config: ModelConfig,
    cutoff: datetime,
) -> dict[str, FinalPredictor]:
    """Train every module group and the two combination baselines on all labeled rows."""
    prepared = prepare_frame(frame)
    walk = config.walk_forward
    modules = [*config.module_groups, *FINAL_MODULES_EXTRA]
    by_level: dict[str, pd.DataFrame] = {}
    result: dict[str, FinalPredictor] = {}
    for job in jobs_for(modules, config, feature_groups):
        if job.level not in by_level:
            by_level[job.level] = level_rows(prepared, job.level, config, feature_groups)
        train = training_set_until(by_level[job.level], job.target, cutoff)
        first, last, until = _range(train.rows)
        predictor = FinalPredictor(
            module=job.module,
            target=job.target,
            level=job.level,
            status=STATUS_OK,
            reason=None,
            n_rows=train.n_rows,
            n_dates=train.n_dates,
            first_grid_date=first,
            last_grid_date=last,
            label_until=until,
        )
        shortfall = minimum_reason(train, *level_minimums(job.level, config))
        if job.module in config.module_groups:
            if shortfall is not None:
                predictor.status, predictor.reason = STATUS_SKIPPED, shortfall
            else:
                fold = fit_module_on(
                    job.module, job.target, train, job.features, cutoff.date(), config
                )
                predictor.status, predictor.reason = fold.status, fold.reason
                predictor.features_used = list(fold.used)
                predictor.features_excluded = list(fold.excluded)
                predictor.tiers = fold.tiers
                predictor.model = fold.model
        elif job.module == BASELINE_MARKET_MEAN:
            if train.n_rows == 0:
                predictor.status, predictor.reason = STATUS_SKIPPED, "no training rows"
            else:
                predictor.market_mean = float(train.rows[job.target].mean())
        elif job.module == BASELINE_TICKER_MEAN:
            stats = train.rows.groupby("ticker")[job.target].agg(["mean", "count"])
            predictor.ticker_counts = {str(k): int(v) for k, v in stats["count"].items()}
            predictor.ticker_means = {
                str(ticker): float(row["mean"])
                for ticker, row in stats.iterrows()
                if int(row["count"]) >= walk.min_ticker_labels
            }
            if not predictor.ticker_means:
                predictor.status = STATUS_SKIPPED
                predictor.reason = f"no ticker has >= {walk.min_ticker_labels} training labels"
        result[job.module] = predictor
    return result


@dataclass
class FinalModel:
    predictors: dict[str, FinalPredictor]
    fits: dict[str, PartFit]

    def module_values(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Stock rows with STOCK_MODULES columns, and MARKET_MODULES per grid date."""
        prepared = prepare_frame(frame)
        stock = prepared.copy()
        for module in STOCK_MODULES:
            predictor = self.predictors.get(module)
            stock[module] = (
                predictor.predict(prepared) if predictor is not None else np.nan
            )
        regime = self.predictors.get("regime")
        regime_target = regime.target if regime is not None else "y_spy"
        features = list(regime.features_used) if regime is not None else []
        dates = regime_frame(prepared, features, regime_target)
        market = pd.DataFrame(index=pd.Index(dates["grid_date"], name="grid_date"))
        for module in MARKET_MODULES:
            predictor = self.predictors.get(module)
            market[module] = predictor.predict(dates) if predictor is not None else np.nan
        return stock, market

    def predict(self, frame: pd.DataFrame, build_id: str) -> pd.DataFrame:
        """Combined forecast rows for the given dataset rows (same columns as the table)."""
        stock, market = self.module_values(frame)
        records = combine_block(
            stock, market, self.fits[PART_EXCESS], self.fits[PART_SPY], build_id
        )
        return combined_frame(records)


def features_payload(predictors: dict[str, FinalPredictor]) -> dict[str, Any]:
    """Per module: status, features used / excluded and missing shares on its training rows."""
    return {
        name: {
            "target": p.target,
            "status": p.status,
            "reason": p.reason,
            "features_used": p.features_used,
            "features_excluded": p.features_excluded,
            "missing_share": {
                feature: info.get("missing_share") for feature, info in p.tiers.items()
            },
            "tier": {feature: info.get("tier") for feature, info in p.tiers.items()},
        }
        for name, p in predictors.items()
    }


def training_payload(predictors: dict[str, FinalPredictor]) -> dict[str, Any]:
    return {
        name: {
            "target": p.target,
            "level": p.level,
            "status": p.status,
            "rows": p.n_rows,
            "grid_dates": p.n_dates,
            "first_grid_date": None if p.first_grid_date is None else str(p.first_grid_date),
            "last_grid_date": None if p.last_grid_date is None else str(p.last_grid_date),
            "label_until": p.label_until,
        }
        for name, p in predictors.items()
    }


__all__ = [
    "FinalModel",
    "FinalPredictor",
    "features_payload",
    "train_final",
    "training_payload",
]
