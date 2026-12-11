"""Shared, computed-once views of the visual report inputs (read-only).

The example walk-forward fold is refit here, in memory, with the walk-forward
code itself; nothing is saved. Seeds come from configs/model.yaml
(predictor.random_state, explain.random_state), so every figure is deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.evaluate.visual.inputs import VisualInputs
from stockforecast.train.combine import STOCK_MODULES
from stockforecast.train.target import OK
from stockforecast.train.walk_forward import (
    STATUS_OK,
    Fold,
    TrainingSet,
    _matrix,
    fit_module_on,
    module_features,
    prepare_frame,
    training_set,
)


class Missing(Exception):
    """An input of a figure is missing; the message is the Turkish note shown instead."""


@dataclass
class FigureResult:
    key: str
    section: str
    title: str
    caption: str = ""
    png: bytes | None = None
    note: str | None = None


def as_date(value: Any) -> date:
    return pd.Timestamp(value).date()


def fmt(value: float, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace(".", ",")


def pct(value: float, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"%{value * 100:.{digits}f}".replace(".", ",")


@dataclass
class ExampleFold:
    """The last walk-forward retrain date whose predictions already have known labels."""

    module: str
    retrain_date: date
    next_retrain: date | None
    schedule: list[date]
    oos_dates: list[date]


class Context:
    def __init__(self, inputs: VisualInputs) -> None:
        self.inputs = inputs
        self.config = inputs.model_config
        self._folds: dict[str, Fold] = {}
        self._importances: dict[str, list[tuple[str, float, float]]] = {}

    # ------------------------------------------------------------------ frames

    @cached_property
    def prepared(self) -> pd.DataFrame:
        return prepare_frame(self.inputs.dataset)

    @cached_property
    def grid(self) -> list[date]:
        return sorted(set(self.prepared["grid_date"]))

    @cached_property
    def eval_frame(self) -> pd.DataFrame:
        from stockforecast.evaluate.module_report import evaluation_frame

        frame, _, _ = evaluation_frame(self.inputs.dataset, "window", self.inputs.window_weeks)
        return frame

    @cached_property
    def window_dates(self) -> list[date]:
        frame = self.eval_frame
        return sorted({as_date(d) for d in frame.loc[frame["phase"] == "window", "grid_date"]})

    @cached_property
    def scored(self) -> pd.DataFrame:
        """Window-phase, label-OK combined rows with status OK or PRIOR (as in report eval)."""
        from stockforecast.evaluate.eval_report import scored_rows

        if self.inputs.combined.empty:
            return pd.DataFrame()
        return scored_rows(self.inputs.combined, self.eval_frame)

    @cached_property
    def combined(self) -> pd.DataFrame:
        frame = self.inputs.combined.copy()
        if not frame.empty:
            frame["grid_date"] = frame["grid_date"].map(as_date)
        return frame

    @cached_property
    def interval_k(self) -> float | None:
        rule = self.inputs.model_info.get("intervals") or {}
        if rule.get("k") is not None:
            return float(rule["k"])
        rows = self.inputs.eval_tables.get("interval_rows")
        if rows is not None and not rows.empty:
            return float(sorted(set(rows["k"]))[-1])
        return None

    @cached_property
    def interval_rows(self) -> pd.DataFrame:
        rows = self.inputs.eval_tables.get("interval_rows")
        if rows is None or rows.empty or self.interval_k is None:
            return pd.DataFrame()
        chosen = rows.loc[np.isclose(rows["k"], self.interval_k)].copy()
        chosen["grid_date"] = chosen["grid_date"].map(as_date)
        return chosen

    # ------------------------------------------------------------------ fold

    @cached_property
    def stock_modules(self) -> list[str]:
        return [m for m in STOCK_MODULES if m in self.config.module_groups]

    @cached_property
    def example_fold(self) -> ExampleFold | None:
        preds = self.inputs.module_predictions
        if preds.empty:
            return None
        target = self.config.walk_forward.stock_target
        ok = preds.loc[
            (preds["status"] == STATUS_OK)
            & (preds["target_name"] == target)
            & preds["module"].isin(self.stock_modules)
            & preds["trained_at_grid_date"].notna()
        ]
        if ok.empty:
            return None
        module = "price" if "price" in set(ok["module"]) else sorted(set(ok["module"]))[0]
        ok = ok.loc[ok["module"] == module].assign(
            grid_date=lambda f: f["grid_date"].map(as_date),
            trained=lambda f: f["trained_at_grid_date"].map(as_date),
        )
        schedule = sorted(set(ok["trained"]))
        labels = self.prepared.loc[
            (self.prepared["label_status"] == OK) & self.prepared[target].notna(),
            ["ticker", "grid_date"],
        ]
        known = ok.merge(labels, on=["ticker", "grid_date"], how="inner")
        if known.empty:
            return None
        retrain = max(known["trained"])
        later = [d for d in schedule if d > retrain]
        oos = sorted(set(known.loc[known["trained"] == retrain, "grid_date"]))
        return ExampleFold(module, retrain, later[0] if later else None, schedule, oos)

    def fold(self, module: str) -> Fold | None:
        """The example-date fold of one stock module, refit in memory (never saved)."""
        example = self.example_fold
        if example is None or module not in self.config.module_groups:
            return None
        if module not in self._folds:
            target = self.config.walk_forward.stock_target
            train: TrainingSet = training_set(self.prepared, target, example.retrain_date)
            features = module_features(self.inputs.feature_groups, module)
            self._folds[module] = fit_module_on(
                module, target, train, features, example.retrain_date, self.config
            )
        return self._folds[module]

    def oos_rows(self) -> pd.DataFrame:
        example = self.example_fold
        if example is None:
            return pd.DataFrame()
        target = self.config.walk_forward.stock_target
        rows = self.prepared
        return rows.loc[
            rows["grid_date"].isin(example.oos_dates)
            & (rows["label_status"] == OK)
            & rows[target].notna()
        ]

    def importances(self, module: str) -> list[tuple[str, float, float]]:
        """Permutation importances on the fold's training rows (seeded, as --explain-fold)."""
        if module in self._importances:
            return self._importances[module]
        fold = self.fold(module)
        result: list[tuple[str, float, float]] = []
        if fold is not None and fold.model is not None:
            from sklearn.inspection import permutation_importance

            target = self.config.walk_forward.stock_target
            explain = self.config.explain
            done = permutation_importance(
                fold.model,
                _matrix(fold.train.rows, fold.used),
                fold.train.rows[target].to_numpy(dtype="float64"),
                scoring="neg_mean_squared_error",
                n_repeats=explain.permutation_repeats,
                random_state=explain.random_state,
            )
            result = sorted(
                (
                    (name, float(mean), float(std))
                    for name, mean, std in zip(
                        fold.used, done.importances_mean, done.importances_std, strict=True
                    )
                ),
                key=lambda item: (-item[1], item[0]),
            )
        self._importances[module] = result
        return result


__all__ = ["Context", "ExampleFold", "FigureResult", "Missing", "as_date", "fmt", "pct"]
