"""Out-of-sample error of the walk-forward module predictions (``report modules``).

Works on two in-memory frames: the module_predictions rows and the modeling
dataset. It never opens the store. Only predictions with status OK on rows
whose label is OK (and realized target non-NULL) are scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.train.target import OK
from stockforecast.train.walk_forward import BASELINES, STATUS_OK, prepare_frame, regime_frame

PHASES = ("window", "warmup", "all")
# Evaluation phases on the command line: window (default) = the last window_weeks
# weeks of the window phase; all-window = every window-phase week (they differ only
# in grid_mode expanding, once the window outgrows window_weeks).
EVAL_PHASES = ("window", "all-window", "warmup", "all")
EARLY_WINDOW = "window_early"


def evaluation_frame(
    dataset: pd.DataFrame, phase: str, window_weeks: int
) -> tuple[pd.DataFrame, str, str]:
    """(dataset, phase for the report functions, note) for an evaluation phase.

    ``window``: window-phase weeks before the last ``window_weeks`` are relabeled
    ``window_early`` (not scored; still in the interval residual pool).
    ``all-window``: every window-phase week, reported as phase ``window``.
    """
    if phase not in EVAL_PHASES:
        raise ValueError(f"phase must be one of {', '.join(EVAL_PHASES)}")
    days = sorted(pd.to_datetime(dataset.loc[dataset["phase"] == "window", "grid_date"]).unique())
    if phase == "all-window":
        return dataset, "window", f"all-window: all {len(days)} window-phase weeks"
    if phase != "window":
        return dataset, phase, phase
    if len(days) <= window_weeks:
        return dataset, "window", f"window: {len(days)} window-phase weeks"
    keep_from = days[-window_weeks] if window_weeks > 0 else None
    early = (dataset["phase"] == "window") & (
        True if keep_from is None else pd.to_datetime(dataset["grid_date"]) < keep_from
    )
    relabeled = dataset.copy()
    relabeled.loc[early, "phase"] = EARLY_WINDOW
    return relabeled, "window", (
        f"window: the last {window_weeks} of {len(days)} window-phase weeks "
        "(use --phase all-window for all of them)"
    )


@dataclass
class ReportTable:
    title: str
    rows: pd.DataFrame
    notes: list[str] = field(default_factory=list)


@dataclass
class ModuleReport:
    phase: str
    horizon_weeks: int
    min_universe: int
    phase_dates: list[date]
    non_overlap_dates: list[date]
    split_after: date | None
    tables: list[ReportTable]
    warnings: list[str]


def realized_frame(predictions: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Attach phase, label_status and the realized target to every prediction row."""
    frame = prepare_frame(dataset)
    predictions = predictions.assign(
        grid_date=predictions["grid_date"].map(lambda value: pd.Timestamp(value).date())
    )
    out: list[pd.DataFrame] = []
    stock = predictions.loc[predictions["ticker"].notna()]
    for target, group in stock.groupby("target_name", sort=False):
        labels = frame[["ticker", "grid_date", "phase", "label_status", target]].rename(
            columns={target: "realized"}
        )
        out.append(group.merge(labels, on=["ticker", "grid_date"], how="left"))
    regime = predictions.loc[predictions["ticker"].isna()]
    for target, group in regime.groupby("target_name", sort=False):
        dates = regime_frame(frame, [], target)[["grid_date", "phase", "label_status", target]]
        dates = dates.rename(columns={target: "realized"})
        out.append(group.merge(dates, on="grid_date", how="left"))
    if not out:
        return predictions.assign(phase=None, label_status=None, realized=np.nan)
    return pd.concat(out, ignore_index=True)


def _spearman(a: pd.Series, b: pd.Series) -> float:
    if a.nunique() < 2 or b.nunique() < 2:
        return math.nan
    return float(a.rank().corr(b.rank()))


def _t_stat(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    std = float(np.std(values, ddof=1))
    if std == 0:
        return math.nan
    return float(np.mean(values) / (std / math.sqrt(len(values))))


def _metrics(
    rows: pd.DataFrame, non_overlap: set[date], min_universe: int, regime: bool
) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    y = rows["realized"].to_numpy(dtype="float64")
    p = rows["prediction"].to_numpy(dtype="float64")
    n = len(rows)
    result: dict[str, Any] = {"n": n}
    if n == 0:
        result.update(MAE=math.nan, RMSE=math.nan, R2_vs_zero=math.nan)
        notes.append("no scored predictions (all SKIPPED or no OK labels)")
    else:
        error = p - y
        result["MAE"] = float(np.mean(np.abs(error)))
        result["RMSE"] = float(math.sqrt(np.mean(error**2)))
        zero_sse = float(np.sum(y**2))
        result["R2_vs_zero"] = (
            math.nan if zero_sse == 0 else 1.0 - float(np.sum(error**2)) / zero_sse
        )
    if regime:
        result.update(IC=math.nan, IC_dates=0, IC_t_nonoverlap=math.nan, IC_t_dates=0)
        picked = rows.loc[rows["grid_date"].isin(non_overlap)]
        signed = picked.loc[(picked["prediction"] != 0) & (picked["realized"] != 0)]
        result["hit_rate_nonoverlap"] = (
            float((np.sign(signed["prediction"]) == np.sign(signed["realized"])).mean())
            if len(signed)
            else math.nan
        )
        result["hit_dates"] = int(len(signed))
        if n and signed.empty:
            notes.append(
                "hit rate NA: no scored non-zero prediction on a non-overlapping date "
                "(a zero prediction has no sign)"
            )
        return result, notes
    result.update(hit_rate_nonoverlap=math.nan, hit_dates=0)
    per_date: dict[date, float] = {}
    largest = 0
    constant = 0
    for grid_date, group in rows.groupby("grid_date", sort=True):
        largest = max(largest, len(group))
        if len(group) < min_universe:
            continue
        value = _spearman(group["prediction"], group["realized"])
        if math.isnan(value):
            constant += 1
            continue
        per_date[grid_date] = value
    result["IC"] = float(np.mean(list(per_date.values()))) if per_date else math.nan
    result["IC_dates"] = len(per_date)
    chosen = [value for day, value in per_date.items() if day in non_overlap]
    result["IC_t_nonoverlap"] = _t_stat(chosen)
    result["IC_t_dates"] = len(chosen)
    if n and largest < min_universe:
        notes.append(
            f"IC NA: at most {largest} ticker(s) with a scored prediction per date "
            f"< xs.min_universe {min_universe}"
        )
    elif constant and not per_date:
        notes.append("IC NA: prediction or realized value constant across tickers on every date")
    elif per_date and len(chosen) < 2:
        notes.append(f"IC t NA: {len(chosen)} non-overlapping IC date(s) (need 2)")
    return result, notes


def _order(key: tuple[str, str]) -> tuple[int, int, str]:
    module, target = key
    regime_rank = 1 if target == "y_spy" else (2 if target == "y_total" else 0)
    return (regime_rank, 1 if module in BASELINES else 0, module)


def _table(
    title: str,
    scored: pd.DataFrame,
    all_predictions: pd.DataFrame,
    non_overlap: set[date],
    min_universe: int,
) -> ReportTable:
    records: list[dict[str, Any]] = []
    notes: list[str] = []
    keys = sorted(
        {
            (str(m), str(t))
            for m, t in all_predictions[["module", "target_name"]].itertuples(index=False)
        },
        key=_order,
    )
    for module, target in keys:
        subset = scored.loc[(scored["module"] == module) & (scored["target_name"] == target)]
        is_regime = bool(
            all_predictions.loc[
                (all_predictions["module"] == module) & (all_predictions["target_name"] == target),
                "ticker",
            ]
            .isna()
            .all()
        )
        metrics, row_notes = _metrics(subset, non_overlap, min_universe, is_regime)
        records.append({"module": module, "target": target, **metrics})
        notes.extend(f"{module}/{target}: {note}" for note in row_notes)
    columns = [
        "module",
        "target",
        "n",
        "MAE",
        "RMSE",
        "R2_vs_zero",
        "IC",
        "IC_dates",
        "IC_t_nonoverlap",
        "IC_t_dates",
        "hit_rate_nonoverlap",
        "hit_dates",
    ]
    return ReportTable(title, pd.DataFrame.from_records(records, columns=columns), notes)


def build_module_report(
    predictions: pd.DataFrame,
    dataset: pd.DataFrame,
    phase: str,
    horizon_weeks: int,
    min_universe: int,
    expected_build_id: str | None = None,
) -> ModuleReport:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {', '.join(PHASES)}")
    warnings = [
        f"WARNING: {horizon_weeks}-week labels overlap; adjacent weekly rows share "
        f"{horizon_weeks - 1} of {horizon_weeks} weeks, so they are nearly duplicate samples. "
        f"Only the t-statistic and hit rate use non-overlapping dates."
    ]
    builds = sorted({str(value) for value in predictions["dataset_build_id"].dropna()})
    if expected_build_id is not None and builds and builds != [expected_build_id]:
        warnings.append(
            f"WARNING: predictions come from dataset build(s) {builds}, latest dataset is "
            f"{expected_build_id}; rerun `train modules --all`."
        )
    frame = realized_frame(predictions, dataset)
    predictions = predictions.assign(
        grid_date=predictions["grid_date"].map(lambda value: pd.Timestamp(value).date())
    )
    dataset_dates = prepare_frame(dataset)[["grid_date", "phase"]].drop_duplicates()
    if phase != "all":
        dataset_dates = dataset_dates.loc[dataset_dates["phase"] == phase]
        frame = frame.loc[frame["phase"] == phase]
    phase_dates = sorted(dataset_dates["grid_date"])
    non_overlap = phase_dates[::horizon_weeks] if horizon_weeks > 0 else phase_dates
    scored = frame.loc[
        (frame["status"] == STATUS_OK)
        & (frame["label_status"] == OK)
        & frame["realized"].notna()
        & frame["prediction"].notna()
    ]
    tables = [_table(f"{phase} phase", scored, predictions, set(non_overlap), min_universe)]
    split_after: date | None = None
    if len(phase_dates) >= 2:
        half = math.ceil(len(phase_dates) / 2)
        split_after = phase_dates[half - 1]
        first = set(phase_dates[:half])
        for title, part in (
            (f"first half ({phase_dates[0]}..{split_after})", first),
            (f"second half ({phase_dates[half]}..{phase_dates[-1]})", set(phase_dates[half:])),
        ):
            tables.append(
                _table(
                    title,
                    scored.loc[scored["grid_date"].isin(part)],
                    predictions,
                    set(non_overlap) & part,
                    min_universe,
                )
            )
    return ModuleReport(
        phase=phase,
        horizon_weeks=horizon_weeks,
        min_universe=min_universe,
        phase_dates=phase_dates,
        non_overlap_dates=non_overlap,
        split_after=split_after,
        tables=tables,
        warnings=warnings,
    )


def format_table(table: pd.DataFrame) -> str:
    def fmt(value: Any) -> str:
        if isinstance(value, float):
            return "NA" if math.isnan(value) else f"{value:.4f}"
        return str(value)

    return table.map(fmt).to_string(index=False)


__all__ = [
    "EARLY_WINDOW",
    "EVAL_PHASES",
    "PHASES",
    "ModuleReport",
    "ReportTable",
    "build_module_report",
    "evaluation_frame",
    "format_table",
]
