"""Out-of-sample error of the combined forecast next to every module (``report combined``).

Works on in-memory frames only (module_predictions, combined_predictions,
combine_weights and the modeling dataset); it never opens the store. The
combined forecast is scored with the same rules as ``report modules``: only
non-SKIPPED combined rows (status OK or PRIOR) on label-OK rows are scored.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.evaluate.module_report import ModuleReport, build_module_report, format_table
from stockforecast.train.combine import MARKET_MODULES, PART_EXCESS, PART_SPY, STOCK_MODULES
from stockforecast.train.target import OK
from stockforecast.train.walk_forward import fold_for, prepare_frame

COMBINED_MODULE = "combined"
SCORED_STATUSES = ("OK", "PRIOR")
RESIDUAL_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


@dataclass
class CombinedReport:
    errors: ModuleReport
    weight_history: dict[str, pd.DataFrame]
    prior_reasons: list[str]
    average_weights: pd.DataFrame
    average_note: str
    quality: dict[str, Any]


def _dates(series: pd.Series) -> pd.Series:
    return series.map(lambda value: pd.Timestamp(value).date())


def combined_as_module_rows(
    combined: pd.DataFrame, stock_target: str, regime_target: str
) -> pd.DataFrame:
    """Combined forecasts in module_predictions shape (module = "combined").

    Stock rows: y_excess_hat (target ``stock_target``) and y_total_hat (y_total).
    Date rows: y_spy_hat (target ``regime_target``), one per grid date.
    """
    frame = combined.assign(grid_date=_dates(combined["grid_date"]))
    scored = frame["status"].isin(SCORED_STATUSES)
    parts: list[pd.DataFrame] = []
    for column, target in (("y_excess_hat", stock_target), ("y_total_hat", "y_total")):
        ok = scored & frame[column].notna()
        parts.append(
            pd.DataFrame(
                {
                    "ticker": frame["ticker"],
                    "grid_date": frame["grid_date"],
                    "as_of": frame["as_of"],
                    "module": COMBINED_MODULE,
                    "target_name": target,
                    "prediction": frame[column].where(ok),
                    "status": np.where(ok, "OK", "SKIPPED"),
                    "dataset_build_id": frame["dataset_build_id"],
                }
            )
        )
    date_rows: list[dict[str, Any]] = []
    for grid_date, group in frame.groupby("grid_date", sort=True):
        usable = group.loc[scored.loc[group.index] & group["y_spy_hat"].notna()]
        values = sorted(set(usable["y_spy_hat"]))
        if len(values) > 1 and not np.allclose(values, values[0], rtol=0, atol=1e-12):
            raise ValueError(f"y_spy_hat differs across tickers on {grid_date}: {values}")
        date_rows.append(
            {
                "ticker": None,
                "grid_date": grid_date,
                "as_of": group["as_of"].iloc[0],
                "module": COMBINED_MODULE,
                "target_name": regime_target,
                "prediction": values[0] if values else math.nan,
                "status": "OK" if values else "SKIPPED",
                "dataset_build_id": group["dataset_build_id"].iloc[0],
            }
        )
    parts.append(pd.DataFrame.from_records(date_rows))
    result = pd.concat(parts, ignore_index=True)
    result["prediction"] = result["prediction"].astype("float64")
    return result


def weight_history(
    weights: pd.DataFrame, disabled: tuple[str, ...] | list[str] = ()
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """One line per refit and part: status, rows, dates, label cutoff, weights, w_zero.

    A module in ``disabled`` (combine.disabled_modules) shows its weight as "0 (off)".
    """
    frame = weights.assign(fit_grid_date=_dates(weights["fit_grid_date"]))
    tables: dict[str, pd.DataFrame] = {}
    reasons: list[str] = []
    for part, modules in ((PART_EXCESS, STOCK_MODULES), (PART_SPY, MARKET_MODULES)):
        subset = frame.loc[frame["part"] == part]
        records: list[dict[str, Any]] = []
        for fit_date, group in subset.groupby("fit_grid_date", sort=True):
            first = group.iloc[0]
            by_module = dict(zip(group["module"], group["weight"], strict=True))
            until = first["train_label_until"]
            record: dict[str, Any] = {
                "fit_date": fit_date,
                "status": first["status"],
                "rows": int(first["n_rows"]),
                "dates": int(first["n_dates"]),
                "label_until": "NA" if pd.isna(until) else f"{pd.Timestamp(until):%Y-%m-%d}",
            }
            for module in modules:
                eligible = bool(group.loc[group["module"] == module, "eligible"].iloc[0])
                weight = by_module.get(module, 0.0)
                if module in disabled:
                    record[module] = f"{weight:g} (off)"
                else:
                    record[module] = f"{weight:.3f}" if eligible else "-"
            record["w_zero"] = f"{float(first['w_zero']):.3f}"
            records.append(record)
            if first["status"] != "OK" and isinstance(first["reason"], str):
                reasons.append(f"{part} {fit_date}: {first['reason']}")
        tables[part] = pd.DataFrame.from_records(records)
    return tables, reasons


def average_weights(
    weights: pd.DataFrame, dataset: pd.DataFrame, phase: str
) -> tuple[pd.DataFrame, str]:
    """Average weight in effect over the grid dates of a phase (each date counts once)."""
    frame = weights.assign(fit_grid_date=_dates(weights["fit_grid_date"]))
    prepared = prepare_frame(dataset)[["grid_date", "phase"]].drop_duplicates()
    if phase != "all":
        prepared = prepared.loc[prepared["phase"] == phase]
    days = sorted(prepared["grid_date"])
    schedule = sorted(set(frame["fit_grid_date"]))
    in_effect = [(day, fold_for(schedule, day)) for day in days]
    covered = [fit for _, fit in in_effect if fit is not None]
    records: list[dict[str, Any]] = []
    for part, modules in ((PART_EXCESS, STOCK_MODULES), (PART_SPY, MARKET_MODULES)):
        subset = frame.loc[frame["part"] == part].set_index(["fit_grid_date", "module"])
        record: dict[str, Any] = {"part": part}
        for module in modules:
            values = [float(subset.loc[(fit, module), "weight"]) for fit in covered]
            record[module] = f"{np.mean(values):.3f}" if values else "NA"
        zeros = [
            float(subset.loc[(fit, modules[0]), "w_zero"]) for fit in covered
        ]
        record["w_zero"] = f"{np.mean(zeros):.3f}" if zeros else "NA"
        records.append(record)
    note = (
        f"{len(covered)} of {len(days)} grid dates of the phase have weights in effect"
        + (
            f" (the {len(days) - len(covered)} earlier dates precede the first fit)"
            if len(covered) < len(days)
            else ""
        )
    )
    return pd.DataFrame.from_records(records), note


def quality_summary(combined: pd.DataFrame, dataset: pd.DataFrame, phase: str) -> dict[str, Any]:
    """Row counts by status and mean weight_coverage x integrity_score on the phase rows."""
    frame = _with_phase(combined, dataset)
    if phase != "all":
        frame = frame.loc[frame["phase"] == phase]
    shown = frame.loc[frame["status"].isin(SCORED_STATUSES)]
    product = shown["weight_coverage"] * shown["integrity_score"]
    return {
        "rows": int(len(frame)),
        "by_status": {k: int(v) for k, v in frame["status"].value_counts().sort_index().items()},
        "mean_weight_coverage": _mean(shown["weight_coverage"]),
        "mean_integrity_score": _mean(shown["integrity_score"]),
        "mean_coverage_x_integrity": _mean(product),
    }


def _mean(series: pd.Series) -> float:
    values = series.dropna()
    return float(values.mean()) if len(values) else math.nan


def _with_phase(combined: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_frame(dataset)
    frame = combined.assign(grid_date=_dates(combined["grid_date"]))
    return frame.merge(
        prepared[["ticker", "grid_date", "phase", "label_status", "y_total"]],
        on=["ticker", "grid_date"],
        how="left",
    )


def residual_quantiles(
    combined: pd.DataFrame, dataset: pd.DataFrame, phase: str = "window"
) -> dict[str, Any]:
    """Quantiles of y_total - y_total_hat over scored, label-OK rows of a phase."""
    frame = _with_phase(combined, dataset)
    if phase != "all":
        frame = frame.loc[frame["phase"] == phase]
    scored = frame.loc[
        frame["status"].isin(SCORED_STATUSES)
        & (frame["label_status"] == OK)
        & frame["y_total"].notna()
        & frame["y_total_hat"].notna()
    ]
    residual = (scored["y_total"] - scored["y_total_hat"]).to_numpy(dtype="float64")
    quantiles = {
        f"{q:.2f}": (float(np.quantile(residual, q)) if len(residual) else None)
        for q in RESIDUAL_QUANTILES
    }
    return {
        "definition": "y_total - y_total_hat (log return), out-of-sample combined forecasts",
        "phase": phase,
        "count": int(len(residual)),
        "quantiles": quantiles,
    }


def build_combined_report(
    module_predictions: pd.DataFrame,
    combined: pd.DataFrame,
    weights: pd.DataFrame,
    dataset: pd.DataFrame,
    phase: str,
    horizon_weeks: int,
    min_universe: int,
    stock_target: str,
    regime_target: str,
    expected_build_id: str | None = None,
    disabled: tuple[str, ...] | list[str] = (),
) -> CombinedReport:
    combined_rows = combined_as_module_rows(combined, stock_target, regime_target)
    parts = [combined_rows]
    if not module_predictions.empty:
        parts.append(module_predictions[list(combined_rows.columns)])
    everything = pd.concat(parts, ignore_index=True)
    errors = build_module_report(
        everything, dataset, phase, horizon_weeks, min_universe, expected_build_id
    )
    history, reasons = weight_history(weights, disabled)
    averages, note = average_weights(weights, dataset, phase)
    return CombinedReport(
        errors=errors,
        weight_history=history,
        prior_reasons=reasons,
        average_weights=averages,
        average_note=note,
        quality=quality_summary(combined, dataset, phase),
    )


def _fmt(value: float) -> str:
    return "NA" if value is None or math.isnan(value) else f"{value:.3f}"


def render_combined_report(report: CombinedReport, phase: str) -> list[str]:
    """Plain-text lines of the combined report (CLI output and model card)."""
    errors = report.errors
    lines = list(errors.warnings)
    span = (
        f" ({errors.phase_dates[0]}..{errors.phase_dates[-1]})" if errors.phase_dates else ""
    )
    lines.append(
        f"Phase: {phase}; {len(errors.phase_dates)} grid dates{span}. Scored rows: label OK and "
        "prediction status OK (combined: status OK or PRIOR)."
    )
    lines.append(
        "combined = y_spy_hat + y_excess_hat from the lagged weights; R2_vs_zero = "
        "1 - SSE/SSE(zero); IC = mean per-date Spearman (needs xs.min_universe tickers)."
    )
    for table in errors.tables:
        lines.append("")
        lines.append(f"== {table.title} ==")
        lines.extend(format_table(table.rows).splitlines())
        for note in dict.fromkeys(table.notes):
            lines.append(f"  NA: {note}")
    quality = report.quality
    lines.append("")
    lines.append(
        f"Combined rows in phase: {quality['rows']} "
        + ", ".join(f"{k}={v}" for k, v in quality["by_status"].items())
        + f"; mean weight_coverage {_fmt(quality['mean_weight_coverage'])}, mean "
        f"integrity_score {_fmt(quality['mean_integrity_score'])}, mean "
        f"weight_coverage x integrity_score {_fmt(quality['mean_coverage_x_integrity'])} "
        "(OK/PRIOR rows)"
    )
    for part, table in report.weight_history.items():
        lines.append("")
        lines.append(
            f"== weight history, {part} part (one line per refit; '-' = module not eligible; "
            "'(off)' = combine.disabled_modules) =="
        )
        lines.extend(table.to_string(index=False).splitlines() if not table.empty else ["(none)"])
    if report.prior_reasons:
        lines.append("")
        lines.append("PRIOR fits:")
        kinds: dict[str, list[str]] = {}
        for reason in report.prior_reasons:
            head, _, text = reason.partition(": ")
            # Group reasons that differ only by their counts.
            kinds.setdefault(re.sub(r"^\d+ ", "N ", text), []).append(head)
        for text, heads in kinds.items():
            shown = heads if len(heads) <= 4 else [*heads[:2], "...", heads[-1]]
            lines.append(f"  {len(heads)} x {text}  [{', '.join(shown)}]")
    lines.append("")
    lines.append(f"== average weights over the {phase} phase ({report.average_note}) ==")
    lines.extend(report.average_weights.to_string(index=False, na_rep="").splitlines())
    return lines


__all__ = [
    "COMBINED_MODULE",
    "RESIDUAL_QUANTILES",
    "CombinedReport",
    "average_weights",
    "build_combined_report",
    "combined_as_module_rows",
    "render_combined_report",
    "residual_quantiles",
    "weight_history",
]
