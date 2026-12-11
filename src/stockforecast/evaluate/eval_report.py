"""Out-of-sample evaluation report (``report eval``, Prompt 14).

Does the combined forecast beat the baselines, which modules contribute, and
are the uncertainty intervals calibrated? Works on in-memory frames only
(dataset, module_predictions, combined_predictions and optional realized raw
prices); it never opens the store and never changes predictors or weights.

Scored rows: window phase, label_status OK, combined status OK or PRIOR. Every
standard error is Newey-West HAC with lag horizon_weeks - 1 on a per-date
series; every CI is a moving-block bootstrap over the scored grid dates with
block length horizon_weeks (``evaluate.stats``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.evaluate import intervals as iv
from stockforecast.evaluate.stats import (
    BlockBootstrap,
    diebold_mariano,
    hac_t_stat,
    percentile_ci,
    placebo_p_value,
    spearman,
)
from stockforecast.train.combine import MARKET_MODULES, STOCK_MODULES, run_combine
from stockforecast.train.model_config import ModelConfig
from stockforecast.train.target import OK
from stockforecast.train.walk_forward import (
    BASELINE_MARKET_MEAN,
    BASELINE_TICKER_MEAN,
    BASELINE_ZERO,
    BASELINES,
    STATUS_OK,
    prepare_frame,
)

COMBINED = "combined"
SCORED_STATUSES = ("OK", "PRIOR")
DATE_KEY = "(date)"  # ticker key of date-level (y_spy) rows
TARGETS = ("y_total", "y_excess", "y_spy")
HAT_COLUMN = {"y_total": "y_total_hat", "y_excess": "y_excess_hat", "y_spy": "y_spy_hat"}


@dataclass
class EvalReport:
    banner: str | None
    warnings: list[str]
    verdict: list[str]
    sections: list[tuple[str, list[str]]]
    tables: dict[str, pd.DataFrame]
    interval_rule: dict[str, Any]
    summary: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers


def _dates(series: pd.Series) -> pd.Series:
    return series.map(lambda value: pd.Timestamp(value).date())


def _fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return "YES" if value else "NO"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "NA"
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def markdown_table(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return ["(no rows)"]
    columns = list(table.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in table.itertuples(index=False):
        cells = [_fmt(value).replace("|", "/") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def text_table(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return ["(no rows)"]
    return table.map(_fmt).to_string(index=False).splitlines()


class DateAxis:
    """The scored grid dates in order, and per-date sums on that axis."""

    def __init__(self, dates: list[date], block: int, resamples: int, seed: int) -> None:
        self.dates = dates
        self.position = {day: i for i, day in enumerate(dates)}
        self.boot = BlockBootstrap(len(dates), block, resamples, seed)

    def sums(self, frame: pd.DataFrame, column: str) -> np.ndarray:
        out = np.zeros(len(self.dates))
        if frame.empty:
            return out
        grouped = frame.groupby("grid_date")[column].sum()
        for day, value in grouped.items():
            out[self.position[day]] = float(value)
        return out

    def counts(self, frame: pd.DataFrame) -> np.ndarray:
        return self.sums(frame.assign(_one=1.0), "_one")


# --------------------------------------------------------------------------- scored rows


def scored_rows(combined: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Combined rows on window, label-OK dataset rows with status OK or PRIOR."""
    prepared = prepare_frame(dataset)
    frame = combined.assign(grid_date=_dates(combined["grid_date"]))
    meta = prepared[
        [
            "ticker",
            "grid_date",
            "phase",
            "sector",
            "label_status",
            "label_available_time",
            "target_days",
            "y_total",
            "y_excess",
            "y_spy",
        ]
    ]
    merged = frame.drop(columns=[c for c in ("phase",) if c in frame]).merge(
        meta, on=["ticker", "grid_date"], how="left"
    )
    mask = (
        (merged["phase"] == "window")
        & (merged["label_status"] == OK)
        & merged["status"].isin(SCORED_STATUSES)
    )
    return merged.loc[mask].sort_values(["grid_date", "ticker"]).reset_index(drop=True)


def universe_banner(rows: pd.DataFrame, min_universe: int) -> tuple[str | None, str]:
    """Banner when fewer than min_universe tickers are scored on most dates."""
    if rows.empty:
        return (
            "UNIVERSE TOO SMALL (0 tickers): cross-sectional results are not interpretable",
            "no scored rows",
        )
    per_date = rows.groupby("grid_date")["ticker"].nunique()
    typical = int(per_date.median())
    share = float((per_date >= min_universe).mean())
    detail = (
        f"scored tickers per date: median {typical}, max {int(per_date.max())}; "
        f"{share:.0%} of {len(per_date)} dates have >= xs.min_universe {min_universe}; "
        f"distinct scored tickers {rows['ticker'].nunique()}"
    )
    if share <= 0.5:
        return (
            f"UNIVERSE TOO SMALL ({typical} tickers): cross-sectional results are not "
            "interpretable",
            detail,
        )
    return None, detail


def forecasts(
    rows: pd.DataFrame, module_predictions: pd.DataFrame, target: str
) -> pd.DataFrame:
    """Long frame (ticker, grid_date, model, prediction, realized) on the scored rows."""
    preds = module_predictions.assign(grid_date=_dates(module_predictions["grid_date"]))
    preds = preds.loc[preds["target_name"] == target]
    models = sorted(set(preds["module"]))
    ok = preds.loc[(preds["status"] == STATUS_OK) & preds["prediction"].notna()]
    if target == "y_spy":
        keys = rows.groupby("grid_date", sort=True).agg(
            realized=("y_spy", "first"), combined=("y_spy_hat", "first")
        )
        keys = keys.reset_index().assign(ticker=DATE_KEY)
        ok = ok.loc[ok["ticker"].isna()].assign(ticker=DATE_KEY)
    else:
        keys = rows[["ticker", "grid_date", target, HAT_COLUMN[target]]].rename(
            columns={target: "realized", HAT_COLUMN[target]: "combined"}
        )
        ok = ok.loc[ok["ticker"].notna()]
    parts = [
        keys.assign(model=COMBINED, prediction=keys["combined"])[
            ["ticker", "grid_date", "model", "prediction", "realized"]
        ]
    ]
    base = keys[["ticker", "grid_date", "realized"]]
    for model in models:
        chosen = ok.loc[ok["module"] == model, ["ticker", "grid_date", "prediction"]]
        merged = base.merge(chosen, on=["ticker", "grid_date"], how="left")
        parts.append(merged.assign(model=model)[["ticker", "grid_date", "model", "prediction",
                                                 "realized"]])
    frame = pd.concat(parts, ignore_index=True)
    frame["prediction"] = frame["prediction"].astype("float64")
    frame["realized"] = frame["realized"].astype("float64")
    return frame


def _model_order(model: str) -> tuple[int, str]:
    if model == COMBINED:
        return (0, model)
    return (2 if model in BASELINES else 1, model)


# --------------------------------------------------------------------------- section 1


def accuracy_tables(
    long: dict[str, pd.DataFrame], axis: DateAxis, lag: int, level: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Per target and model: MAE/RMSE/R2 (CI); comparisons vs zero and the best baseline."""
    accuracy: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    best_of: dict[str, str] = {}
    for target, frame in long.items():
        scored = frame.loc[frame["prediction"].notna() & frame["realized"].notna()].copy()
        scored["se"] = (scored["prediction"] - scored["realized"]) ** 2
        scored["ae"] = (scored["prediction"] - scored["realized"]).abs()
        scored["y2"] = scored["realized"] ** 2
        models = sorted(set(frame["model"]), key=_model_order)
        for model in models:
            rows = scored.loc[scored["model"] == model]
            record: dict[str, Any] = {"target": target, "model": model, "n": len(rows),
                                      "n_dates": rows["grid_date"].nunique()}
            if rows.empty:
                record.update(MAE=math.nan, RMSE=math.nan, R2_vs_zero=math.nan,
                              R2_ci_low=math.nan, R2_ci_high=math.nan,
                              note="no scored predictions on the scored rows")
            else:
                sse, sst = float(rows["se"].sum()), float(rows["y2"].sum())
                boot = 1.0 - axis.boot.ratio(axis.sums(rows, "se"), axis.sums(rows, "y2"))
                low, high = percentile_ci(boot, level)
                record.update(
                    MAE=float(rows["ae"].mean()),
                    RMSE=math.sqrt(sse / len(rows)),
                    R2_vs_zero=1.0 - sse / sst if sst > 0 else math.nan,
                    R2_ci_low=low,
                    R2_ci_high=high,
                    note="",
                )
            accuracy.append(record)
        baselines = [m for m in models if m in BASELINES]
        best = _best_baseline(scored, baselines)
        if best is not None:
            best_of[target] = best
        for model in models:
            if model == BASELINE_ZERO:
                continue
            for kind, baseline in (("zero", BASELINE_ZERO), ("best", best)):
                if baseline is None or baseline == model or baseline not in models:
                    continue
                if kind == "best" and baseline == BASELINE_ZERO:
                    continue  # identical to the zero comparison
                comparisons.append(
                    _compare(scored, target, model, baseline, kind, axis, lag, level)
                )
    return pd.DataFrame.from_records(accuracy), pd.DataFrame.from_records(comparisons), best_of


def _best_baseline(scored: pd.DataFrame, baselines: list[str]) -> str | None:
    """Lowest MSE among baselines, on the rows where every baseline is present."""
    if not baselines:
        return None
    wide = scored.loc[scored["model"].isin(baselines)].pivot_table(
        index=["ticker", "grid_date"], columns="model", values="se"
    )
    present = [b for b in baselines if b in wide.columns]
    if not present:
        return None
    common = wide[present].dropna()
    table = common if len(common) else wide[present]
    return str(table.mean().idxmin())


def _compare(
    scored: pd.DataFrame,
    target: str,
    model: str,
    baseline: str,
    kind: str,
    axis: DateAxis,
    lag: int,
    level: float,
) -> dict[str, Any]:
    keys = ["ticker", "grid_date"]
    a = scored.loc[scored["model"] == model, [*keys, "se", "y2"]]
    b = scored.loc[scored["model"] == baseline, [*keys, "se"]]
    both = a.merge(b, on=keys, suffixes=("_m", "_b"))
    record: dict[str, Any] = {
        "target": target,
        "model": model,
        "baseline": baseline,
        "kind": kind,
        "n": len(both),
        "n_dates": both["grid_date"].nunique(),
    }
    if both.empty or float(both["y2"].sum()) == 0:
        record.update(R2_diff=math.nan, ci_low=math.nan, ci_high=math.nan, DM_stat=math.nan,
                      DM_p=math.nan, beats=False, note="no common scored rows")
        return record
    sst = float(both["y2"].sum())
    diff = (float(both["se_b"].sum()) - float(both["se_m"].sum())) / sst
    gain = axis.sums(both.assign(g=both["se_b"] - both["se_m"]), "g")
    boot = axis.boot.ratio(gain, axis.sums(both, "y2"))
    low, high = percentile_ci(boot, level)
    per_date = both.groupby("grid_date")[["se_m", "se_b"]].mean().sort_index()
    test = diebold_mariano(per_date["se_m"].to_numpy(), per_date["se_b"].to_numpy(), lag)
    record.update(
        R2_diff=diff,
        ci_low=low,
        ci_high=high,
        DM_stat=test.statistic,
        DM_p=test.p_value,
        beats=bool(not math.isnan(low) and low > 0),
        note="" if both["grid_date"].nunique() > lag else
        f"only {both['grid_date'].nunique()} dates for HAC lag {lag}",
    )
    return record


def price_space(rows: pd.DataFrame, raw_prices: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """MAPE and median APE of price_hat (and the no-change price) vs realized raw average."""
    columns = ["model", "n", "MAPE", "median_APE", "note"]
    if raw_prices is None or raw_prices.empty:
        return (
            pd.DataFrame([{"model": COMBINED, "n": 0, "MAPE": math.nan, "median_APE": math.nan,
                           "note": "no realized raw prices supplied"}], columns=columns),
            "no realized raw prices supplied",
        )
    prices = raw_prices.assign(grid_date=_dates(raw_prices["grid_date"]))
    merged = rows.merge(prices, on=["ticker", "grid_date"], how="left")
    missing = int(merged["realized_avg_raw_close"].isna().sum())
    records = []
    for model, column in ((COMBINED, "price_hat"), ("baseline_zero (base_close)", "base_close")):
        usable = merged.loc[merged[column].notna() & merged["realized_avg_raw_close"].notna()]
        ape = (usable[column] - usable["realized_avg_raw_close"]).abs() / usable[
            "realized_avg_raw_close"
        ]
        records.append(
            {
                "model": model,
                "n": len(usable),
                "MAPE": float(ape.mean()) if len(ape) else math.nan,
                "median_APE": float(ape.median()) if len(ape) else math.nan,
                "note": "" if len(ape) else "no row with both prices",
            }
        )
    reasons = merged.loc[merged["realized_avg_raw_close"].isna(), "raw_reason"].dropna()
    note = (
        f"{missing} scored row(s) without a realized raw average"
        + (f" (e.g. {reasons.iloc[0]})" if len(reasons) else "")
        if missing
        else "every scored row has a realized raw average"
    )
    return pd.DataFrame.from_records(records, columns=columns), note


# --------------------------------------------------------------------------- section 2


def ic_series(frame: pd.DataFrame, min_universe: int) -> tuple[dict[date, float], str | None]:
    """Per-date Spearman IC on dates with >= min_universe scored tickers."""
    scored = frame.loc[frame["prediction"].notna() & frame["realized"].notna()]
    values: dict[date, float] = {}
    if scored.empty:
        return values, "no scored predictions"
    largest = int(scored.groupby("grid_date").size().max())
    for day, group in scored.groupby("grid_date", sort=True):
        if len(group) < min_universe:
            continue
        value = spearman(group["prediction"].to_numpy(), group["realized"].to_numpy())
        if not math.isnan(value):
            values[day] = value
    if values:
        return values, None
    if largest < min_universe:
        return values, (
            f"at most {largest} ticker(s) with a scored prediction per date < xs.min_universe "
            f"{min_universe}"
        )
    return values, "prediction or realized value constant across tickers on every date"


def ic_table(
    excess: pd.DataFrame, axis: DateAxis, min_universe: int, lag: int, level: float
) -> tuple[pd.DataFrame, dict[str, dict[date, float]]]:
    records = []
    series: dict[str, dict[date, float]] = {}
    for model in sorted(set(excess["model"]), key=_model_order):
        values, reason = ic_series(excess.loc[excess["model"] == model], min_universe)
        series[model] = values
        x = np.array([values[d] for d in sorted(values)])
        record: dict[str, Any] = {"model": model, "IC_dates": len(x)}
        if len(x) == 0:
            record.update(IC_mean=math.nan, IC_std=math.nan, IC_IR=math.nan, HAC_t=math.nan,
                          ci_low=math.nan, ci_high=math.nan, note=f"NA: {reason}")
        else:
            frame = pd.DataFrame({"grid_date": sorted(values), "ic": x, "one": 1.0})
            boot = axis.boot.ratio(axis.sums(frame, "ic"), axis.sums(frame, "one"))
            low, high = percentile_ci(boot, level)
            std = float(np.std(x, ddof=1)) if len(x) > 1 else math.nan
            record.update(
                IC_mean=float(x.mean()),
                IC_std=std,
                IC_IR=float(x.mean()) / std if std and not math.isnan(std) else math.nan,
                HAC_t=hac_t_stat(x, lag),
                ci_low=low,
                ci_high=high,
                note="",
            )
        records.append(record)
    return pd.DataFrame.from_records(records), series


def quintile_table(
    frame: pd.DataFrame, min_universe: int, lag: int
) -> tuple[pd.DataFrame, str]:
    """Mean realized y_excess per prediction quintile; top-minus-bottom spread (HAC t)."""
    scored = frame.loc[frame["prediction"].notna() & frame["realized"].notna()]
    needed = max(min_universe, 5)
    per_date: list[dict[str, Any]] = []
    for day, group in scored.groupby("grid_date", sort=True):
        if len(group) < needed:
            continue
        ranks = group["prediction"].rank(method="first").to_numpy()
        quintile = np.ceil(ranks / len(group) * 5).astype(int)
        means = {q: float(group["realized"].to_numpy()[quintile == q].mean()) for q in range(1, 6)}
        per_date.append({"grid_date": day, **{f"Q{q}": v for q, v in means.items()}})
    columns = ["quintile", "mean_realized_y_excess", "dates"]
    if not per_date:
        largest = int(scored.groupby("grid_date").size().max()) if len(scored) else 0
        reason = (
            f"NA: at most {largest} ticker(s) per date < {needed} "
            "(max of xs.min_universe and 5 quintiles)"
        )
        return pd.DataFrame(columns=columns), reason
    table = pd.DataFrame(per_date)
    records = [
        {"quintile": f"Q{q}", "mean_realized_y_excess": float(table[f"Q{q}"].mean()),
         "dates": len(table)}
        for q in range(1, 6)
    ]
    spread = (table["Q5"] - table["Q1"]).to_numpy()
    records.append(
        {"quintile": "Q5-Q1", "mean_realized_y_excess": float(spread.mean()), "dates": len(table)}
    )
    return pd.DataFrame.from_records(records, columns=columns), (
        f"top-minus-bottom spread HAC t = {_fmt(hac_t_stat(spread, lag), 2)}"
    )


def placebo(
    frame: pd.DataFrame, min_universe: int, permutations: int, seed: int
) -> dict[str, Any]:
    scored = frame.loc[frame["prediction"].notna() & frame["realized"].notna()]
    groups = [
        (g["prediction"].to_numpy(), g["realized"].to_numpy())
        for _, g in scored.groupby("grid_date", sort=True)
        if len(g) >= min_universe
    ]
    observed, p_value, _ = placebo_p_value(groups, permutations, seed)
    return {
        "model": COMBINED,
        "observed_mean_IC": observed,
        "permutations": permutations,
        "p_value": p_value,
        "note": "" if groups else "NA: no date with >= xs.min_universe scored tickers",
    }


# --------------------------------------------------------------------------- section 3


def ablation_variants(config: ModelConfig) -> dict[str, tuple[str, ...]]:
    stock = [m for m in STOCK_MODULES if m in config.module_groups]
    full = (*STOCK_MODULES, *MARKET_MODULES)
    variants: dict[str, tuple[str, ...]] = {}
    for module in stock:
        variants[f"without {module}"] = tuple(m for m in full if m != module)
    regime = config.walk_forward.regime_group
    variants[f"without {regime}"] = tuple(m for m in full if m != regime)
    variants["baselines only"] = (BASELINE_TICKER_MEAN, BASELINE_MARKET_MEAN)
    return variants


def ablation(
    dataset: pd.DataFrame,
    module_predictions: pd.DataFrame,
    config: ModelConfig,
    build_id: str,
    rows: pd.DataFrame,
    axis: DateAxis,
    min_universe: int,
    level: float,
    stored: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Refit the lagged combination without each module (module predictors unchanged)."""
    notes: list[str] = []
    keys = rows[["ticker", "grid_date", "y_total", "y_excess"]]
    full = _scored_variant(run_combine(dataset, module_predictions, config, build_id).predictions,
                           keys)
    if stored is not None:
        check = full.merge(
            stored.assign(grid_date=_dates(stored["grid_date"]))[
                ["ticker", "grid_date", "y_total_hat"]
            ],
            on=["ticker", "grid_date"],
            suffixes=("", "_stored"),
        )
        if len(check):
            gap = float((check["y_total_hat"] - check["y_total_hat_stored"]).abs().max())
            notes.append(
                f"full combination refit on the current dataset vs stored combined_predictions: "
                f"max |y_total_hat difference| = {gap:.2e} over {len(check)} rows"
            )
    records = []
    for name, modules in ablation_variants(config).items():
        variant = _scored_variant(
            run_combine(dataset, module_predictions, config, build_id, modules=modules)
            .predictions,
            keys,
        )
        both = full.merge(variant, on=["ticker", "grid_date"], suffixes=("_full", "_var"))
        record: dict[str, Any] = {"variant": name, "modules": " ".join(modules), "n": len(both)}
        for target in ("y_total", "y_excess"):
            hat = HAT_COLUMN[target]
            frame = both.assign(
                se_f=(both[f"{hat}_full"] - both[f"{target}_full"]) ** 2,
                se_v=(both[f"{hat}_var"] - both[f"{target}_full"]) ** 2,
                one=1.0,
            )
            if frame.empty:
                record.update({f"dRMSE_{target}": math.nan, f"dRMSE_{target}_ci_low": math.nan,
                               f"dRMSE_{target}_ci_high": math.nan})
                continue
            n = axis.sums(frame, "one")
            with np.errstate(divide="ignore", invalid="ignore"):
                boot = np.sqrt(axis.boot.ratio(axis.sums(frame, "se_v"), n)) - np.sqrt(
                    axis.boot.ratio(axis.sums(frame, "se_f"), n)
                )
            low, high = percentile_ci(boot, level)
            record[f"dRMSE_{target}"] = math.sqrt(frame["se_v"].mean()) - math.sqrt(
                frame["se_f"].mean()
            )
            record[f"dRMSE_{target}_ci_low"] = low
            record[f"dRMSE_{target}_ci_high"] = high
        ic_full, reason = ic_series(
            both.rename(columns={"y_excess_hat_full": "prediction", "y_excess_full": "realized"}),
            min_universe,
        )
        ic_var, _ = ic_series(
            both.rename(columns={"y_excess_hat_var": "prediction", "y_excess_full": "realized"}),
            min_universe,
        )
        common = sorted(set(ic_full) & set(ic_var))
        if common:
            diff = pd.DataFrame(
                {"grid_date": common, "d": [ic_var[d] - ic_full[d] for d in common], "one": 1.0}
            )
            low, high = percentile_ci(
                axis.boot.ratio(axis.sums(diff, "d"), axis.sums(diff, "one")), level
            )
            record.update(dIC=float(diff["d"].mean()), dIC_ci_low=low, dIC_ci_high=high,
                          note="")
        else:
            record.update(dIC=math.nan, dIC_ci_low=math.nan, dIC_ci_high=math.nan,
                          note=f"dIC NA: {reason or 'no common IC dates'}")
        worse = [
            t for t in ("y_total", "y_excess")
            if not math.isnan(record.get(f"dRMSE_{t}_ci_low", math.nan))
            and record[f"dRMSE_{t}_ci_low"] > 0
        ]
        record["removal_hurts"] = bool(worse)
        records.append(record)
    if config.combine.disabled_modules:
        notes.append(
            "combine.disabled_modules ("
            + ", ".join(config.combine.disabled_modules)
            + ") have weight 0 in the full refit and in every variant, so 'without' rows of "
            "those modules equal the full refit"
        )
    return pd.DataFrame.from_records(records), notes


def _scored_variant(predictions: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.assign(grid_date=_dates(predictions["grid_date"]))
    frame = frame.loc[frame["status"].isin(SCORED_STATUSES),
                      ["ticker", "grid_date", "y_total_hat", "y_excess_hat"]]
    return keys.merge(frame, on=["ticker", "grid_date"], how="inner")


# --------------------------------------------------------------------------- section 4


def calibration(
    combined: pd.DataFrame,
    dataset: pd.DataFrame,
    rows: pd.DataFrame,
    config: ModelConfig,
    axis: DateAxis,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    cfg = config.evaluate
    prepared = prepare_frame(dataset)
    pool = combined.assign(grid_date=_dates(combined["grid_date"])).merge(
        prepared[["ticker", "grid_date", "phase", "label_status", "label_available_time",
                  "y_total"]],
        on=["ticker", "grid_date"],
        how="left",
    )
    level = cfg.ci_level
    coverage, pits, buckets, per_row = [], [], [], []
    notes: list[str] = []
    for k in sorted({0.0, float(cfg.integrity_k)}):
        result = iv.lagged_intervals(pool, rows, cfg.interval_levels, cfg.min_residuals, k)
        result = result.merge(
            rows[["ticker", "grid_date", "y_total", "y_total_hat", "integrity_score"]],
            on=["ticker", "grid_date"],
        )
        result["bucket"] = result["integrity_score"].map(
            lambda s: iv.integrity_bucket(s, cfg.integrity_high, cfg.integrity_medium)
        )
        result.insert(0, "k", k)
        per_row.append(result)
        ok = result.loc[result["status"] == iv.STATUS_OK]
        no = result.loc[result["status"] != iv.STATUS_OK]
        if len(no):
            short = no.loc[no["n_residuals"] < cfg.min_residuals]
            notes.append(
                f"k={k:g}: {len(no)} of {len(result)} scored rows NO_INTERVAL; "
                + (
                    f"{len(short)} have fewer than min_residuals {cfg.min_residuals} lagged "
                    f"residuals (at most {int(result['n_residuals'].max())} on "
                    f"{result.loc[result['n_residuals'].idxmax(), 'grid_date']})"
                    if len(short)
                    else ""
                )
                + (
                    f"; {len(no) - len(short)} lack weight_coverage or integrity_score"
                    if len(no) > len(short)
                    else ""
                )
            )
        for lv in cfg.interval_levels:
            tag = iv._tag(lv)
            record: dict[str, Any] = {"k": k, "level": lv, "n": len(ok), "nominal": lv}
            if ok.empty:
                record.update(coverage=math.nan, ci_low=math.nan, ci_high=math.nan,
                              mean_width=math.nan, calibrated=False,
                              note="NA: no row with an interval")
            else:
                hits = ok.assign(h=ok[f"hit_{tag}"].astype(float), one=1.0)
                low, high = percentile_ci(
                    axis.boot.ratio(axis.sums(hits, "h"), axis.sums(hits, "one")), level
                )
                record.update(
                    coverage=float(hits["h"].mean()),
                    ci_low=low,
                    ci_high=high,
                    mean_width=float(ok[f"width_{tag}"].mean()),
                    calibrated=bool(low <= lv <= high),
                    note="",
                )
            coverage.append(record)
            for bucket in iv.BUCKETS:
                part = ok.loc[ok["bucket"] == bucket]
                buckets.append(
                    {
                        "k": k,
                        "bucket": bucket,
                        "level": lv,
                        "n": len(part),
                        "coverage": float(part[f"hit_{tag}"].mean()) if len(part) else math.nan,
                        "mean_width": float(part[f"width_{tag}"].mean())
                        if len(part)
                        else math.nan,
                    }
                )
        counts = iv.pit_histogram(ok["pit"].to_numpy(), cfg.pit_bins) if len(ok) else [
            0
        ] * cfg.pit_bins
        for i, count in enumerate(counts):
            pits.append(
                {"k": k, "bin": f"[{i / cfg.pit_bins:.1f},{(i + 1) / cfg.pit_bins:.1f})",
                 "count": count}
            )
    tables = {
        "calibration_coverage": pd.DataFrame.from_records(coverage),
        "calibration_pit": pd.DataFrame.from_records(pits),
        "calibration_by_integrity": pd.DataFrame.from_records(buckets),
        "interval_rows": pd.concat(per_row, ignore_index=True),
    }
    return tables, notes


# --------------------------------------------------------------------------- section 5


def breakdowns(
    rows: pd.DataFrame,
    dataset: pd.DataFrame,
    config: ModelConfig,
    min_universe: int,
) -> pd.DataFrame:
    cfg = config.evaluate
    prepared = prepare_frame(dataset)
    window = sorted(set(prepared.loc[prepared["phase"] == "window", "grid_date"]))
    half = math.ceil(len(window) / 2)
    first = set(window[:half])
    frame = rows.assign(
        half=rows["grid_date"].map(
            lambda d: f"first ({window[0]}..{window[half - 1]})"
            if d in first
            else f"second ({window[half]}..{window[-1]})"
        )
        if len(window) >= 2
        else "all",
        market_state=np.where(rows["y_spy"] > 0, "SPY up", "SPY down"),
        integrity_bucket=rows["integrity_score"].map(
            lambda s: iv.integrity_bucket(s, cfg.integrity_high, cfg.integrity_medium) or "NULL"
        ),
    )
    records = []
    for dimension in ("ticker", "sector", "half", "market_state", "integrity_bucket"):
        for value, group in frame.groupby(dimension, sort=True, dropna=False):
            for target in ("y_total", "y_excess"):
                error = group[HAT_COLUMN[target]] - group[target]
                sst = float((group[target] ** 2).sum())
                record = {
                    "dimension": dimension,
                    "group": "NULL" if pd.isna(value) else str(value),
                    "target": target,
                    "n": len(group),
                    "RMSE": math.sqrt(float((error**2).mean())) if len(group) else math.nan,
                    "R2_vs_zero": 1.0 - float((error**2).sum()) / sst if sst > 0 else math.nan,
                    "IC": math.nan,
                    "IC_dates": 0,
                    "note": "",
                }
                if target == "y_excess":
                    values, reason = ic_series(
                        group.rename(columns={"y_excess_hat": "prediction",
                                              "y_excess": "realized"}),
                        min_universe,
                    )
                    if values:
                        record["IC"] = float(np.mean(list(values.values())))
                        record["IC_dates"] = len(values)
                    elif dimension not in ("ticker",):
                        record["note"] = f"IC NA: {reason}"
                    else:
                        record["note"] = "IC NA: one ticker"
                records.append(record)
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- report


def build_eval_report(
    dataset: pd.DataFrame,
    module_predictions: pd.DataFrame,
    combined: pd.DataFrame,
    config: ModelConfig,
    horizon_weeks: int,
    min_universe: int,
    build_id: str,
    raw_prices: pd.DataFrame | None = None,
    run_ablation: bool = True,
) -> EvalReport:
    cfg = config.evaluate
    lag = max(horizon_weeks - 1, 0)
    level = cfg.ci_level
    pct = f"{level:.0%}"
    rows = scored_rows(combined, dataset)
    banner, universe_detail = universe_banner(rows, min_universe)
    dates = sorted(set(rows["grid_date"]))
    axis = DateAxis(dates, horizon_weeks, cfg.bootstrap_resamples, cfg.bootstrap_seed)
    warnings: list[str] = []
    builds = sorted({str(v) for v in combined["dataset_build_id"].dropna()}) + sorted(
        {str(v) for v in module_predictions["dataset_build_id"].dropna()}
    )
    stale = sorted(set(builds) - {build_id})
    if stale:
        warnings.append(
            f"WARNING: stored predictions come from dataset build(s) {stale}; the realized "
            f"targets come from the latest dataset {build_id}."
        )
    tables: dict[str, pd.DataFrame] = {}
    sections: list[tuple[str, list[str]]] = []
    span = f"{dates[0]}..{dates[-1]}" if dates else "none"
    scope = [
        f"Scored rows: window phase, label_status OK, combined status OK or PRIOR: {len(rows)} "
        f"rows on {len(dates)} grid dates ({span}); {universe_detail}.",
        f"Overlap: {horizon_weeks}-week labels on a weekly grid. Standard errors: Newey-West HAC "
        f"lag {lag} on per-date series; CIs: {pct} moving-block bootstrap over grid dates, block "
        f"{axis.boot.block}, {cfg.bootstrap_resamples} resamples, seed {cfg.bootstrap_seed}.",
    ]
    sections.append(("Scope", scope))

    # 1. accuracy
    long = {target: forecasts(rows, module_predictions, target) for target in TARGETS}
    accuracy, comparisons, best = accuracy_tables(long, axis, lag, level)
    prices, price_note = price_space(rows, raw_prices)
    tables.update(accuracy=accuracy, comparisons=comparisons, price_space=prices)
    lines = ["R2_vs_zero = 1 - SSE/sum(y^2) on each model's own scored rows; CI over dates.", ""]
    lines += markdown_table(accuracy)
    lines += ["", f"Comparisons on common rows. R2_diff = (SSE_baseline - SSE_model)/sum(y^2); "
              f"DM = Diebold-Mariano on the per-date mean squared-error differential (HAC lag "
              f"{lag}, t with n_dates-1 df; negative = model better). beats = YES only if the "
              f"{pct} CI of R2_diff lies above 0. Best baseline per target: "
              + ", ".join(f"{t} {b}" for t, b in best.items()) + ".", ""]
    lines += markdown_table(comparisons)
    for record in comparisons.loc[comparisons["model"] == COMBINED].itertuples(index=False) \
            if not comparisons.empty else []:
        lines.append(f"- {record.target}: beats {record.baseline}: {_fmt(record.beats)}")
    lines += ["", "Price space (price_hat = base_close x exp(y_total_hat) vs the realized "
              "target-week average raw close):", ""]
    lines += markdown_table(prices)
    lines.append(f"- {price_note}")
    sections.append(("1. Accuracy versus baselines", lines))

    # 2. cross-sectional skill
    ic, ic_by_model = ic_table(long["y_excess"], axis, min_universe, lag, level)
    combined_excess = long["y_excess"].loc[long["y_excess"]["model"] == COMBINED]
    quintiles, quintile_note = quintile_table(combined_excess, min_universe, lag)
    placebo_row = placebo(combined_excess, min_universe, cfg.placebo_permutations,
                          cfg.placebo_seed)
    placebo_table = pd.DataFrame([placebo_row])
    tables.update(ic=ic, quintiles=quintiles, placebo=placebo_table)
    lines = [f"Per-date Spearman IC of y_excess predictions on dates with >= xs.min_universe "
             f"{min_universe} scored tickers.", ""]
    lines += markdown_table(ic)
    lines += ["", "Quintiles of the combined y_excess_hat (mean realized y_excess per quintile, "
              "averaged over dates):", ""]
    lines += markdown_table(quintiles) + [f"- {quintile_note}"]
    lines += ["", f"Placebo: {cfg.placebo_permutations} within-date permutations of realized "
              "y_excess; one-sided p = P(placebo mean IC >= observed).", ""]
    lines += markdown_table(placebo_table)
    sections.append(("2. Cross-sectional skill (y_excess)", lines))

    # 3. ablation
    if run_ablation and not rows.empty:
        ablation_table, ablation_notes = ablation(
            dataset, module_predictions, config, build_id, rows, axis, min_universe, level,
            stored=combined,
        )
    else:
        ablation_table, ablation_notes = pd.DataFrame(), ["ablation not run"]
    tables["ablation"] = ablation_table
    lines = [
        "Lagged combination refit walk-forward (same schedule and rules) with a module subset; "
        "module predictors are not retrained. Deltas are variant minus full refit on the rows "
        f"both score; positive dRMSE = worse without the module; {pct} block-bootstrap CIs.",
        "",
    ]
    lines += markdown_table(ablation_table) + [f"- {note}" for note in ablation_notes]
    sections.append(("3. Ablation", lines))

    # 4. intervals
    calibration_tables, calibration_notes = calibration(combined, dataset, rows, config, axis)
    tables.update(calibration_tables)
    rule = iv.rule_info(cfg.interval_levels, cfg.min_residuals, cfg.integrity_k)
    lines = [
        f"Method {rule['method']}: pool = {rule['pool']}; min_residuals {cfg.min_residuals}; "
        f"offsets x s = 1 + k(1 - weight_coverage x integrity_score), k = 0 and k = "
        f"{cfg.integrity_k:g}. residuals.json is not used.",
        "",
    ]
    lines += markdown_table(calibration_tables["calibration_coverage"])
    lines += ["", f"PIT histogram ({cfg.pit_bins} bins, counts):", ""]
    pit = calibration_tables["calibration_pit"]
    lines += markdown_table(
        pit.pivot(index="bin", columns="k", values="count").reset_index().rename(
            columns=lambda c: c if c == "bin" else f"k={c:g}"
        )
        if not pit.empty
        else pit
    )
    lines += ["", f"Coverage by integrity bucket (high >= {cfg.integrity_high:g}, medium >= "
              f"{cfg.integrity_medium:g}, else low):", ""]
    lines += markdown_table(calibration_tables["calibration_by_integrity"])
    lines += [f"- {note}" for note in calibration_notes]
    sections.append(("4. Intervals and calibration", lines))

    # 5. breakdowns
    breakdown = breakdowns(rows, dataset, config, min_universe) if not rows.empty else (
        pd.DataFrame()
    )
    tables["breakdowns"] = breakdown
    sections.append(
        ("5. Breakdowns (combined forecast)",
         ["Market state: realized SPY 12-week return of the target period (y_spy) up or down.",
          "", *markdown_table(breakdown)])
    )

    verdict = _verdict(
        banner, rows, dates, comparisons, ic, ablation_table, calibration_tables, cfg, pct
    )
    return EvalReport(
        banner=banner,
        warnings=warnings,
        verdict=verdict,
        sections=sections,
        tables=tables,
        interval_rule=rule,
        summary={
            "scored_rows": len(rows),
            "scored_dates": len(dates),
            "first_date": str(dates[0]) if dates else None,
            "last_date": str(dates[-1]) if dates else None,
            "banner": banner,
            "ci_level": level,
            "skill": skill_summary(accuracy, comparisons),
            "coverage": coverage_summary(calibration_tables["calibration_coverage"], cfg),
            "ic": ic_summary(ic),
        },
    )


def ic_summary(ic: pd.DataFrame) -> dict[str, Any]:
    """Mean cross-sectional IC of the combined y_excess forecast, with its CI."""
    if ic.empty or COMBINED not in set(ic["model"]):
        return {"dates": 0, "mean": None, "ci_low": None, "ci_high": None}
    row = ic.loc[ic["model"] == COMBINED].iloc[0]
    return {
        "dates": int(row["IC_dates"]),
        "mean": _num(row["IC_mean"]),
        "ci_low": _num(row.get("ci_low")),
        "ci_high": _num(row.get("ci_high")),
    }


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def skill_summary(accuracy: pd.DataFrame, comparisons: pd.DataFrame) -> dict[str, Any]:
    """Per target: the combined forecast's R2_vs_zero (with CI) and whether it beats zero."""
    result: dict[str, Any] = {}
    for target in TARGETS:
        entry: dict[str, Any] = {}
        if not accuracy.empty:
            row = accuracy.loc[(accuracy["target"] == target) & (accuracy["model"] == COMBINED)]
            if len(row):
                entry.update(
                    n=int(row["n"].iloc[0]),
                    r2_vs_zero=_num(row["R2_vs_zero"].iloc[0]),
                    r2_ci_low=_num(row["R2_ci_low"].iloc[0]),
                    r2_ci_high=_num(row["R2_ci_high"].iloc[0]),
                )
        if not comparisons.empty:
            row = comparisons.loc[
                (comparisons["target"] == target)
                & (comparisons["model"] == COMBINED)
                & (comparisons["baseline"] == BASELINE_ZERO)
            ]
            if len(row):
                entry.update(
                    beats_zero=bool(row["beats"].iloc[0]),
                    r2_diff_vs_zero=_num(row["R2_diff"].iloc[0]),
                    dm_p=_num(row["DM_p"].iloc[0]),
                )
        if entry:
            result[target] = entry
    return result


def coverage_summary(coverage: pd.DataFrame, cfg: Any) -> dict[str, Any]:
    """Realized coverage per nominal level at the configured k (empty if not assessable)."""
    if coverage.empty:
        return {}
    configured = coverage.loc[coverage["k"] == float(cfg.integrity_k)]
    return {
        f"{float(r.level):g}": {"coverage": _num(r.coverage), "n": int(r.n)}
        for r in configured.itertuples(index=False)
        if int(r.n) > 0
    }


def _verdict(
    banner: str | None,
    rows: pd.DataFrame,
    dates: list[date],
    comparisons: pd.DataFrame,
    ic: pd.DataFrame,
    ablation_table: pd.DataFrame,
    calibration_tables: dict[str, pd.DataFrame],
    cfg: Any,
    pct: str,
) -> list[str]:
    lines = [
        banner or "Universe size: enough tickers per date for cross-sectional statistics.",
        f"Evidence: {len(rows)} scored rows on {len(dates)} grid dates; neighbouring 12-week "
        "labels overlap, so the effective sample is much smaller than the row count.",
    ]
    mine = (
        comparisons.loc[comparisons["model"] == COMBINED]
        if not comparisons.empty
        else comparisons
    )
    for target in TARGETS:
        part = mine.loc[mine["target"] == target] if not mine.empty else mine
        if part.empty:
            lines.append(f"{target}: no baseline comparison possible.")
            continue
        shown = "; ".join(
            f"{r.baseline}: {'YES' if r.beats else 'NO'} (R2 diff {_fmt(r.R2_diff, 3, True)}, "
            f"{pct} CI {_fmt(r.ci_low, 3, True)}..{_fmt(r.ci_high, 3, True)}, DM p "
            f"{_fmt(r.DM_p, 2)})"
            for r in part.itertuples(index=False)
        )
        lines.append(f"{target}: combined beats {shown}.")
    beaten = sorted({f"{r.baseline} ({r.target})" for r in mine.itertuples() if r.beats}) if (
        not mine.empty
    ) else []
    lines.append(
        "Statistically supported wins over a baseline: "
        + (", ".join(beaten) if beaten else f"none (every {pct} CI of the R2 gain includes 0).")
    )
    row = ic.loc[ic["model"] == COMBINED] if not ic.empty else ic
    if row.empty or math.isnan(float(row["IC_mean"].iloc[0])):
        note = row["note"].iloc[0] if not row.empty else "no IC"
        lines.append(f"Cross-sectional IC of the combined forecast: {note}.")
    else:
        r = row.iloc[0]
        lines.append(
            f"Cross-sectional IC of the combined forecast: mean {r['IC_mean']:.3f}, HAC t "
            f"{_fmt(r['HAC_t'], 2)}, {pct} CI {_fmt(r['ci_low'], 3)}..{_fmt(r['ci_high'], 3)}."
        )
    if ablation_table.empty:
        lines.append("Module contributions: ablation not run.")
    else:
        hurts = list(ablation_table.loc[ablation_table["removal_hurts"], "variant"])
        only = ablation_table.loc[ablation_table["variant"] == "baselines only"]
        versus = (
            f" Baselines-only vs full: dRMSE y_total {_fmt(only['dRMSE_y_total'].iloc[0], 4, True)}"
            f" ({pct} CI {_fmt(only['dRMSE_y_total_ci_low'].iloc[0], 4, True)}.."
            f"{_fmt(only['dRMSE_y_total_ci_high'].iloc[0], 4, True)}; negative = full worse)."
            if len(only) and "dRMSE_y_total" in only
            else ""
        )
        lines.append(
            "Modules that contribute inside the combination (removing them raises RMSE with "
            "the CI above 0): "
            + (", ".join(v.replace("without ", "") for v in hurts) if hurts else
               "none shown with statistical support")
            + "." + versus
        )
    coverage = calibration_tables["calibration_coverage"]
    configured = coverage.loc[coverage["k"] == float(cfg.integrity_k)]
    if configured.empty or configured["n"].max() == 0:
        lines.append(
            f"Intervals: not assessable; no scored row had >= {cfg.min_residuals} lagged "
            "residuals (status NO_INTERVAL)."
        )
    else:
        parts = ", ".join(
            f"{r.level:.0%}->{r.coverage:.0%}" for r in configured.itertuples(index=False)
        )
        ok = bool(configured["calibrated"].all())
        lines.append(
            f"Intervals (k={cfg.integrity_k:g}, n={int(configured['n'].max())}): nominal->actual "
            f"{parts}; {'calibrated (every nominal level inside its CI)' if ok else 'NOT calibrated at every level'}."  # noqa: E501
        )
    lines.append(
        "Bottom line: treat these numbers as a pipeline check, not as evidence of skill, until "
        "more tickers and more labeled dates are available."
        if banner or not beaten
        else "Bottom line: see the comparison and ablation tables for where the edge comes from."
    )
    while len(lines) < 10:
        lines.append("")
    return lines[:10]


def render_markdown(report: EvalReport, title: str) -> str:
    lines = [f"# {title}", ""]
    if report.banner:
        lines += [f"**{report.banner}**", ""]
    lines += report.warnings + ([""] if report.warnings else [])
    lines += ["## Verdict", ""]
    lines += [f"{i}. {line}" for i, line in enumerate(report.verdict, 1) if line]
    for heading, body in report.sections:
        lines += ["", f"## {heading}", "", *body]
    lines.append("")
    return "\n".join(lines)


def render_terminal(report: EvalReport) -> list[str]:
    lines: list[str] = []
    if report.banner:
        lines.append(report.banner)
    lines += report.warnings
    lines.append("Verdict:")
    lines += [f"  {i}. {line}" for i, line in enumerate(report.verdict, 1) if line]
    lines.append("")
    lines += report.sections[0][1]
    for name, columns in (
        ("accuracy", ["target", "model", "n", "RMSE", "R2_vs_zero", "R2_ci_low", "R2_ci_high"]),
        ("comparisons", ["target", "model", "baseline", "n", "R2_diff", "ci_low", "ci_high",
                         "DM_stat", "DM_p", "beats"]),
        ("price_space", ["model", "n", "MAPE", "median_APE"]),
        ("ic", ["model", "IC_dates", "IC_mean", "HAC_t", "note"]),
        ("ablation", ["variant", "n", "dRMSE_y_total", "dRMSE_y_excess", "dIC",
                      "removal_hurts"]),
        ("calibration_coverage", ["k", "level", "n", "coverage", "ci_low", "ci_high",
                                  "mean_width", "note"]),
    ):
        table = report.tables.get(name, pd.DataFrame())
        lines.append("")
        lines.append(f"== {name} ==")
        shown = table[[c for c in columns if c in table.columns]] if not table.empty else table
        lines += text_table(shown)
    return lines


def write_tables(report: EvalReport, folder: Any) -> list[str]:
    """One CSV per table; a '# <banner>' first line when the universe banner applies."""
    written = []
    for name, table in report.tables.items():
        path = folder / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            if report.banner:
                handle.write(f"# {report.banner}\n")
            table.to_csv(handle, index=False)
        written.append(path.name)
    return written


__all__ = [
    "COMBINED",
    "EvalReport",
    "ablation",
    "ablation_variants",
    "build_eval_report",
    "forecasts",
    "render_markdown",
    "render_terminal",
    "scored_rows",
    "universe_banner",
    "write_tables",
]
