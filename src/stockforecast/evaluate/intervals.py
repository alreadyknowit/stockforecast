"""Lagged residual-quantile intervals of y_total and their calibration.

Rule (also written to a model's info.json so the predict step can reuse it):

- For grid date T, the residual pool is y_total - y_total_hat over combined
  forecasts (status OK or PRIOR) on window or warmup rows with label_status OK
  and ``label_available_time <= grid_as_of(T)``. Fewer than ``min_residuals``
  residuals: no interval (status NO_INTERVAL).
- The central interval at level c uses the pool's (1-c)/2 and 1-(1-c)/2
  quantiles q_lo, q_hi as offsets around y_total_hat, each multiplied by
  s = 1 + k * (1 - weight_coverage * integrity_score):
  [y_total_hat + s * q_lo, y_total_hat + s * q_hi].
- PIT of a realized y_total = share of pool residuals <= (y_total - y_total_hat) / s.

residuals.json of a model folder is never used here (it is fit on the full window).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from stockforecast.calendar_utils import grid_as_of

METHOD = "lagged_residual_quantiles"
STATUS_OK = "OK"
NO_INTERVAL = "NO_INTERVAL"
BUCKETS = ("high", "medium", "low")
POOL_PHASES = ("window", "warmup", "window_early")


def rule_info(levels: list[float], min_residuals: int, k: float) -> dict[str, Any]:
    """The interval rule as stored in a model's info.json (``intervals``)."""
    return {
        "method": METHOD,
        "residual": "y_total - y_total_hat (log return) of combined forecasts with status OK "
        "or PRIOR",
        "pool": "window or warmup rows with label_status OK and label_available_time <= "
        "grid_as_of(T) for a forecast at grid date T",
        "min_residuals": min_residuals,
        "levels": list(levels),
        "quantiles": "central interval at level c: pool quantiles (1-c)/2 and 1-(1-c)/2 "
        "(numpy linear) as offsets around y_total_hat",
        "integrity_scaling": "offsets multiplied by s = 1 + k * (1 - weight_coverage * "
        "integrity_score); NULL weight_coverage or integrity_score with k > 0 -> NO_INTERVAL",
        "k": k,
    }


def integrity_bucket(score: float, high: float, medium: float) -> str | None:
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return None
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    return "low"


def lagged_intervals(
    pool: pd.DataFrame,
    targets: pd.DataFrame,
    levels: list[float],
    min_residuals: int,
    k: float,
) -> pd.DataFrame:
    """One row per target row: interval bounds, hits, PIT, or NO_INTERVAL with a reason.

    ``pool`` holds candidate residual rows (phase, label_status,
    label_available_time [UTC], y_total, y_total_hat, status); ``targets`` the
    rows to cover (ticker, grid_date, y_total, y_total_hat, weight_coverage,
    integrity_score).
    """
    times, residuals = residual_pool(pool)
    records: list[dict[str, Any]] = []
    cache: dict[Any, np.ndarray] = {}
    for row in targets.itertuples(index=False):
        record: dict[str, Any] = {"ticker": row.ticker, "grid_date": row.grid_date}
        if row.grid_date not in cache:
            cutoff = grid_as_of(row.grid_date).timestamp()
            visible = np.searchsorted(times, cutoff, side="right")
            cache[row.grid_date] = residuals[:visible]
        lagged = cache[row.grid_date]
        record["n_residuals"] = int(len(lagged))
        product = _float(row.weight_coverage) * _float(row.integrity_score)
        scale = 1.0 if k == 0 else 1.0 + k * (1.0 - product)
        record["s"] = scale
        if len(lagged) < min_residuals:
            record.update(
                status=NO_INTERVAL,
                reason=f"{len(lagged)} lagged residuals < min_residuals {min_residuals}",
            )
            records.append(record)
            continue
        if math.isnan(scale):
            record.update(
                status=NO_INTERVAL, reason="weight_coverage or integrity_score is NULL (k > 0)"
            )
            records.append(record)
            continue
        hat, realized = float(row.y_total_hat), float(row.y_total)
        record.update(status=STATUS_OK, reason=None)
        for level in levels:
            low_q, high_q = np.quantile(lagged, [(1 - level) / 2, 1 - (1 - level) / 2])
            lower, upper = hat + scale * low_q, hat + scale * high_q
            tag = _tag(level)
            record[f"lower_{tag}"] = lower
            record[f"upper_{tag}"] = upper
            record[f"width_{tag}"] = upper - lower
            record[f"hit_{tag}"] = bool(lower <= realized <= upper)
        record["pit"] = float(np.mean(lagged <= (realized - hat) / scale))
        records.append(record)
    return pd.DataFrame.from_records(records)


def residual_pool(pool: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Usable pool residuals and their label times (POSIX seconds), sorted by time."""
    usable = pool.loc[
        pool["phase"].isin(POOL_PHASES)
        & (pool["label_status"] == "OK")
        & pool["status"].isin(("OK", "PRIOR"))
        & pool["y_total"].notna()
        & pool["y_total_hat"].notna()
    ]
    # POSIX seconds: comparable regardless of the frame's datetime resolution.
    times = np.array(
        [pd.Timestamp(t).timestamp() for t in pd.to_datetime(usable["label_available_time"],
                                                             utc=True)],
        dtype="float64",
    )
    residuals = (usable["y_total"] - usable["y_total_hat"]).to_numpy(dtype="float64")
    order = np.argsort(times, kind="stable")
    return times[order], residuals[order]


def forecast_interval(
    pool: pd.DataFrame,
    grid_date: Any,
    y_total_hat: float,
    weight_coverage: Any,
    integrity_score: Any,
    levels: list[float],
    min_residuals: int,
    k: float,
) -> dict[str, Any]:
    """The interval rule for one new forecast (no realized value needed).

    Returns status, reason, n_residuals, s and, when OK, lower_/upper_<tag> in log-return
    terms around ``y_total_hat``.
    """
    times, residuals = residual_pool(pool)
    visible = np.searchsorted(times, grid_as_of(grid_date).timestamp(), side="right")
    lagged = residuals[:visible]
    product = _float(weight_coverage) * _float(integrity_score)
    scale = 1.0 if k == 0 else 1.0 + k * (1.0 - product)
    result: dict[str, Any] = {"n_residuals": int(len(lagged)), "s": scale}
    if len(lagged) < min_residuals:
        result.update(
            status=NO_INTERVAL,
            reason=f"{len(lagged)} lagged residuals < min_residuals {min_residuals}",
        )
        return result
    if math.isnan(scale):
        result.update(
            status=NO_INTERVAL, reason="weight_coverage or integrity_score is NULL (k > 0)"
        )
        return result
    result.update(status=STATUS_OK, reason=None)
    for level in levels:
        low_q, high_q = np.quantile(lagged, [(1 - level) / 2, 1 - (1 - level) / 2])
        result[f"lower_{_tag(level)}"] = float(y_total_hat + scale * low_q)
        result[f"upper_{_tag(level)}"] = float(y_total_hat + scale * high_q)
    return result


def level_tag(level: float) -> str:
    return _tag(level)


def _tag(level: float) -> str:
    return f"{round(level * 100):02d}"


def _float(value: Any) -> float:
    try:
        return math.nan if value is None else float(value)
    except (TypeError, ValueError):
        return math.nan


def pit_histogram(pit: np.ndarray, bins: int) -> list[int]:
    """Counts of PIT values in ``bins`` equal bins over [0, 1] (1.0 in the last bin)."""
    values = np.asarray(pit, dtype="float64")
    index = np.minimum((values * bins).astype(int), bins - 1)
    return [int(v) for v in np.bincount(index, minlength=bins)]


__all__ = [
    "BUCKETS",
    "forecast_interval",
    "level_tag",
    "residual_pool",
    "METHOD",
    "NO_INTERVAL",
    "integrity_bucket",
    "lagged_intervals",
    "pit_histogram",
    "rule_info",
]
