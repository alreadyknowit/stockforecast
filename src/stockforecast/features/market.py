"""Global market features (SPY/QQQ) and per-ticker market/sector-relative returns.

Adjusted closes are only used as ratios between two dates visible at as_of.
"""

from __future__ import annotations

import math
import statistics
from datetime import date, timedelta
from typing import Any

import pandas as pd

from stockforecast.features.types import FeatureSpec, FeatureValue


def _series(frame: pd.DataFrame, as_of: date) -> tuple[list[date], list[float]]:
    if frame.empty or "adj_close" not in frame:
        return [], []
    selected = frame.loc[pd.to_datetime(frame["event_time"]).dt.date <= as_of]
    dates: list[date] = []
    closes: list[float] = []
    for day, value in zip(selected["event_time"], selected["adj_close"]):
        if value is None or pd.isna(value):
            continue
        dates.append(pd.Timestamp(day).date())
        closes.append(float(value))
    return dates, closes


def period_return(
    label: str, frame: pd.DataFrame, as_of: date, weeks: int, min_history: int
) -> FeatureValue:
    dates, closes = _series(frame, as_of)
    if not dates:
        return FeatureValue.missing(f"no visible {label} price history")
    if len(dates) < min_history:
        return FeatureValue.missing(
            f"need {min_history} {label} trading days, have {len(dates)}"
        )
    end_date, end_close = dates[-1], closes[-1]
    target = end_date - timedelta(days=7 * weeks)
    index = max((i for i, day in enumerate(dates) if day <= target), default=None)
    if index is None:
        return FeatureValue.missing(f"no visible {label} price on or before {target}")
    if closes[index] <= 0 or end_close <= 0:
        return FeatureValue.missing(f"{label} adjusted close must be positive at both dates")
    return FeatureValue.ok(
        end_close / closes[index] - 1.0,
        symbol=label,
        start_date=dates[index].isoformat(),
        end_date=end_date.isoformat(),
        start_adj_close=closes[index],
        end_adj_close=end_close,
    )


def _difference(name_left: str, left: FeatureValue, name_right: str, right: FeatureValue):
    if left.status != "OK" or left.value is None:
        return FeatureValue.missing(f"{name_left}: {left.reason}")
    if right.status != "OK" or right.value is None:
        return FeatureValue.missing(f"{name_right}: {right.reason}")
    if left.details.get("end_date") != right.details.get("end_date"):
        return FeatureValue.missing(
            f"{name_left} ends {left.details.get('end_date')} but {name_right} ends "
            f"{right.details.get('end_date')}"
        )
    return FeatureValue.ok(
        left.value - right.value, **{name_left: left.details, name_right: right.details}
    )


def compute_market(
    as_of: date,
    spy: pd.DataFrame,
    qqq: pd.DataFrame,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    config = settings["market"]
    trading_days = int(settings["trading_days_per_year"])
    values: dict[str, FeatureValue] = {}
    for name, weeks in config["return_weeks"].items():
        values[name] = period_return("SPY", spy, as_of, int(weeks), registry[name].min_history)

    dates, closes = _series(spy, as_of)
    window = int(config["volatility_days"])
    if len(closes) < window + 1:
        values["spy_vol_21d"] = FeatureValue.missing(
            f"need {window + 1} SPY trading days, have {len(closes)}"
        )
    elif any(value <= 0 for value in closes[-window - 1 :]):
        values["spy_vol_21d"] = FeatureValue.missing("SPY adjusted close must be positive")
    else:
        tail = closes[-window - 1 :]
        returns = [math.log(b / a) for a, b in zip(tail, tail[1:])]
        values["spy_vol_21d"] = FeatureValue.ok(
            statistics.stdev(returns) * math.sqrt(trading_days),
            start_date=dates[-window - 1].isoformat(),
            end_date=dates[-1].isoformat(),
        )

    window = int(config["drawdown_days"])
    if len(closes) < window:
        values["spy_drawdown_252d"] = FeatureValue.missing(
            f"need {window} SPY trading days, have {len(closes)}"
        )
    else:
        peak = max(closes[-window:])
        values["spy_drawdown_252d"] = FeatureValue.ok(
            closes[-1] / peak - 1.0,
            peak_adj_close=peak,
            end_adj_close=closes[-1],
            start_date=dates[-window].isoformat(),
            end_date=dates[-1].isoformat(),
        )

    window = int(config["sma_days"])
    if len(closes) < window:
        values["spy_sma200_ratio"] = FeatureValue.missing(
            f"need {window} SPY trading days, have {len(closes)}"
        )
    else:
        mean = sum(closes[-window:]) / window
        values["spy_sma200_ratio"] = FeatureValue.ok(
            closes[-1] / mean - 1.0, sma=mean, end_date=dates[-1].isoformat()
        )

    qqq_return = period_return("QQQ", qqq, as_of, 12, registry["qqq_minus_spy_ret_12w"].min_history)
    values["qqq_minus_spy_ret_12w"] = _difference(
        "qqq_ret_12w", qqq_return, "spy_ret_12w", values["spy_ret_12w"]
    )

    expected = {name for name, spec in registry.items() if spec.module == "market"}
    if set(values) != expected:
        raise KeyError(f"market feature mismatch: {sorted(set(values) ^ expected)}")
    return values


def compute_technical_rel(
    ticker: str,
    as_of: date,
    prices: pd.DataFrame,
    spy: pd.DataFrame,
    sector_etf: str | None,
    sector: pd.DataFrame,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    config = settings["market"]
    values: dict[str, FeatureValue] = {}

    def ret(label: str, frame: pd.DataFrame, weeks: int, feature: str) -> FeatureValue:
        return period_return(label, frame, as_of, weeks, registry[feature].min_history)

    for name, weeks in config["relative_return_weeks"].items():
        values[name] = _difference(
            f"{ticker}_ret", ret(ticker, prices, int(weeks), name),
            "spy_ret", ret("SPY", spy, int(weeks), name),
        )

    sector_names = ["sector_etf_ret_12w", "sector_etf_minus_spy_ret_12w", *config[
        "sector_return_weeks"
    ]]
    if not sector_etf:
        for name in sector_names:
            values[name] = FeatureValue.missing(f"no sector_etf configured for {ticker}")
    elif sector.empty:
        for name in sector_names:
            values[name] = FeatureValue.missing(
                f"no visible price history for sector ETF {sector_etf}"
            )
    else:
        sector_return = ret(sector_etf, sector, 12, "sector_etf_ret_12w")
        values["sector_etf_ret_12w"] = sector_return
        values["sector_etf_minus_spy_ret_12w"] = _difference(
            "sector_etf_ret", sector_return,
            "spy_ret", ret("SPY", spy, 12, "sector_etf_minus_spy_ret_12w"),
        )
        for name, weeks in config["sector_return_weeks"].items():
            values[name] = _difference(
                f"{ticker}_ret", ret(ticker, prices, int(weeks), name),
                "sector_etf_ret", ret(sector_etf, sector, int(weeks), name),
            )

    expected = {name for name, spec in registry.items() if spec.module == "technical_rel"}
    if set(values) != expected:
        raise KeyError(f"technical_rel feature mismatch: {sorted(set(values) ^ expected)}")
    return values


__all__ = ["compute_market", "compute_technical_rel", "period_return"]
