"""Global market features (SPY/QQQ) and per-ticker market/sector-relative returns.

Returns read the total-return index (``asof.returns``) only as ratios between
two dates visible at as_of; the provider's adj_close is not read.
"""

from __future__ import annotations

import math
import statistics
from datetime import date, timedelta
from typing import Any

import pandas as pd

from stockforecast.asof import TotalReturnIndex
from stockforecast.features.types import FeatureSpec, FeatureValue


def _index(label: str, frame: pd.DataFrame, as_of: date) -> TotalReturnIndex:
    if frame.empty or "tr_index" not in frame:
        return TotalReturnIndex(label, [], [])
    selected = frame.loc[pd.to_datetime(frame["event_time"]).dt.date <= as_of]
    return TotalReturnIndex.from_frame(label, selected)


def period_return(
    label: str, frame: pd.DataFrame, as_of: date, weeks: int, min_history: int
) -> FeatureValue:
    index = _index(label, frame, as_of)
    if not len(index):
        return FeatureValue.missing(f"no visible {label} price history")
    if len(index) < min_history:
        return FeatureValue.missing(
            f"need {min_history} {label} trading days, have {len(index)}"
        )
    end_date = index.days[-1]
    target = end_date - timedelta(days=7 * weeks)
    start = index.on_or_before(target)
    if start is None:
        return FeatureValue.missing(f"no visible {label} price on or before {target}")
    ratio = index.ratio(start, end_date)
    if ratio.value is None:
        return FeatureValue.missing(str(ratio.reason))
    return FeatureValue.ok(
        ratio.value - 1.0,
        symbol=label,
        start_date=start.isoformat(),
        end_date=end_date.isoformat(),
        total_return_ratio=ratio.value,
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

    spy_index = _index("SPY", spy, as_of)
    end = spy_index.days[-1] if len(spy_index) else as_of
    window = int(config["volatility_days"])
    returns = spy_index.log_returns(as_of)[-window:]
    if len(returns) < window:
        values["spy_vol_21d"] = FeatureValue.missing(
            f"need {window + 1} SPY trading days, have {len(spy_index)}"
        )
    elif any(value is None for _, value, _ in returns):
        values["spy_vol_21d"] = FeatureValue.missing(
            str(next(reason for _, value, reason in returns if value is None))
        )
    else:
        daily = [float(value) for _, value, _ in returns if value is not None]
        values["spy_vol_21d"] = FeatureValue.ok(
            statistics.stdev(daily) * math.sqrt(trading_days),
            start_date=spy_index.days[-window - 1].isoformat(),
            end_date=end.isoformat(),
        )

    window = int(config["drawdown_days"])
    days, levels, reason = spy_index.last_window(window, end)
    if len(days) < window:
        values["spy_drawdown_252d"] = FeatureValue.missing(
            f"need {window} SPY trading days, have {len(spy_index)}"
        )
    elif reason:
        values["spy_drawdown_252d"] = FeatureValue.missing(reason)
    else:
        peak = max(levels)
        values["spy_drawdown_252d"] = FeatureValue.ok(
            levels[-1] / peak - 1.0,
            start_date=days[0].isoformat(),
            end_date=days[-1].isoformat(),
        )

    window = int(config["sma_days"])
    days, levels, reason = spy_index.last_window(window, end)
    if len(days) < window:
        values["spy_sma200_ratio"] = FeatureValue.missing(
            f"need {window} SPY trading days, have {len(spy_index)}"
        )
    elif reason:
        values["spy_sma200_ratio"] = FeatureValue.missing(reason)
    else:
        mean = sum(levels) / window
        values["spy_sma200_ratio"] = FeatureValue.ok(
            levels[-1] / mean - 1.0, end_date=days[-1].isoformat()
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
