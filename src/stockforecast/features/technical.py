"""Point-in-time technical indicators computed from visible price observations."""

from __future__ import annotations

import math
import statistics
from datetime import date, timedelta
from typing import Any

import pandas as pd

from stockforecast.features.types import FeatureSpec, FeatureValue


def price_frame(rows: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Pivot visible price fields by event date, keeping no future event dates."""
    if rows.empty:
        return pd.DataFrame()
    selected = rows.loc[pd.to_datetime(rows["event_time"]).dt.date <= cutoff].copy()
    if selected.empty:
        return pd.DataFrame()
    selected["event_time"] = pd.to_datetime(selected["event_time"]).dt.date
    frame = selected.pivot(index="event_time", columns="field", values="value_num")
    return frame.sort_index().reset_index()


def _missing_history(
    name: str,
    required: int,
    have: int,
    unit: str = "observations",
) -> FeatureValue:
    return FeatureValue.missing(f"need {required} {unit}, have {have}")


def _std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _daily_returns(frame: pd.DataFrame) -> tuple[list[date], list[float]]:
    if "adj_close" not in frame or len(frame) < 2:
        return [], []
    dates = [pd.Timestamp(value).date() for value in frame["event_time"]]
    closes = [float(value) if pd.notna(value) else math.nan for value in frame["adj_close"]]
    result_dates: list[date] = []
    result: list[float] = []
    for index in range(1, len(closes)):
        left, right = closes[index - 1], closes[index]
        if left > 0 and right > 0 and math.isfinite(left) and math.isfinite(right):
            result_dates.append(dates[index])
            result.append(math.log(right / left))
    return result_dates, result


def _target_index(dates: list[date], target: date) -> int | None:
    candidates = [index for index, value in enumerate(dates) if value <= target]
    return candidates[-1] if candidates else None


def compute_technical(
    ticker: str,
    as_of: date,
    prices: pd.DataFrame,
    spy_prices: pd.DataFrame,
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> dict[str, FeatureValue]:
    """Compute every registered technical feature without imputing inputs."""
    config = settings["technical"]
    result: dict[str, FeatureValue] = {}
    if prices.empty or "adj_close" not in prices:
        for name, spec in registry.items():
            if spec.module == "technical":
                result[name] = FeatureValue.missing("no visible price history")
        return result

    prices = prices.loc[
        pd.to_datetime(prices["event_time"]).dt.date <= as_of
    ].reset_index(drop=True)
    dates = [pd.Timestamp(value).date() for value in prices["event_time"]]
    closes = [float(value) if pd.notna(value) else math.nan for value in prices["adj_close"]]
    last_close = closes[-1] if closes else math.nan
    last_date = dates[-1] if dates else as_of
    calendar_week_days = int(settings["calendar_days_per_week"])
    return_weeks = config["return_weeks"]

    for name, weeks in return_weeks.items():
        spec = registry[name]
        if len(prices) < spec.min_history:
            result[name] = _missing_history(name, spec.min_history, len(prices), "trading days")
            continue
        target_date = last_date - timedelta(days=int(weeks) * calendar_week_days)
        index = _target_index(dates, target_date)
        if index is None:
            result[name] = FeatureValue.missing(f"no visible price on or before {target_date}")
        elif not (closes[index] > 0 and last_close > 0):
            result[name] = FeatureValue.missing("adjusted close must be positive at both dates")
        else:
            value = last_close / closes[index] - 1.0
            result[name] = FeatureValue.ok(
                value,
                start_date=dates[index],
                end_date=last_date,
                start_adj_close=closes[index],
                end_adj_close=last_close,
            )

    mom_name = "mom_12_1"
    mom_spec = registry[mom_name]
    if len(prices) < mom_spec.min_history:
        result[mom_name] = _missing_history(
            mom_name, mom_spec.min_history, len(prices), "trading days"
        )
    else:
        start_target = last_date - timedelta(
            days=int(config["momentum_weeks"]) * calendar_week_days
        )
        end_target = last_date - timedelta(
            days=int(config["momentum_skip_weeks"]) * calendar_week_days
        )
        start_index = _target_index(dates, start_target)
        end_index = _target_index(dates, end_target)
        if start_index is None or end_index is None:
            result[mom_name] = FeatureValue.missing(
                "visible history does not reach both momentum endpoints"
            )
        elif closes[start_index] <= 0 or closes[end_index] <= 0:
            result[mom_name] = FeatureValue.missing("adjusted close must be positive at both dates")
        else:
            result[mom_name] = FeatureValue.ok(
                closes[end_index] / closes[start_index] - 1.0,
                start_date=dates[start_index],
                end_date=dates[end_index],
                start_adj_close=closes[start_index],
                end_adj_close=closes[end_index],
            )

    return_dates, daily_returns = _daily_returns(prices)
    annualizer = math.sqrt(int(settings["trading_days_per_year"]))
    for name, window in config["volatility_days"].items():
        minimum = int(window)
        if len(daily_returns) < minimum:
            result[name] = _missing_history(name, minimum, len(daily_returns), "daily returns")
        else:
            values = daily_returns[-minimum:]
            result[name] = FeatureValue.ok(
                _std(values) * annualizer,
                observations=len(values),
                daily_log_return_std=_std(values),
                end_date=return_dates[-1],
            )

    downside_window = int(config["downside_volatility_days"])
    if len(daily_returns) < downside_window:
        result["downside_vol_63d"] = _missing_history(
            "downside_vol_63d", downside_window, len(daily_returns), "daily returns"
        )
    else:
        downside = [value for value in daily_returns[-downside_window:] if value < 0]
        if len(downside) < 2:
            result["downside_vol_63d"] = FeatureValue.missing(
                f"need at least 2 negative daily returns, have {len(downside)}"
            )
        else:
            result["downside_vol_63d"] = FeatureValue.ok(
                _std(downside) * annualizer,
                negative_return_count=len(downside),
                daily_log_return_std=_std(downside),
            )

    short_window = int(config["volatility_ratio_short_days"])
    long_window = int(config["volatility_ratio_long_days"])
    if len(daily_returns) < long_window:
        result["vol_ratio_21_126"] = _missing_history(
            "vol_ratio_21_126", long_window, len(daily_returns), "daily returns"
        )
    else:
        short_vol = _std(daily_returns[-short_window:]) * annualizer
        long_vol = _std(daily_returns[-long_window:]) * annualizer
        if long_vol == 0:
            result["vol_ratio_21_126"] = FeatureValue.missing(
                "126-day volatility is zero"
            )
        else:
            result["vol_ratio_21_126"] = FeatureValue.ok(
                short_vol / long_vol,
                short_vol=short_vol,
                long_vol=long_vol,
            )

    for name, window in config["sma_days"].items():
        length = int(window)
        if len(closes) < length:
            result[name] = _missing_history(name, length, len(closes), "trading days")
        elif not all(math.isfinite(value) and value > 0 for value in closes[-length:]):
            result[name] = FeatureValue.missing("adjusted close history contains invalid values")
        else:
            average = statistics.mean(closes[-length:])
            result[name] = FeatureValue.ok(
                last_close / average - 1.0,
                last_adj_close=last_close,
                moving_average=average,
                observations=length,
            )

    range_window = int(config["range_days"])
    if len(closes) < range_window:
        result["pos_in_52w_range"] = _missing_history(
            "pos_in_52w_range", range_window, len(closes), "trading days"
        )
    else:
        # The low/high come from adj_close itself: mixing an adj_close level with
        # unadjusted high/low would depend on dividends paid after the cutoff.
        window_closes = closes[-range_window:]
        if not all(math.isfinite(value) and value > 0 for value in window_closes):
            result["pos_in_52w_range"] = FeatureValue.missing(
                "adjusted close history contains invalid values"
            )
        else:
            high, low = max(window_closes), min(window_closes)
            if high <= low:
                result["pos_in_52w_range"] = FeatureValue.missing(
                    "52-week high is not greater than the 52-week low"
                )
            else:
                result["pos_in_52w_range"] = FeatureValue.ok(
                    (last_close - low) / (high - low),
                    last_adj_close=last_close,
                    low_252=low,
                    high_252=high,
                )

    drawdown_window = int(config["drawdown_days"])
    if len(closes) < drawdown_window:
        result["max_drawdown_126d"] = _missing_history(
            "max_drawdown_126d", drawdown_window, len(closes), "trading days"
        )
    else:
        window_closes = closes[-drawdown_window:]
        if not all(math.isfinite(value) and value > 0 for value in window_closes):
            result["max_drawdown_126d"] = FeatureValue.missing(
                "adjusted close history contains invalid values"
            )
        else:
            peak = window_closes[0]
            worst = 0.0
            for close in window_closes:
                peak = max(peak, close)
                worst = min(worst, close / peak - 1.0)
            result["max_drawdown_126d"] = FeatureValue.ok(
                worst, observations=len(window_closes)
            )

    rsi_window = int(config["rsi_days"])
    rsi_changes: list[float] = []
    for previous, current in zip(closes, closes[1:]):
        if previous > 0 and current > 0 and math.isfinite(previous) and math.isfinite(current):
            # Wilder RSI on adj_close differences; a later dividend rescales all
            # visible levels by one constant, which cancels in avg gain / avg loss.
            rsi_changes.append(current - previous)
    if len(rsi_changes) < rsi_window:
        result["rsi_14"] = _missing_history(
            "rsi_14", rsi_window, len(rsi_changes), "daily returns"
        )
    else:
        gains = [max(value, 0.0) for value in rsi_changes[:rsi_window]]
        losses = [max(-value, 0.0) for value in rsi_changes[:rsi_window]]
        average_gain = statistics.mean(gains)
        average_loss = statistics.mean(losses)
        for change in rsi_changes[rsi_window:]:
            average_gain = ((rsi_window - 1) * average_gain + max(change, 0.0)) / rsi_window
            average_loss = ((rsi_window - 1) * average_loss + max(-change, 0.0)) / rsi_window
        if average_gain == 0 and average_loss == 0:
            result["rsi_14"] = FeatureValue.missing("RSI undefined: no gains or losses")
        elif average_loss == 0:
            rsi = 100.0
            result["rsi_14"] = FeatureValue.ok(
                rsi, average_gain=average_gain, average_loss=average_loss
            )
        else:
            relative_strength = average_gain / average_loss
            result["rsi_14"] = FeatureValue.ok(
                100.0 - 100.0 / (1.0 + relative_strength),
                average_gain=average_gain,
                average_loss=average_loss,
                relative_strength=relative_strength,
            )

    volume_short = int(config["volume_ratio_short_days"])
    volume_long = int(config["volume_ratio_long_days"])
    if "volume" not in prices:
        result["volume_ratio_21_126"] = FeatureValue.missing("volume input not visible")
    else:
        volumes = pd.to_numeric(prices["volume"], errors="coerce").dropna().tolist()
        if len(volumes) < volume_long:
            result["volume_ratio_21_126"] = _missing_history(
                "volume_ratio_21_126", volume_long, len(volumes), "trading-day volumes"
            )
        else:
            long_mean = statistics.mean(volumes[-volume_long:])
            short_mean = statistics.mean(volumes[-volume_short:])
            if long_mean == 0:
                result["volume_ratio_21_126"] = FeatureValue.missing(
                    "126-day mean volume is zero"
                )
            else:
                result["volume_ratio_21_126"] = FeatureValue.ok(
                    short_mean / long_mean,
                    short_mean=short_mean,
                    long_mean=long_mean,
                )

    spy_frame = spy_prices.loc[
        pd.to_datetime(spy_prices["event_time"]).dt.date <= as_of
    ].reset_index(drop=True) if not spy_prices.empty else pd.DataFrame()
    spy_dates, spy_returns = _daily_returns(spy_frame)
    ticker_return_by_date = dict(zip(return_dates, daily_returns))
    spy_return_by_date = dict(zip(spy_dates, spy_returns))
    aligned_dates = sorted(set(ticker_return_by_date) & set(spy_return_by_date))
    for name, window_key, minimum_key in (
        ("beta_252d", "beta_days", "beta_min_overlapping_days"),
        ("corr_spy_126d", "correlation_days", "correlation_min_overlapping_days"),
    ):
        window = int(config[window_key])
        minimum = int(config[minimum_key])
        pairs = aligned_dates[-window:]
        if len(pairs) < minimum:
            result[name] = _missing_history(name, minimum, len(pairs), "overlapping SPY returns")
            continue
        x = [ticker_return_by_date[day] for day in pairs]
        y = [spy_return_by_date[day] for day in pairs]
        if statistics.variance(y) == 0:
            result[name] = FeatureValue.missing("SPY return variance is zero")
        elif name == "beta_252d":
            beta = statistics.covariance(x, y) / statistics.variance(y)
            result[name] = FeatureValue.ok(
                beta,
                observations=len(pairs),
                covariance=statistics.covariance(x, y),
                spy_variance=statistics.variance(y),
                start_date=pairs[0],
                end_date=pairs[-1],
            )
        else:
            if statistics.variance(x) == 0:
                result[name] = FeatureValue.missing("ticker return variance is zero")
            else:
                correlation = statistics.correlation(x, y)
                result[name] = FeatureValue.ok(
                    correlation,
                    observations=len(pairs),
                    start_date=pairs[0],
                    end_date=pairs[-1],
                )

    yield_window = int(settings["calendar_days_per_year"])
    window_start = last_date - timedelta(days=yield_window)
    close_rows = prices.loc[prices["event_time"].eq(last_date)]
    close_values = (
        pd.to_numeric(close_rows["close"], errors="coerce").dropna()
        if "close" in prices and not close_rows.empty
        else pd.Series(dtype="float64")
    )
    close_value = None if close_values.empty else float(close_values.iloc[-1])
    if close_value is None or close_value <= 0:
        result["dividend_yield_ttm"] = FeatureValue.missing(
            "visible close is missing or non-positive"
        )
    elif dates[0] > window_start:
        # The price feed records a dividend row only when one was paid, so an
        # absent row means "none paid" only where the price history covers the
        # whole trailing window.
        result["dividend_yield_ttm"] = FeatureValue.missing(
            f"price history starts {dates[0]}, after the trailing-window start {window_start}"
        )
    else:
        in_window = prices.loc[pd.to_datetime(prices["event_time"]).dt.date > window_start]
        dividends = (
            pd.to_numeric(in_window["dividend"], errors="coerce").dropna()
            if "dividend" in prices
            else pd.Series(dtype="float64")
        )
        dividend_sum = float(dividends.sum())
        result["dividend_yield_ttm"] = FeatureValue.ok(
            dividend_sum / close_value,
            dividend_sum=dividend_sum,
            dividend_count=len(dividends),
            close=close_value,
            window_start_exclusive=window_start,
            end_date=last_date,
        )

    missing_names = set(registry) - set(result)
    for name in missing_names:
        if registry[name].module == "technical":
            result[name] = FeatureValue.missing("feature calculation not configured")
    return result


__all__ = ["compute_technical", "price_frame"]
