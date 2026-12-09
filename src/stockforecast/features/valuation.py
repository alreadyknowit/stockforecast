"""Split-basis market valuation and fixed-rule equity DCF features."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import pandas as pd

from stockforecast.features.fundamental import FundamentalContext
from stockforecast.features.types import FeatureSpec, FeatureValue


def _latest_close(prices: pd.DataFrame, as_of: date) -> tuple[float | None, date | None]:
    if prices.empty or "close" not in prices:
        return None, None
    visible = prices.loc[pd.to_datetime(prices["event_time"]).dt.date <= as_of]
    visible = visible.loc[pd.to_numeric(visible["close"], errors="coerce").notna()]
    if visible.empty:
        return None, None
    row = visible.iloc[-1]
    return float(row["close"]), pd.Timestamp(row["event_time"]).date()


def _split_factors(rows: pd.DataFrame) -> list[tuple[date, float]]:
    if rows.empty:
        return []
    splits = rows.loc[rows["field"].eq("split_ratio")]
    return [
        (pd.Timestamp(event).date(), float(value))
        for event, value in zip(splits["event_time"], splits["value_num"])
        if pd.notna(value)
    ]


def market_cap_details(
    ticker: str,
    as_of: date,
    as_of_timestamp: datetime,
    price_rows: pd.DataFrame,
    future_split_rows: pd.DataFrame,
    visible_price_rows: pd.DataFrame,
    shares: dict[str, Any] | None,
) -> dict[str, Any]:
    """Reconstruct the actual quote and share count at as_of on one share basis.

    Verified on the real store (XLK, 2-for-1 split, ex-date 2025-12-05): the
    stored close is continuous across the ex-date (145.54 on 12-04, 146.60 on
    12-05) while the raw quote halved, so ``close`` is split-adjusted to the
    fetch date and ``split_ratio`` = new shares per old share (2.0 for 2-for-1;
    a 10-for-1 split is stored as 10.0 and divides the raw quote by 10). The
    split row's event_time is the ex-date, the first session on the new basis.

    price_actual = close(as_of) x product of split ratios with ex-date in
    (as_of, basis date], where the basis date is the close row's fetch date.
    This only undoes the provider's rescaling of a number that was already
    known at as_of. shares_actual = cover-page shares x product of split ratios
    with ex-date in (cover date, as_of], all visible by as_of.
    """
    close, close_date = _latest_close(price_rows, as_of)
    if close is None:
        return {"value": None, "reason": "visible close input not available", "ticker": ticker}
    if close <= 0:
        return {"value": None, "reason": "visible close must be positive", "close": close}
    basis_date: date | None = None
    if not visible_price_rows.empty and "fetched_at" in visible_price_rows:
        close_rows = visible_price_rows.loc[
            visible_price_rows["field"].eq("close")
            & (pd.to_datetime(visible_price_rows["event_time"]).dt.date == close_date)
        ]
        if not close_rows.empty:
            basis_date = pd.Timestamp(close_rows["fetched_at"].max()).date()
    rescaling = [
        (day, ratio) for day, ratio in _split_factors(future_split_rows)
        if day > as_of and (basis_date is None or day <= basis_date)
    ]
    future_factor = math.prod(ratio for _, ratio in rescaling)
    price_actual = close * future_factor
    if shares is None:
        return {
            "value": None,
            "reason": "input dei:EntityCommonStockSharesOutstanding not visible",
            "close": close,
            "close_date": close_date,
            "close_basis_date": basis_date,
            "price_rescaling_splits": rescaling,
            "price_actual": price_actual,
        }

    cover_date = pd.Timestamp(shares["period_end"]).date()
    cutoff = as_of_timestamp.replace(tzinfo=None)
    visible_splits = (
        visible_price_rows.loc[pd.to_datetime(visible_price_rows["available_time"]) <= cutoff]
        if not visible_price_rows.empty else visible_price_rows
    )
    share_splits = [
        (day, ratio) for day, ratio in _split_factors(visible_splits)
        if cover_date < day <= as_of
    ]
    share_factor = math.prod(ratio for _, ratio in share_splits)
    shares_actual = float(shares["value"]) * share_factor
    market_cap = price_actual * shares_actual
    return {
        "value": market_cap,
        "close": close,
        "close_date": close_date,
        "close_basis_date": basis_date,
        "price_rescaling_splits": rescaling,
        "price_rescaling_factor": future_factor,
        "price_actual": price_actual,
        "shares_cover": float(shares["value"]),
        "shares_cover_date": cover_date,
        "shares_cover_tag": shares.get("tag"),
        "shares_cover_accession": shares.get("accession"),
        "shares_cover_available_time": shares["available_time"],
        "share_splits_applied": share_splits,
        "share_split_factor": share_factor,
        "shares_actual": shares_actual,
        "market_cap": market_cap,
    }


def _ttm_value(
    context: FundamentalContext, item: str
) -> tuple[float | None, str | None, list[dict[str, Any]]]:
    value = context.ttm[item]
    return value["value"], value["reason"], value["quarters"]


def compute_valuation(
    ticker: str,
    sector: str,
    as_of: date,
    as_of_timestamp: datetime,
    price_rows: pd.DataFrame,
    visible_split_rows: pd.DataFrame,
    future_split_rows: pd.DataFrame,
    treasury_rows: pd.DataFrame,
    context: FundamentalContext,
    technical: dict[str, FeatureValue],
    settings: dict[str, Any],
    registry: dict[str, FeatureSpec],
) -> tuple[dict[str, FeatureValue], dict[str, Any]]:
    """Compute the valuation group and detailed intermediate inputs."""
    config = settings["dcf"]
    balance = context.balances
    shares = balance.get("shares_outstanding")
    market_cap = market_cap_details(
        ticker,
        as_of,
        as_of_timestamp,
        price_rows,
        future_split_rows,
        visible_split_rows,
        shares,
    )
    mcap = market_cap["value"]
    revenue, revenue_reason, revenue_quarters = _ttm_value(context, "revenue")
    net_income, net_income_reason, net_income_quarters = _ttm_value(context, "net_income")
    cfo, cfo_reason, cfo_quarters = _ttm_value(context, "cfo")
    capex, capex_reason, capex_quarters = _ttm_value(context, "capex")
    operating_income, operating_reason, operating_quarters = _ttm_value(
        context, "operating_income"
    )
    d_and_a, d_and_a_reason, d_and_a_quarters = _ttm_value(context, "d_and_a")
    fcf = None if cfo is None or capex is None else cfo - capex
    ebitda = None if operating_income is None or d_and_a is None else operating_income + d_and_a

    current_debt = balance.get("debt_current")
    noncurrent_debt = balance.get("debt_noncurrent")
    cash = balance.get("cash")
    equity = balance.get("equity")
    net_debt = (
        None if current_debt is None or noncurrent_debt is None or cash is None
        else current_debt["value"] + noncurrent_debt["value"] - cash["value"]
    )
    result: dict[str, FeatureValue] = {}
    if mcap is None:
        mcap_missing = str(market_cap["reason"])
    elif mcap <= 0:
        mcap_missing = "market capitalization must be positive"
        mcap = None
    else:
        mcap_missing = "market capitalization missing"

    def ratio_feature(
        numerator: float | None,
        denominator: float | None,
        missing_reason: str,
        denominator_reason: str,
    ) -> FeatureValue:
        if numerator is None:
            return FeatureValue.missing(missing_reason)
        if denominator is None:
            return FeatureValue.missing(mcap_missing)
        if denominator <= 0:
            return FeatureValue.missing(denominator_reason)
        return FeatureValue.ok(
            numerator / denominator,
            numerator=numerator,
            denominator=denominator,
            market_cap=market_cap,
        )

    result["earnings_yield"] = ratio_feature(
        net_income, mcap, net_income_reason or "TTM net income missing",
        "market capitalization must be positive",
    )
    if net_income is None:
        result["pe_ttm"] = FeatureValue.missing(
            net_income_reason or "TTM net income missing"
        )
    elif net_income <= 0:
        result["pe_ttm"] = FeatureValue.missing("TTM net income <= 0")
    elif mcap is None:
        result["pe_ttm"] = FeatureValue.missing(mcap_missing)
    else:
        result["pe_ttm"] = FeatureValue.ok(
            mcap / net_income,
            market_cap=market_cap,
            net_income_ttm=net_income,
            net_income_quarters=net_income_quarters,
        )
    result["ps_ttm"] = ratio_feature(
        mcap, revenue, mcap_missing, "TTM revenue <= 0"
    )
    if equity is None:
        result["pb"] = FeatureValue.missing("input us-gaap:StockholdersEquity not visible")
    elif equity["value"] <= 0:
        result["pb"] = FeatureValue.missing("equity <= 0")
    elif mcap is None:
        result["pb"] = FeatureValue.missing(mcap_missing)
    else:
        result["pb"] = FeatureValue.ok(
            mcap / equity["value"], market_cap=market_cap, equity=equity
        )
    result["fcf_yield"] = ratio_feature(
        fcf, mcap, cfo_reason or capex_reason or "TTM free cash flow missing",
        "market capitalization must be positive",
    )
    if net_debt is None:
        missing_balance = next(
            name for name, value in (
                ("debt_current", current_debt),
                ("debt_noncurrent", noncurrent_debt),
                ("cash", cash),
            ) if value is None
        )
        result["ev"] = FeatureValue.missing(
            f"input {missing_balance} not visible", market_cap=market_cap
        )
        enterprise_value = None
    elif mcap is None:
        result["ev"] = FeatureValue.missing(mcap_missing, net_debt=net_debt)
        enterprise_value = None
    else:
        enterprise_value = mcap + net_debt
        result["ev"] = FeatureValue.ok(
            enterprise_value,
            market_cap=market_cap,
            net_debt=net_debt,
            debt_current=current_debt,
            debt_noncurrent=noncurrent_debt,
            cash=cash,
        )
    if ebitda is None:
        result["ev_to_ebitda_ttm"] = FeatureValue.missing(
            operating_reason or d_and_a_reason or "TTM EBITDA input missing"
        )
    elif ebitda <= 0:
        result["ev_to_ebitda_ttm"] = FeatureValue.missing("TTM EBITDA <= 0")
    elif enterprise_value is None:
        result["ev_to_ebitda_ttm"] = FeatureValue.missing(
            result["ev"].reason or "enterprise value missing"
        )
    else:
        result["ev_to_ebitda_ttm"] = FeatureValue.ok(
            enterprise_value / ebitda,
            enterprise_value=enterprise_value,
            ebitda=ebitda,
            market_cap=market_cap,
            net_debt=net_debt,
        )
    if revenue is None:
        result["ev_to_sales_ttm"] = FeatureValue.missing(
            revenue_reason or "TTM revenue missing"
        )
    elif revenue <= 0:
        result["ev_to_sales_ttm"] = FeatureValue.missing("TTM revenue <= 0")
    elif enterprise_value is None:
        result["ev_to_sales_ttm"] = FeatureValue.missing(
            result["ev"].reason or "enterprise value missing"
        )
    else:
        result["ev_to_sales_ttm"] = FeatureValue.ok(
            enterprise_value / revenue,
            enterprise_value=enterprise_value,
            revenue_ttm=revenue,
            revenue_quarters=revenue_quarters,
        )
    if mcap is None:
        result["log_market_cap"] = FeatureValue.missing(mcap_missing)
    else:
        result["log_market_cap"] = FeatureValue.ok(math.log(mcap), market_cap=market_cap)

    dcf_detail: dict[str, Any] = {
        "sector": sector,
        "excluded_sectors": list(config["excluded_sectors"]),
        "market_cap": market_cap,
        "fcf0": fcf,
        "cfo_ttm": cfo,
        "capex_ttm": capex,
        "cfo_quarters": cfo_quarters,
        "capex_quarters": capex_quarters,
        "revenue_growth": None,
        "g0": None,
        "dgs10": None,
        "beta": None,
        "r": None,
        "growth_rates": [],
        "fcf_forecast": [],
        "discounted_cash_flows": [],
        "terminal_value": None,
        "equity_value": None,
    }
    if sector in set(config["excluded_sectors"]):
        for name in ("dcf_to_mcap", "dcf_log_ratio", "dcf_g0", "dcf_r"):
            result[name] = FeatureValue.missing("DCF not meaningful for sector", **dcf_detail)
    else:
        result.update(dcf_features(fcf, cfo_reason, capex_reason, mcap, mcap_missing,
                                    technical, treasury_rows, as_of, as_of_timestamp,
                                    config, dcf_detail))

    for name in registry:
        if registry[name].module == "valuation":
            result.setdefault(name, FeatureValue.missing("feature calculation not configured"))
    return result, dcf_detail


def _latest_treasury(
    treasury_rows: pd.DataFrame, as_of: date
) -> pd.Series | None:
    if treasury_rows.empty:
        return None
    visible = treasury_rows.loc[
        (treasury_rows["field"] == "DGS10")
        & (pd.to_datetime(treasury_rows["event_time"]).dt.date <= as_of)
        & pd.to_numeric(treasury_rows["value_num"], errors="coerce").notna()
    ].sort_values(["event_time", "available_time"])
    return visible.iloc[-1] if not visible.empty else None


def dcf_features(
    fcf: float | None,
    cfo_reason: str | None,
    capex_reason: str | None,
    mcap: float | None,
    mcap_missing: str,
    inputs: dict[str, FeatureValue],
    treasury_rows: pd.DataFrame,
    as_of: date,
    as_of_timestamp: datetime,
    config: dict[str, Any],
    detail: dict[str, Any],
) -> dict[str, FeatureValue]:
    """Fixed-rule five-year equity DCF; every NULL carries the first failing input."""
    result: dict[str, FeatureValue] = {}

    # Growth input: g0 = clip(rev_ttm_growth_yoy, g0_min, g0_max).
    growth = inputs.get("rev_ttm_growth_yoy")
    detail["revenue_growth"] = None if growth is None else growth.value
    g0: float | None = None
    if growth is None or growth.value is None:
        g0_reason = growth.reason if growth is not None else "rev_ttm_growth_yoy unavailable"
    else:
        g0 = min(max(float(growth.value), float(config["g0_min"])), float(config["g0_max"]))
        g0_reason = ""
        detail["g0"] = g0

    # Discount rate: r = DGS10 (age <= limit) + clip(beta_252d) x equity risk premium.
    treasury = _latest_treasury(treasury_rows, as_of)
    treasury_age = None
    dgs10_decimal = None
    if treasury is not None:
        available = pd.Timestamp(treasury["available_time"]).to_pydatetime().replace(tzinfo=None)
        treasury_age = (
            as_of_timestamp.replace(tzinfo=None) - available
        ).total_seconds() / 86400
        if treasury_age <= float(config["maximum_treasury_age_days"]):
            dgs10_decimal = float(treasury["value_num"]) * float(config["treasury_percent_scale"])
    detail["dgs10"] = {
        "value_percent": None if treasury is None else float(treasury["value_num"]),
        "value_decimal": dgs10_decimal,
        "event_time": None if treasury is None else treasury["event_time"],
        "available_time": None if treasury is None else treasury["available_time"],
        "age_days": treasury_age,
    }
    beta_result = inputs.get("beta_252d")
    beta = None if beta_result is None else beta_result.value
    detail["beta"] = {
        "value": beta,
        "reason": None if beta_result is None else beta_result.reason,
        "observations": None if beta_result is None else beta_result.details.get("observations"),
    }
    rate: float | None = None
    if beta is None:
        rate_reason = (
            f"beta_252d unavailable: {beta_result.reason}" if beta_result is not None
            else "beta_252d unavailable"
        )
    elif dgs10_decimal is None:
        rate_reason = (
            "DGS10 not visible" if treasury is None
            else f"DGS10 age {treasury_age:.2f} days exceeds "
            f"{float(config['maximum_treasury_age_days']):g}"
        )
    else:
        clipped_beta = min(max(beta, float(config["beta_min"])), float(config["beta_max"]))
        rate = dgs10_decimal + clipped_beta * float(config["equity_risk_premium"])
        rate_reason = ""
        detail["beta_clipped"] = clipped_beta
        detail["r"] = rate

    result["dcf_g0"] = (
        FeatureValue.ok(g0, **detail) if g0 is not None
        else FeatureValue.missing(g0_reason, **detail)
    )
    result["dcf_r"] = (
        FeatureValue.ok(rate, **detail) if rate is not None
        else FeatureValue.missing(rate_reason, **detail)
    )

    def both_missing(reason: str) -> None:
        result["dcf_to_mcap"] = FeatureValue.missing(reason, **detail)
        result["dcf_log_ratio"] = FeatureValue.missing(reason, **detail)

    if fcf is None:
        both_missing(cfo_reason or capex_reason or "TTM free cash flow input missing")
        return result
    if fcf <= 0:
        both_missing("non-positive TTM FCF")
        return result
    if g0 is None:
        both_missing(g0_reason)
        return result
    if rate is None:
        both_missing(rate_reason)
        return result

    terminal_growth = float(config["terminal_growth"])
    years = int(config["fade_years"])
    if years < 2:
        raise ValueError("DCF fade_years must be at least two")
    # Linear fade: g_1 = g0, g_years = terminal growth.
    growth_rates = [
        g0 + (terminal_growth - g0) * index / (years - 1) for index in range(years)
    ]
    forecast: list[float] = []
    prior_fcf = fcf
    for growth_rate in growth_rates:
        prior_fcf *= 1.0 + growth_rate
        forecast.append(prior_fcf)
    discounted = [value / (1.0 + rate) ** year for year, value in enumerate(forecast, 1)]
    spread = rate - terminal_growth
    detail.update(
        growth_rates=growth_rates,
        fcf_forecast=forecast,
        discounted_cash_flows=discounted,
        terminal_spread=spread,
    )
    if spread < float(config["minimum_spread_over_terminal_growth"]):
        both_missing(
            f"r - terminal growth = {spread:.4f} < "
            f"{float(config['minimum_spread_over_terminal_growth']):g}"
        )
        return result
    terminal_value = forecast[-1] * (1.0 + terminal_growth) / spread
    terminal_pv = terminal_value / (1.0 + rate) ** years
    equity_value = sum(discounted) + terminal_pv
    detail.update(
        terminal_value=terminal_value,
        terminal_value_present_value=terminal_pv,
        equity_value=equity_value,
    )
    if mcap is None:
        both_missing(mcap_missing)
        return result
    ratio = equity_value / mcap
    detail["dcf_to_mcap"] = ratio
    result["dcf_to_mcap"] = FeatureValue.ok(ratio, **detail)
    result["dcf_log_ratio"] = FeatureValue.ok(math.log(ratio), **detail)
    return result


__all__ = ["compute_valuation", "dcf_features", "market_cap_details"]
