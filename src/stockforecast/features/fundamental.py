"""Point-in-time SEC fundamental feature calculations and quarterly flow assembly."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd

from stockforecast.features.types import FeatureValue


@dataclass
class FundamentalContext:
    ttm: dict[str, dict[str, Any]]
    quarters: dict[str, list[dict[str, Any]]]
    balances: dict[str, dict[str, Any] | None]
    filings: pd.DataFrame


def _day(value: Any) -> date:
    return pd.Timestamp(value).date()


def _datetime(value: Any) -> datetime:
    stamp = pd.Timestamp(value)
    return stamp.to_pydatetime().replace(tzinfo=None)


def _normalized_facts(rows: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "tag", "duration", "event_time", "available_time", "value", "start", "form",
        "accession", "fy", "fp", "metadata",
    ]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    normalized: list[dict[str, Any]] = []
    for row in rows.itertuples(index=False):
        parts = str(row.field).split("|", 2)
        if len(parts) != 3:
            continue
        try:
            metadata = json.loads(row.value_text or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        if not isinstance(metadata, dict) or row.value_num is None:
            continue
        normalized.append(
            {
                "tag": parts[0],
                "duration": parts[2],
                "event_time": _day(row.event_time),
                "available_time": _datetime(row.available_time),
                "value": float(row.value_num),
                "start": metadata.get("start"),
                "form": metadata.get("form"),
                "accession": metadata.get("accn"),
                "fy": metadata.get("fy"),
                "fp": metadata.get("fp"),
                "metadata": metadata,
            }
        )
    return pd.DataFrame(normalized, columns=columns)


def _select_facts(
    facts: pd.DataFrame,
    item_map: dict[str, Any],
    *,
    durations: set[str],
) -> list[dict[str, Any]]:
    """Choose, per filing, the first configured candidate tag that the filing reports."""
    tags = list(item_map.get("tags", []))
    tagged = facts.loc[facts["tag"].isin(tags) & facts["duration"].isin(durations)].copy()
    if tagged.empty:
        return []
    tagged["filing_key"] = [
        "" if accession is None or pd.isna(accession) else str(accession)
        for accession in tagged["accession"]
    ]
    chosen: list[pd.DataFrame] = []
    for _, filing_rows in tagged.groupby("filing_key", sort=False):
        for tag in tags:
            candidate = filing_rows.loc[filing_rows["tag"].eq(tag)]
            if not candidate.empty:
                chosen.append(candidate)
                break
    if not chosen:
        return []
    selected = pd.concat(chosen, ignore_index=True)
    sign = item_map.get("sign", "reported")
    values: list[dict[str, Any]] = []
    for record in selected.to_dict("records"):
        # positive_payment: capex tags report cash paid as a positive number; the
        # absolute value keeps that convention explicit even if a filer negates it.
        if sign == "positive_payment":
            record["value"] = abs(float(record["value"]))
        record["tag_rank"] = tags.index(record["tag"])
        values.append(record)
    return values


_YTD_MONTHS = {"P3M": 3, "P6M": 6, "P9M": 9, "P12M": 12}


def _quarter_row(item: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "item": item,
        "end": row["event_time"],
        "value": row["value"],
        "available_time": row["available_time"],
        "accession": row["accession"],
        "tag": row["tag"],
        "duration": row["duration"],
        "derived": False,
        "inputs": [row],
    }


def quarterly_flows(
    facts: pd.DataFrame,
    item: str,
    item_map: dict[str, Any],
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build fiscal-quarter flows from reported 3-month facts.

    A quarter without a visible P3M fact is derived only by subtracting two
    reported year-to-date facts that share the same fiscal-year start
    (P12M - P9M for Q4; P9M - P6M and P6M - P3M for cash-flow items that
    companies report only year-to-date). This is arithmetic on reported facts,
    never imputation; if either input is not visible, the quarter is absent.
    """
    selected = _select_facts(facts, item_map, durations=set(_YTD_MONTHS))

    direct: dict[date, dict[str, Any]] = {}
    for row in selected:
        if row["duration"] != "P3M":
            continue
        current = direct.get(row["event_time"])
        if current is None or (row["available_time"], -row["tag_rank"]) > (
            current["available_time"],
            -current["tag_rank"],
        ):
            direct[row["event_time"]] = row

    # Year-to-date facts keyed by (fiscal-year start, months); latest vintage wins.
    year_to_date: dict[tuple[str, int], dict[str, Any]] = {}
    for row in selected:
        start = row.get("start")
        if not start:
            continue
        key = (str(start), _YTD_MONTHS[row["duration"]])
        current = year_to_date.get(key)
        if current is None or (row["available_time"], -row["tag_rank"]) > (
            current["available_time"],
            -current["tag_rank"],
        ):
            year_to_date[key] = row

    by_end: dict[date, dict[str, Any]] = {
        end: _quarter_row(item, row) for end, row in direct.items()
    }
    for (start, months), cumulative in year_to_date.items():
        if months == 3 or cumulative["event_time"] in by_end:
            continue
        prior = year_to_date.get((start, months - 3))
        if prior is None or prior["event_time"] >= cumulative["event_time"]:
            continue
        by_end[cumulative["event_time"]] = {
            "item": item,
            "end": cumulative["event_time"],
            "value": cumulative["value"] - prior["value"],
            "available_time": max(cumulative["available_time"], prior["available_time"]),
            "accession": cumulative["accession"],
            "tag": cumulative["tag"],
            "duration": f"{cumulative['duration']}-{prior['duration']}",
            "derived": True,
            "inputs": [cumulative, prior],
        }
    return [by_end[end] for end in sorted(by_end)]


def _quarter_details(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "period_end": row["end"],
            "value": row["value"],
            "accession": row["accession"],
            "tag": row["tag"],
            "duration": row["duration"],
            "available_time": row["available_time"],
            "derived": row["derived"],
            "source_facts": [
                {
                    "period_end": source["event_time"],
                    "value": source["value"],
                    "accession": source["accession"],
                    "tag": source["tag"],
                    "duration": source["duration"],
                    "available_time": source["available_time"],
                }
                for source in row["inputs"]
            ],
        }
        for row in rows
    ]


def _ttm(
    item: str,
    rows: list[dict[str, Any]],
    count: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    if len(rows) < count:
        return {
            "value": None,
            "reason": f"{item} TTM: need {count} consecutive quarters, have {len(rows)}",
            "quarters": [],
        }
    selected = rows[-count:]
    lower = int(settings["quarter_gap_days_min"])
    upper = int(settings["quarter_gap_days_max"])
    for previous, current in zip(selected, selected[1:]):
        gap = (current["end"] - previous["end"]).days
        if not lower <= gap <= upper:
            return {
                "value": None,
                "reason": "gap in quarterly series",
                "quarters": _quarter_details(selected),
                "gap_days": gap,
            }
    return {
        "value": sum(row["value"] for row in selected),
        "reason": None,
        "quarters": _quarter_details(selected),
    }


def _latest_balance(
    facts: pd.DataFrame,
    item_map: dict[str, Any],
) -> dict[str, Any] | None:
    selected = _select_facts(facts, item_map, durations={"instant"})
    if not selected:
        return None
    latest_accession: dict[str, datetime] = {}
    for row in selected:
        accession = str(row.get("accession") or "")
        latest_accession[accession] = max(
            latest_accession.get(accession, row["available_time"]), row["available_time"]
        )
    accession = max(latest_accession, key=lambda key: latest_accession[key])
    candidates = [row for row in selected if str(row.get("accession") or "") == accession]
    row = max(candidates, key=lambda entry: (entry["available_time"], entry["event_time"]))
    return {
        "value": row["value"],
        "tag": row["tag"],
        "accession": row["accession"],
        "period_end": row["event_time"],
        "available_time": row["available_time"],
        "duration": row["duration"],
    }


def _missing_input(item: str, item_map: dict[str, Any]) -> str:
    tag = item_map.get("tags", [item])[0]
    return f"input {tag} not visible"


def _ratio(
    numerator: float | None,
    denominator: float | None,
    *,
    missing_reason: str,
    denominator_reason: str,
    denominator_limit: float = 0.0,
) -> FeatureValue:
    if numerator is None:
        return FeatureValue.missing(missing_reason)
    if denominator is None:
        return FeatureValue.missing(missing_reason)
    if denominator <= denominator_limit:
        return FeatureValue.missing(denominator_reason)
    return FeatureValue.ok(numerator / denominator)


def compute_fundamentals(
    as_of: date,
    fact_rows: pd.DataFrame,
    filing_rows: pd.DataFrame,
    mapping: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[dict[str, FeatureValue], FundamentalContext]:
    """Compute the registered fundamental metrics from visible SEC observations."""
    facts = _normalized_facts(fact_rows)
    flow_map: dict[str, Any] = mapping["flows"]
    balance_map: dict[str, Any] = mapping["balances"]
    quarters = {
        item: quarterly_flows(facts, item, item_map, settings)
        for item, item_map in flow_map.items()
    }
    ttm_count = int(settings["ttm_quarters"])
    ttm = {
        item: _ttm(item, rows, ttm_count, settings) for item, rows in quarters.items()
    }
    balances = {
        item: _latest_balance(facts, item_map) for item, item_map in balance_map.items()
    }
    filings = filing_rows.copy()
    if not filings.empty:
        filings["form"] = filings["field"].astype(str).str.split(":", n=1).str[0].str.upper()
        filings = filings.loc[filings["form"].isin({"10-K", "10-K/A", "10-Q", "10-Q/A"})]
    context = FundamentalContext(ttm=ttm, quarters=quarters, balances=balances, filings=filings)

    result: dict[str, FeatureValue] = {}
    revenue = ttm["revenue"]["value"]
    net_income = ttm["net_income"]["value"]
    operating_income = ttm["operating_income"]["value"]
    cfo = ttm["cfo"]["value"]
    capex = ttm["capex"]["value"]
    d_and_a = ttm["d_and_a"]["value"]
    interest = ttm["interest_expense"]["value"]

    # TTM revenue growth compares two disjoint four-quarter sums.
    rev_rows = quarters["revenue"]
    history_count = int(settings["yoy_history_quarters"])
    if len(rev_rows) < history_count:
        result["rev_ttm_growth_yoy"] = FeatureValue.missing(
            f"revenue TTM growth: need {history_count} consecutive quarters, have {len(rev_rows)}"
        )
    else:
        history_status = _ttm("revenue", rev_rows, history_count, settings)
        if history_status["reason"]:
            result["rev_ttm_growth_yoy"] = FeatureValue.missing(
                history_status["reason"], quarters=history_status["quarters"]
            )
        else:
            latest, previous = rev_rows[-4:], rev_rows[-8:-4]
            latest_sum = sum(row["value"] for row in latest)
            previous_sum = sum(row["value"] for row in previous)
            if previous_sum <= 0:
                result["rev_ttm_growth_yoy"] = FeatureValue.missing(
                    "prior-year TTM revenue <= 0",
                    latest_quarters=_quarter_details(latest),
                    prior_quarters=_quarter_details(previous),
                )
            else:
                result["rev_ttm_growth_yoy"] = FeatureValue.ok(
                    latest_sum / previous_sum - 1.0,
                    latest_ttm=latest_sum,
                    prior_ttm=previous_sum,
                    latest_quarters=_quarter_details(latest),
                    prior_quarters=_quarter_details(previous),
                )

    quarter_window = int(settings["quarterly_growth_history"])
    if len(rev_rows) < quarter_window:
        result["rev_growth_yoy_q"] = FeatureValue.missing(
            f"revenue quarterly growth: need {quarter_window} consecutive quarters, "
            f"have {len(rev_rows)}"
        )
    else:
        latest_five = rev_rows[-quarter_window:]
        status = _ttm("revenue", latest_five, quarter_window, settings)
        current, prior = latest_five[-1], latest_five[0]
        if status["reason"]:
            result["rev_growth_yoy_q"] = FeatureValue.missing(
                status["reason"], quarters=_quarter_details(latest_five)
            )
        elif prior["value"] <= 0:
            result["rev_growth_yoy_q"] = FeatureValue.missing(
                "prior-year quarterly revenue <= 0", quarters=_quarter_details(latest_five)
            )
        else:
            result["rev_growth_yoy_q"] = FeatureValue.ok(
                current["value"] / prior["value"] - 1.0,
                current_quarter=_quarter_details([current]),
                prior_quarter=_quarter_details([prior]),
            )

    for name, numerator_item in (
        ("gross_margin_ttm", "gross_profit"),
        ("op_margin_ttm", "operating_income"),
        ("net_margin_ttm", "net_income"),
    ):
        metric = _ratio(
            ttm[numerator_item]["value"],
            revenue,
            missing_reason=(
                ttm[numerator_item]["reason"]
                or ttm["revenue"]["reason"]
                or "TTM input missing"
            ),
            denominator_reason="TTM revenue <= 0",
        )
        metric.details.update(
            numerator_item=numerator_item,
            numerator_ttm=ttm[numerator_item]["value"],
            denominator_ttm=revenue,
            numerator_quarters=ttm[numerator_item]["quarters"],
            revenue_quarters=ttm["revenue"]["quarters"],
        )
        result[name] = metric

    op_rows = quarters["operating_income"]
    if len(op_rows) < history_count:
        result["op_margin_chg_yoy"] = FeatureValue.missing(
            f"operating margin change: need {history_count} quarters, have {len(op_rows)}"
        )
    elif len(rev_rows) < history_count:
        result["op_margin_chg_yoy"] = FeatureValue.missing(
            f"revenue TTM growth: need {history_count} consecutive quarters, have {len(rev_rows)}"
        )
    else:
        op_window = _ttm("operating_income", op_rows, history_count, settings)
        rev_window = _ttm("revenue", rev_rows, history_count, settings)
        reason = op_window["reason"] or rev_window["reason"]
        if reason:
            result["op_margin_chg_yoy"] = FeatureValue.missing(reason)
        else:
            current_op, prior_op = sum(x["value"] for x in op_rows[-4:]), sum(
                x["value"] for x in op_rows[-8:-4]
            )
            current_rev, prior_rev = sum(x["value"] for x in rev_rows[-4:]), sum(
                x["value"] for x in rev_rows[-8:-4]
            )
            if current_rev <= 0 or prior_rev <= 0:
                result["op_margin_chg_yoy"] = FeatureValue.missing("TTM revenue <= 0")
            else:
                current_margin, prior_margin = current_op / current_rev, prior_op / prior_rev
                result["op_margin_chg_yoy"] = FeatureValue.ok(
                    (current_margin - prior_margin) * float(settings["percentage_point_scale"]),
                    current_margin=current_margin,
                    prior_margin=prior_margin,
                    current_operating_income_quarters=_quarter_details(op_rows[-4:]),
                    prior_operating_income_quarters=_quarter_details(op_rows[-8:-4]),
                    current_revenue_quarters=_quarter_details(rev_rows[-4:]),
                    prior_revenue_quarters=_quarter_details(rev_rows[-8:-4]),
                )

    fcf = None if cfo is None or capex is None else cfo - capex
    result["fcf_ttm_margin"] = _ratio(
        fcf,
        revenue,
        missing_reason=(
            ttm["cfo"]["reason"]
            or ttm["capex"]["reason"]
            or ttm["revenue"]["reason"]
            or "TTM input missing"
        ),
        denominator_reason="TTM revenue <= 0",
    )
    result["fcf_ttm_margin"].details.update(
        fcf_ttm=fcf,
        cfo_quarters=ttm["cfo"]["quarters"],
        capex_quarters=ttm["capex"]["quarters"],
        revenue_quarters=ttm["revenue"]["quarters"],
        capex_sign=settings["capex_sign"],
    )
    result["capex_intensity"] = _ratio(
        capex,
        revenue,
        missing_reason=ttm["capex"]["reason"] or ttm["revenue"]["reason"] or "TTM input missing",
        denominator_reason="TTM revenue <= 0",
    )
    result["capex_intensity"].details.update(
        capex_ttm=capex,
        revenue_ttm=revenue,
        capex_quarters=ttm["capex"]["quarters"],
        revenue_quarters=ttm["revenue"]["quarters"],
        capex_sign=settings["capex_sign"],
    )

    current_debt = balances["debt_current"]
    noncurrent_debt = balances["debt_noncurrent"]
    cash = balances["cash"]
    equity = balances["equity"]
    assets = balances["total_assets"]
    if current_debt is None or noncurrent_debt is None or cash is None:
        result["net_debt_to_ebitda"] = FeatureValue.missing(
            next(
                _missing_input(item, balance_map[item])
                for item, balance in (
                    ("debt_current", current_debt),
                    ("debt_noncurrent", noncurrent_debt),
                    ("cash", cash),
                )
                if balance is None
            )
        )
    elif operating_income is None or d_and_a is None:
        result["net_debt_to_ebitda"] = FeatureValue.missing(
            ttm["operating_income"]["reason"]
            or ttm["d_and_a"]["reason"]
            or "TTM EBITDA input missing"
        )
    else:
        ebitda = operating_income + d_and_a
        net_debt = current_debt["value"] + noncurrent_debt["value"] - cash["value"]
        if ebitda <= 0:
            result["net_debt_to_ebitda"] = FeatureValue.missing(
                "TTM EBITDA <= 0", ebitda=ebitda, net_debt=net_debt
            )
        else:
            result["net_debt_to_ebitda"] = FeatureValue.ok(
                net_debt / ebitda,
                ebitda=ebitda,
                net_debt=net_debt,
                balance_inputs={
                    "debt_current": current_debt,
                    "debt_noncurrent": noncurrent_debt,
                    "cash": cash,
                },
                operating_income_quarters=ttm["operating_income"]["quarters"],
                d_and_a_quarters=ttm["d_and_a"]["quarters"],
            )

    total_debt = (
        None if current_debt is None or noncurrent_debt is None
        else current_debt["value"] + noncurrent_debt["value"]
    )
    if total_debt is None or equity is None:
        result["debt_to_equity"] = FeatureValue.missing(
            _missing_input("debt", balance_map["debt_current"])
            if total_debt is None else _missing_input("equity", balance_map["equity"])
        )
    elif equity["value"] <= 0:
        result["debt_to_equity"] = FeatureValue.missing(
            "equity <= 0", debt=total_debt, equity=equity
        )
    else:
        result["debt_to_equity"] = FeatureValue.ok(
            total_debt / equity["value"], debt=total_debt, equity=equity
        )

    if operating_income is None or interest is None:
        result["interest_coverage"] = FeatureValue.missing(
            ttm["operating_income"]["reason"]
            or ttm["interest_expense"]["reason"]
            or "TTM input missing"
        )
    elif interest == 0:
        result["interest_coverage"] = FeatureValue.missing("TTM interest expense is 0")
    else:
        result["interest_coverage"] = FeatureValue.ok(
            operating_income / interest,
            operating_income_ttm=operating_income,
            interest_expense_ttm=interest,
            operating_income_quarters=ttm["operating_income"]["quarters"],
            interest_expense_quarters=ttm["interest_expense"]["quarters"],
        )

    for name, numerator, denominator, denominator_name in (
        ("roe_ttm", net_income, equity, "equity"),
        ("roa_ttm", net_income, assets, "total_assets"),
    ):
        if numerator is None:
            result[name] = FeatureValue.missing(
                ttm["net_income"]["reason"] or "TTM net income missing"
            )
        elif denominator is None:
            result[name] = FeatureValue.missing(
                _missing_input(denominator_name, balance_map[denominator_name])
            )
        elif denominator["value"] <= 0:
            result[name] = FeatureValue.missing(f"{denominator_name} <= 0")
        else:
            result[name] = FeatureValue.ok(
                numerator / denominator["value"],
                net_income_ttm=numerator,
                denominator=denominator,
                net_income_quarters=ttm["net_income"]["quarters"],
            )

    if net_income is None or cfo is None:
        result["accruals_ratio"] = FeatureValue.missing(
            ttm["net_income"]["reason"] or ttm["cfo"]["reason"] or "TTM input missing"
        )
    elif assets is None:
        result["accruals_ratio"] = FeatureValue.missing(
            _missing_input("total_assets", balance_map["total_assets"])
        )
    elif assets["value"] <= 0:
        result["accruals_ratio"] = FeatureValue.missing("total_assets <= 0")
    else:
        result["accruals_ratio"] = FeatureValue.ok(
            (net_income - cfo) / assets["value"],
            net_income_ttm=net_income,
            cfo_ttm=cfo,
            total_assets=assets,
            net_income_quarters=ttm["net_income"]["quarters"],
            cfo_quarters=ttm["cfo"]["quarters"],
        )

    if revenue is None:
        result["asset_turnover_ttm"] = FeatureValue.missing(
            ttm["revenue"]["reason"] or "TTM revenue missing"
        )
    elif assets is None:
        result["asset_turnover_ttm"] = FeatureValue.missing(
            _missing_input("total_assets", balance_map["total_assets"])
        )
    elif assets["value"] <= 0:
        result["asset_turnover_ttm"] = FeatureValue.missing("total_assets <= 0")
    else:
        result["asset_turnover_ttm"] = FeatureValue.ok(
            revenue / assets["value"],
            revenue_ttm=revenue,
            total_assets=assets,
            revenue_quarters=ttm["revenue"]["quarters"],
        )

    if filings.empty:
        result["days_since_filing"] = FeatureValue.missing("no visible 10-K or 10-Q filing")
    else:
        latest = filings.sort_values("available_time").iloc[-1]
        available_time = _datetime(latest["available_time"])
        days = (as_of - available_time.date()).days
        result["days_since_filing"] = FeatureValue.ok(
            days,
            available_time=available_time,
            event_time=_day(latest["event_time"]),
            form=latest["form"],
            accession=(
                str(latest["field"]).split(":", 1)[1]
                if ":" in str(latest["field"])
                else None
            ),
        )

    for name in (
        "rev_ttm_growth_yoy", "rev_growth_yoy_q", "gross_margin_ttm", "op_margin_ttm",
        "net_margin_ttm", "op_margin_chg_yoy", "fcf_ttm_margin", "capex_intensity",
        "net_debt_to_ebitda", "debt_to_equity", "interest_coverage", "roe_ttm", "roa_ttm",
        "accruals_ratio", "asset_turnover_ttm", "days_since_filing",
    ):
        result.setdefault(name, FeatureValue.missing("feature calculation not configured"))
    return result, context


__all__ = ["FundamentalContext", "compute_fundamentals", "quarterly_flows"]
