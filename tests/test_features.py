"""Feature framework tests on clearly named temporary test fixtures (never the real store)."""

from __future__ import annotations

import json
import math
import shutil
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.asof import AsOfPanel, visible_observations
from stockforecast.features.fundamental import compute_fundamentals
from stockforecast.features.registry import (
    feature_registry,
    load_feature_config,
    load_fundamentals_map,
)
from stockforecast.features.service import FeatureService
from stockforecast.features.technical import compute_technical, price_frame
from stockforecast.features.types import GLOBAL_MODULES, TICKER_MODULES, FeatureValue
from stockforecast.features.valuation import dcf_features, market_cap_details
from stockforecast.store import Store

runner = CliRunner()
SETTINGS = load_feature_config()
REGISTRY = feature_registry(SETTINGS)
MAPPING = load_fundamentals_map()
FIXTURE_TICKER = "FIXT"
FETCHED_AT = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- helpers


def _utc(day: date, hour: int = 21) -> datetime:
    return datetime.combine(day, time(hour), tzinfo=timezone.utc)


def _row(scope, dataset, key, field, event, available, value=None, text=None):
    return {
        "scope": scope,
        "dataset": dataset,
        "key": key,
        "field": field,
        "event_time": event,
        "available_time": available,
        "value_num": value,
        "value_text": text,
        "source": "test_fixture",
        "fetched_at": max(available, FETCHED_AT),
    }


def _write(store: Store, rows: list[dict]) -> None:
    store.write_observations(pd.DataFrame(rows, dtype=object), "test-fixture-run")


def _trading_days(start: date, count: int) -> list[date]:
    return [value.date() for value in pd.bdate_range(start, periods=count)]


def _price_rows(
    key: str,
    days: list[date],
    adj: list[float],
    *,
    scope: str = "ticker",
    close: list[float] | None = None,
    dividends: dict[date, float] | None = None,
    splits: dict[date, float] | None = None,
    volume: list[float] | None = None,
) -> list[dict]:
    close = close or adj
    rows: list[dict] = []
    for index, day in enumerate(days):
        available = _utc(day)
        values = {
            "open": close[index],
            "high": close[index] * 1.01,
            "low": close[index] * 0.99,
            "close": close[index],
            "adj_close": adj[index],
            "volume": (volume or [1_000_000.0] * len(days))[index],
        }
        for field, value in values.items():
            rows.append(_row(scope, "price_daily", key, field, day, available, value))
        if dividends and day in dividends:
            rows.append(_row(scope, "price_daily", key, "dividend", day, available, dividends[day]))
        if splits and day in splits:
            rows.append(_row(scope, "price_daily", key, "split_ratio", day, available, splits[day]))
    return rows


def _frame(days: list[date], adj: list[float], **extra: list[float]) -> pd.DataFrame:
    # tr_index stands for the total-return index levels the service attaches.
    data = {"event_time": days, "tr_index": adj, "close": extra.pop("close", adj)}
    data.update(extra)
    return pd.DataFrame(data)


def _technical(prices: pd.DataFrame, spy: pd.DataFrame | None = None) -> dict[str, FeatureValue]:
    as_of = prices["event_time"].iloc[-1]
    return compute_technical(
        FIXTURE_TICKER,
        as_of,
        prices,
        spy if spy is not None else pd.DataFrame(),
        SETTINGS,
        REGISTRY,
    )


def _same(left: FeatureValue, right: FeatureValue) -> bool:
    if left.status != right.status or left.reason != right.reason:
        return False
    if left.value is None or right.value is None:
        return left.value is None and right.value is None
    if math.isnan(left.value) and math.isnan(right.value):
        return True
    return math.isclose(left.value, right.value, rel_tol=1e-9, abs_tol=1e-12)


# --------------------------------------------------------------------------- technical


def test_constant_series_gives_zero_volatility_and_undefined_rsi() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    result = _technical(_frame(days, [100.0] * 300))
    assert result["vol_21d"].status == "OK" and result["vol_21d"].value == 0.0
    assert result["ret_1w"].value == 0.0
    assert result["rsi_14"].status == "MISSING"
    assert result["rsi_14"].value is None
    assert "RSI undefined" in result["rsi_14"].reason


def test_linear_series_gives_exact_returns_and_sma_ratio() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    closes = [100.0 + index for index in range(300)]
    result = _technical(_frame(days, closes))
    # One calendar week back is exactly five business days back: 399 / 394 - 1.
    assert result["ret_1w"].value == pytest.approx(399 / 394 - 1)
    # Four weeks back = 20 business days back.
    assert result["ret_4w"].value == pytest.approx(399 / 379 - 1)
    # Mean of the last 50 closes (350..399) = 374.5.
    assert result["sma50_ratio"].value == pytest.approx(399 / 374.5 - 1)
    assert result["pos_in_52w_range"].value == pytest.approx(1.0)
    assert result["max_drawdown_126d"].value == 0.0


def test_alternating_series_volatility_matches_closed_form() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    closes = [100.0 if index % 2 == 0 else 110.0 for index in range(300)]
    result = _technical(_frame(days, closes))
    step = math.log(1.1)
    # Last 21 log returns: 11 of one sign and 10 of the other, |r| = ln(1.1).
    mean = step / 21
    variance = (21 * step**2 - 21 * mean**2) / 20
    assert result["vol_21d"].value == pytest.approx(math.sqrt(variance) * math.sqrt(252))


def test_rsi_hand_computed_with_exactly_fourteen_changes() -> None:
    days = _trading_days(date(2023, 1, 2), 15)
    changes = [1.0] * 10 + [-1.0] * 4
    closes = [100.0]
    for change in changes:
        closes.append(closes[-1] + change)
    result = _technical(_frame(days, closes))
    # avg gain = 10/14, avg loss = 4/14, RS = 2.5.
    assert result["rsi_14"].value == pytest.approx(100 - 100 / 3.5)


def test_beta_of_exactly_twice_spy_log_returns_is_two() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    spy_returns = [
        0.01 * math.sin(index * 0.7) + 0.002 * math.cos(index * 1.3) for index in range(300)
    ]
    spy, ticker = [400.0], [50.0]
    for value in spy_returns[1:]:
        spy.append(spy[-1] * math.exp(value))
        ticker.append(ticker[-1] * math.exp(2 * value))
    result = _technical(_frame(days, ticker), _frame(days, spy))
    assert result["beta_252d"].value == pytest.approx(2.0)
    assert result["corr_spy_126d"].value == pytest.approx(1.0)


def test_short_history_is_missing_with_precise_reason() -> None:
    days = _trading_days(date(2023, 1, 2), 190)
    result = _technical(_frame(days, [100.0 + index for index in range(190)]))
    assert result["sma200_ratio"].status == "MISSING"
    assert result["sma200_ratio"].reason == "need 200 trading days, have 190"
    assert result["ret_52w"].value is None


def test_rescaled_index_levels_leave_every_technical_feature_unchanged() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    adj = [100.0 + 10 * math.sin(index / 9) + index * 0.1 for index in range(300)]
    spy = _frame(days, [300.0 + 5 * math.cos(index / 7) for index in range(300)])
    close = [value * 1.03 for value in adj]
    before = _technical(_frame(days, adj, close=close), spy)
    # The index level has no meaning: rescaling every level changes no feature.
    rescaled = [value * 0.97 for value in adj]
    after = _technical(_frame(days, rescaled, close=close), spy)
    for name, spec in REGISTRY.items():
        if spec.module == "technical":
            assert _same(before[name], after[name]), name


def test_dividend_yield_uses_trailing_year_and_requires_full_window() -> None:
    days = _trading_days(date(2023, 1, 2), 300)
    paid = {days[index]: 0.25 for index in (10, 70, 130, 190, 250)}
    prices = _frame(days, [100.0] * 300)
    prices["dividend"] = [paid.get(day) for day in days]
    result = _technical(prices)
    window_start = days[-1] - timedelta(days=365)
    expected = sum(value for day, value in paid.items() if day > window_start) / 100.0
    assert result["dividend_yield_ttm"].value == pytest.approx(expected)
    short = _technical(_frame(days[-100:], [100.0] * 100))
    assert short["dividend_yield_ttm"].status == "MISSING"


# --------------------------------------------------------------------------- fundamentals


def _fact(tag, duration, end, value, accn, filed: datetime, start=None, form="10-Q", unit="USD"):
    metadata = {"unit": unit, "form": form, "accn": accn, "start": start and str(start)}
    return _row(
        "ticker",
        "edgar_fact",
        FIXTURE_TICKER,
        f"{tag}|{unit}|{duration}",
        end,
        filed,
        value,
        json.dumps(metadata),
    )


QUARTER_ENDS = {
    2022: [date(2022, 3, 31), date(2022, 6, 30), date(2022, 9, 30), date(2022, 12, 31)],
    2023: [date(2023, 3, 31), date(2023, 6, 30), date(2023, 9, 30), date(2023, 12, 31)],
    2024: [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31)],
}


def _filed(year: int, quarter: int) -> datetime:
    end = QUARTER_ENDS[year][quarter]
    return _utc(end + timedelta(days=60 if quarter == 3 else 35), 12)


def _fundamental_rows(
    *,
    revenue_tag_by_year: dict[int, str] | None = None,
    skip: set[tuple[int, int]] = frozenset(),
    shares: float = 1_000_000_000.0,
) -> list[dict]:
    """Calendar fiscal years; 10-Q Q1-Q3 with P3M and YTD, 10-K with P12M only."""
    revenue_tag_by_year = revenue_tag_by_year or {}
    quarter_items = {
        "revenue": lambda n: 1000.0 + 50 * n,
        "us-gaap:CostOfGoodsAndServicesSold": lambda n: 600.0 + 20 * n,
        "us-gaap:GrossProfit": lambda n: 400.0 + 30 * n,
        "us-gaap:OperatingIncomeLoss": lambda n: 250.0 + 10 * n,
        "us-gaap:NetIncomeLoss": lambda n: 200.0 + 8 * n,
        "us-gaap:InterestExpenseNonOperating": lambda n: 10.0,
    }
    ytd_only = {
        "us-gaap:NetCashProvidedByUsedInOperatingActivities": lambda n: 300.0 + 10 * n,
        "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment": lambda n: 50.0 + n,
        "us-gaap:DepreciationDepletionAndAmortization": lambda n: 40.0,
    }
    rows: list[dict] = []
    for year, ends in QUARTER_ENDS.items():
        start = date(year, 1, 1)
        cumulative: dict[str, float] = {}
        for quarter, end in enumerate(ends):
            if (year, quarter) in skip:
                continue
            n = (year - 2022) * 4 + quarter
            accn = f"FIXT-{year}-Q{quarter + 1}"
            filed = _filed(year, quarter)
            form = "10-K" if quarter == 3 else "10-Q"
            months = 3 * (quarter + 1)
            for item, formula in {**quarter_items, **ytd_only}.items():
                tag = (
                    revenue_tag_by_year.get(year, "us-gaap:Revenues") if item == "revenue" else item
                )
                value = formula(n)
                cumulative[tag] = cumulative.get(tag, 0.0) + value
                if quarter < 3 and (item in quarter_items or quarter == 0):
                    q_start = start if quarter == 0 else ends[quarter - 1] + timedelta(days=1)
                    rows.append(_fact(tag, "P3M", end, value, accn, filed, q_start, form))
                if quarter > 0:
                    rows.append(
                        _fact(tag, f"P{months}M", end, cumulative[tag], accn, filed, start, form)
                    )
            for tag, value in (
                ("us-gaap:Assets", 10_000.0),
                ("us-gaap:Liabilities", 6_000.0),
                ("us-gaap:StockholdersEquity", 4_000.0),
                ("us-gaap:CashAndCashEquivalentsAtCarryingValue", 1_500.0),
                ("us-gaap:LongTermDebtCurrent", 500.0),
                ("us-gaap:LongTermDebtNoncurrent", 2_500.0),
            ):
                rows.append(_fact(tag, "instant", end, value, accn, filed, None, form))
            rows.append(
                _fact(
                    "dei:EntityCommonStockSharesOutstanding",
                    "instant",
                    (filed - timedelta(days=5)).date(),
                    shares,
                    accn,
                    filed,
                    None,
                    form,
                    "shares",
                )
            )
            rows.append(
                _row(
                    "ticker",
                    "edgar_filing",
                    FIXTURE_TICKER,
                    f"{form}:{accn}",
                    end,
                    filed,
                    None,
                    json.dumps({"accession": accn}),
                )
            )
    return rows


def _fundamentals_at(store: Store, as_of: datetime):
    facts = AsOfPanel(store, "ticker", "edgar_fact", FIXTURE_TICKER).at(as_of)
    filings = AsOfPanel(store, "ticker", "edgar_filing", FIXTURE_TICKER).at(as_of)
    return compute_fundamentals(as_of.date(), facts, filings, MAPPING, SETTINGS["fundamental"])


def test_quarterly_flows_derive_q4_and_ytd_cash_flow_quarters(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(store, _fundamental_rows())
        values, context = _fundamentals_at(store, _utc(date(2025, 6, 1)))
    revenue = {row["end"]: row for row in context.quarters["revenue"]}
    q4 = revenue[date(2023, 12, 31)]
    assert q4["derived"] and q4["duration"] == "P12M-P9M"
    assert q4["value"] == pytest.approx(1000.0 + 50 * 7)
    assert q4["available_time"] == _filed(2023, 3).replace(tzinfo=None)
    cfo = {row["end"]: row for row in context.quarters["cfo"]}
    assert cfo[date(2024, 6, 30)]["duration"] == "P6M-P3M"
    assert cfo[date(2024, 6, 30)]["value"] == pytest.approx(300.0 + 10 * 9)
    # TTM revenue = sum of the four 2024 quarters (n = 8..11).
    assert context.ttm["revenue"]["value"] == pytest.approx(
        sum(1000.0 + 50 * n for n in range(8, 12))
    )
    prior = sum(1000.0 + 50 * n for n in range(4, 8))
    assert values["rev_ttm_growth_yoy"].value == pytest.approx(
        context.ttm["revenue"]["value"] / prior - 1
    )
    margin_now = sum(250.0 + 10 * n for n in range(8, 12)) / context.ttm["revenue"]["value"]
    margin_prior = sum(250.0 + 10 * n for n in range(4, 8)) / prior
    assert values["op_margin_chg_yoy"].value == pytest.approx((margin_now - margin_prior) * 100)


def test_q4_not_derived_until_annual_fact_is_visible(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(store, _fundamental_rows())
        _, context = _fundamentals_at(store, _filed(2024, 3) - timedelta(days=1))
    ends = [row["end"] for row in context.quarters["revenue"]]
    assert date(2024, 9, 30) in ends and date(2024, 12, 31) not in ends


def test_gap_quarter_makes_ttm_null_with_reason(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _write(store, _fundamental_rows(skip={(2024, 1)}))
        values, context = _fundamentals_at(store, _utc(date(2025, 6, 1)))
    assert context.ttm["revenue"]["value"] is None
    assert context.ttm["revenue"]["reason"] == "gap in quarterly series"
    assert values["gross_margin_ttm"].status == "MISSING"
    assert values["gross_margin_ttm"].reason == "gap in quarterly series"


def test_restated_quarter_is_visible_only_after_its_available_time(tmp_path: Path) -> None:
    restated_at = _utc(date(2025, 2, 10), 12)
    with Store(tmp_path / "data") as store:
        _write(store, _fundamental_rows())
        _write(
            store,
            [
                _fact(
                    "us-gaap:Revenues",
                    "P3M",
                    date(2024, 6, 30),
                    9999.0,
                    "FIXT-RESTATE",
                    restated_at,
                    date(2024, 4, 1),
                )
            ],
        )
        _, before = _fundamentals_at(store, restated_at - timedelta(hours=1))
        _, after = _fundamentals_at(store, restated_at + timedelta(hours=1))
    quarter = date(2024, 6, 30)
    before_value = {row["end"]: row["value"] for row in before.quarters["revenue"]}[quarter]
    after_value = {row["end"]: row["value"] for row in after.quarters["revenue"]}[quarter]
    assert before_value == pytest.approx(1000.0 + 50 * 9)
    assert after_value == 9999.0


def test_tag_fallback_when_company_switches_revenue_tag(tmp_path: Path) -> None:
    new_tag = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    with Store(tmp_path / "data") as store:
        _write(store, _fundamental_rows(revenue_tag_by_year={2024: new_tag}))
        values, context = _fundamentals_at(store, _utc(date(2025, 6, 1)))
    tags = {row["end"].year: row["tag"] for row in context.quarters["revenue"]}
    assert tags[2023] == "us-gaap:Revenues" and tags[2024] == new_tag
    assert values["rev_ttm_growth_yoy"].status == "OK"


# --------------------------------------------------------------------------- split handling


def _split_check(caps: list[float]) -> bool:
    return all(abs(right / left - 1) <= 0.05 for left, right in zip(caps, caps[1:]))


def test_ten_for_one_split_market_cap_is_continuous(tmp_path: Path) -> None:
    split_day = date(2024, 6, 10)
    days = _trading_days(date(2024, 5, 1), 50)
    # Raw quote is 500 before the split and ~50 after; the provider stores the
    # close split-adjusted to today (raw / 10 before the ex-date).
    raw = [
        500.0 + index * 0.1 if day < split_day else 50.0 + index * 0.01
        for index, day in enumerate(days)
    ]
    stored = [value / 10 if day < split_day else value for value, day in zip(raw, days)]
    pre_split_filing = _utc(date(2024, 5, 20), 12)
    post_split_filing = _utc(date(2024, 7, 1), 12)
    shares_rows = [
        _fact(
            "dei:EntityCommonStockSharesOutstanding",
            "instant",
            date(2024, 5, 15),
            100e6,
            "FIXT-PRE",
            pre_split_filing,
            None,
            "10-Q",
            "shares",
        ),
        _fact(
            "dei:EntityCommonStockSharesOutstanding",
            "instant",
            date(2024, 6, 25),
            1000e6,
            "FIXT-POST",
            post_split_filing,
            None,
            "10-Q",
            "shares",
        ),
    ]
    with Store(tmp_path / "data") as store:
        _write(store, _price_rows(FIXTURE_TICKER, days, stored, splits={split_day: 10.0}))
        _write(store, shares_rows)
        price_panel = AsOfPanel(store, "ticker", "price_daily", FIXTURE_TICKER)
        fact_panel = AsOfPanel(store, "ticker", "edgar_fact", FIXTURE_TICKER)
        corrected, naive, truth = [], [], []
        for index, day in enumerate(days):
            if day < date(2024, 5, 21):
                continue
            cutoff = _utc(day)
            visible = price_panel.at(cutoff)
            _, context = compute_fundamentals(
                day, fact_panel.at(cutoff), pd.DataFrame(), MAPPING, SETTINGS["fundamental"]
            )
            shares = context.balances["shares_outstanding"]
            details = market_cap_details(
                FIXTURE_TICKER,
                day,
                cutoff,
                price_frame(visible, day),
                price_panel.split_rescaling_rows(day),
                visible,
                shares,
            )
            corrected.append(details["value"])
            naive.append(details["close"] * shares["value"])
            truth.append(raw[index] * (100e6 if day < split_day else 1000e6))
    assert _split_check(corrected)
    assert all(math.isclose(left, right, rel_tol=1e-9) for left, right in zip(corrected, truth))
    # Without the share-basis correction the same continuity check fails.
    assert not _split_check(naive)


# --------------------------------------------------------------------------- DCF


def _dcf(fcf=100.0, growth=0.10, beta=1.0, dgs10=4.0, mcap=1000.0, age_days=1.0):
    as_of = _utc(date(2025, 6, 27))
    treasury = pd.DataFrame(
        [
            {
                "field": "DGS10",
                "event_time": date(2025, 6, 26),
                "available_time": as_of - timedelta(days=age_days),
                "value_num": dgs10,
            }
        ]
    )
    inputs = {
        "rev_ttm_growth_yoy": FeatureValue.ok(growth),
        "beta_252d": FeatureValue.ok(beta)
        if beta is not None
        else FeatureValue.missing("need 200 overlapping SPY returns, have 50"),
    }
    return dcf_features(
        fcf,
        None,
        None,
        mcap,
        "market capitalization missing",
        inputs,
        treasury,
        as_of.date(),
        as_of,
        SETTINGS["dcf"],
        {},
    )


def test_dcf_hand_computed_example() -> None:
    result = _dcf()
    # FCF0 = 100, g0 = 0.10, r = 0.04 + 1.0 x 0.05 = 0.09.
    # g = [0.10, 0.08125, 0.0625, 0.04375, 0.025]
    # FCF = [110, 118.9375, 126.37109375, 131.8998291..., 135.1973248...]
    # PV(FCF) sum = 479.9165653635; TV = 135.19732483 x 1.025 / 0.065 = 2131.9578146128
    # PV(TV) = 1385.6262979809; equity value = 1865.5428633444
    assert result["dcf_g0"].value == pytest.approx(0.10)
    assert result["dcf_r"].value == pytest.approx(0.09)
    assert result["dcf_to_mcap"].details["equity_value"] == pytest.approx(1865.542863344402)
    assert result["dcf_to_mcap"].value == pytest.approx(1.865542863344402)
    assert result["dcf_log_ratio"].value == pytest.approx(math.log(1.865542863344402))
    assert _dcf(growth=0.9)["dcf_g0"].value == pytest.approx(0.25)
    assert _dcf(beta=3.0)["dcf_r"].value == pytest.approx(0.04 + 1.8 * 0.05)


def test_dcf_null_cases() -> None:
    assert _dcf(fcf=-5.0)["dcf_to_mcap"].reason == "non-positive TTM FCF"
    tight = _dcf(dgs10=0.0, beta=0.6)  # r = 0.03, r - gT = 0.005
    assert tight["dcf_to_mcap"].status == "MISSING"
    assert tight["dcf_to_mcap"].reason.startswith("r - terminal growth")
    no_beta = _dcf(beta=None)
    assert (
        no_beta["dcf_r"].status == "MISSING" and "beta_252d unavailable" in no_beta["dcf_r"].reason
    )
    assert no_beta["dcf_to_mcap"].value is None
    stale = _dcf(age_days=10)
    assert stale["dcf_r"].status == "MISSING" and "DGS10 age" in stale["dcf_r"].reason


# --------------------------------------------------------------------------- full store fixture


AS_OF = _utc(date(2025, 6, 27))
FUTURE_SPLIT = date(2025, 9, 15)


def _full_fixture(store: Store) -> None:
    days = _trading_days(date(2023, 10, 2), 560)
    spy_returns = [
        0.008 * math.sin(index * 0.9) + 0.003 * math.cos(index * 0.37) for index in range(560)
    ]
    spy, ticker = [400.0], [100.0]
    for index, value in enumerate(spy_returns[1:], 1):
        spy.append(spy[-1] * math.exp(value))
        ticker.append(ticker[-1] * math.exp(1.2 * value + 0.004 * math.sin(index * 2.1)))
    dividends = {day: 0.24 for day in days[5::63]}
    _write(store, _price_rows("SPY", days, spy, scope="global"))
    _write(
        store,
        _price_rows(
            FIXTURE_TICKER,
            days,
            [value * 0.98 for value in ticker],
            close=ticker,
            dividends=dividends,
            splits={FUTURE_SPLIT: 2.0},
            volume=[1e6 + 1e4 * math.sin(index) for index in range(560)],
        ),
    )
    _write(
        store,
        [
            _row(
                "global",
                "fred_series",
                "DGS10",
                "DGS10",
                day,
                datetime.combine(day + timedelta(days=1), time(23, 59, 59), tzinfo=timezone.utc),
                4.0 + 0.01 * (index % 10),
            )
            for index, day in enumerate(days)
        ],
    )
    rows = _fundamental_rows(shares=50.0)
    # A 2025 filing that only becomes visible after the cutoff.
    rows.append(
        _fact(
            "us-gaap:Revenues",
            "P3M",
            date(2025, 3, 31),
            1700.0,
            "FIXT-2025-Q1",
            _utc(date(2025, 5, 5), 12),
            date(2025, 1, 1),
        )
    )
    rows.append(
        _fact(
            "us-gaap:Revenues",
            "P3M",
            date(2025, 6, 30),
            1800.0,
            "FIXT-2025-Q2",
            _utc(date(2025, 8, 5), 12),
            date(2025, 4, 1),
        )
    )
    _write(store, rows)
    # Extra tickers (for the cross-sectional layer) need history only up to shortly after AS_OF.
    short = [index for index, day in enumerate(days) if SHORT_START <= day <= SHORT_END]
    for scale, symbol in zip((1.1, 0.9), EXTRA_TICKERS):
        _write(
            store,
            _price_rows(
                symbol,
                [days[index] for index in short],
                [ticker[index] * scale * (1.0 + 0.001 * math.sin(index * scale)) for index in
                 short],
            ),
        )
        extra_rows = []
        for row in rows:
            copy = {**row, "key": symbol}
            if copy["value_num"] is not None:
                copy["value_num"] = copy["value_num"] * scale
            extra_rows.append(copy)
        _write(store, extra_rows)
    _global_fixture(store, days, spy)


EXTRA_TICKERS = ("FIXB", "FIXC")
SPF_DOC_VERIFIED = """# SPF mean-level column suffixes (test fixture)

| Suffix | Type | Period represented |
| --- | --- | --- |
| `1` | Historical value | The quarter before the survey quarter (`t−1`). |
| `2` | Forecast / nowcast | The current survey quarter (`t`). |
| `3` | Forecast | One quarter after the survey quarter (`t+1`). |
| `4` | Forecast | Two quarters after the survey quarter (`t+2`). |
"""
# (survey, deadline, release) - 2025Q3 is released after AS_OF and must not be used.
SPF_SURVEYS = (
    ("2025Q1", date(2025, 2, 11), date(2025, 2, 14)),
    ("2025Q2", date(2025, 5, 13), date(2025, 5, 16)),
    ("2025Q3", date(2025, 8, 12), date(2025, 8, 15)),
)


def _eod(day: date) -> datetime:
    return datetime.combine(day, time(23, 59, 59), tzinfo=timezone.utc)


def _month_starts(first: date, count: int) -> list[date]:
    return [
        date(first.year + (first.month - 1 + index) // 12, (first.month - 1 + index) % 12 + 1, 1)
        for index in range(count)
    ]


def _spf_rows(variable: str, survey: str, deadline: date, release: date, base: float) -> list[dict]:
    text = json.dumps({"survey": survey, "release_flag": None})
    return [
        _row(
            "global",
            "spf_mean_level",
            variable,
            f"{variable}:{variable}{suffix}",
            deadline,
            _eod(release),
            base + 0.1 * index,
            text,
        )
        for index, suffix in enumerate(["1", "2", "3", "4", "5", "6"])
    ]


SHORT_START, SHORT_END = date(2024, 5, 1), date(2025, 7, 31)


def _global_fixture(store: Store, days: list[date], spy: list[float]) -> None:
    """Macro, SEP, SPF, QQQ and sector-ETF rows on clearly named fixture series."""
    rows: list[dict] = []
    daily = {
        "DFF": 4.33, "DFEDTARU": 4.5, "DFEDTARL": 4.25, "DGS3MO": 4.4, "DGS2": 3.9,
        "T10Y2Y": 0.4, "T10Y3M": -0.1, "T5YIE": 2.3, "VIXCLS": 17.0, "DTWEXBGS": 120.0,
        "DCOILWTICO": 70.0, "DCOILBRENTEU": 74.0, "BAMLH0A0HYM2": 3.1,
    }
    recent = [day for day in days if date(2024, 9, 1) <= day <= date(2025, 7, 31)]
    for series_id, level in daily.items():
        for index, day in enumerate(days if series_id == "VIXCLS" else recent):
            value = level * (1.0 + 0.02 * math.sin(index * 0.3 + len(series_id)))
            if series_id in {"DFEDTARU", "DFEDTARL"}:
                value = level
            rows.append(
                _row("global", "fred_series", series_id, series_id, day,
                     _eod(day + timedelta(days=1)), value)
            )
    calendar = [date(2024, 6, 20) + timedelta(days=offset) for offset in range(410)]
    for series_id, level in (("USEPUINDXD", 150.0), ("WLEMUINDXD", 90.0)):
        for index, day in enumerate(calendar):
            rows.append(
                _row("global", "fred_series", series_id, series_id, day,
                     _eod(day + timedelta(days=1)), level + 20 * math.sin(index * 0.05))
            )
    monthly = {
        "CPIAUCSL": (300.0, 0.003), "CPILFESL": (310.0, 0.0025), "PCEPILFE": (120.0, 0.002),
        "UNRATE": (3.8, 0.004), "PAYEMS": (155000.0, 0.001), "INDPRO": (102.0, 0.001),
    }
    for series_id, (level, growth) in monthly.items():
        for index, event in enumerate(_month_starts(date(2022, 1, 1), 46)):
            available = _eod(event + timedelta(days=41))
            value = level * (1.0 + growth) ** index
            rows.append(
                _row("global", "fred_series", series_id, series_id, event, available, value)
            )
            # A later annual revision of every observation (a future vintage at AS_OF).
            rows.append(
                _row("global", "fred_series", series_id, series_id, event,
                     _eod(date(2026, 2, 13)), value * 1.001)
            )
    first_saturday = date(2023, 1, 7)
    for index in range(150):
        event = first_saturday + timedelta(days=7 * index)
        rows.append(
            _row("global", "fred_series", "ICSA", "ICSA", event, _eod(event + timedelta(days=5)),
                 220000.0 + 1000.0 * math.sin(index))
        )
    for index, event in enumerate(_month_starts(date(2022, 1, 1), 46)[::3]):
        rows.append(
            _row("global", "fred_series", "GDPC1", "GDPC1", event,
                 _eod(event + timedelta(days=120)), 22000.0 * 1.006 ** index)
        )
    sep = {
        # series: [(event_time, available day, value)]
        "FEDTARMD": [
            (date(2025, 1, 1), date(2024, 12, 18), 3.9),
            (date(2026, 1, 1), date(2024, 12, 18), 3.4),
            (date(2026, 1, 1), date(2025, 6, 18), 3.6),
            (date(2027, 1, 1), date(2025, 6, 18), 3.4),
            (date(2026, 1, 1), date(2025, 9, 17), 3.1),
        ],
        "FEDTARCTM": [(date(2025, 1, 1), date(2025, 6, 18), 3.9)],
        "FEDTARMDLR": [
            (date(2024, 12, 18), date(2024, 12, 18), 3.0),
            (date(2025, 6, 18), date(2025, 6, 18), 3.0),
            (date(2025, 9, 17), date(2025, 9, 17), 3.1),
        ],
        "FEDTARCTMLR": [(date(2025, 6, 18), date(2025, 6, 18), 3.0)],
    }
    for series_id, items in sep.items():
        for event, available, value in items:
            rows.append(
                _row("global", "fred_series", series_id, series_id, event, _eod(available), value)
            )
    for survey, deadline, release in SPF_SURVEYS:
        shift = {"2025Q1": 0.0, "2025Q2": 0.2, "2025Q3": 0.5}[survey]
        for variable, base in (("TBILL", 4.2), ("TBOND", 4.5), ("UNEMP", 4.1), ("RGDP", 23000.0)):
            rows.extend(_spf_rows(variable, survey, deadline, release, base + shift))
    _write(store, rows)
    short = [index for index, day in enumerate(days) if SHORT_START <= day <= SHORT_END]
    _write(
        store,
        _price_rows(
            "QQQ", [days[index] for index in short], [spy[index] * 1.1 for index in short],
            scope="global",
        ),
    )
    _write(
        store,
        _price_rows(
            "XLK",
            [days[index] for index in short],
            [spy[index] * (1.0 + 0.0005 * math.cos(index)) for index in short],
            scope="sector",
        ),
    )


@pytest.fixture(scope="module")
def full_fixture_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the full test-fixture store once; each test works on its own copy."""
    data_dir = tmp_path_factory.mktemp("fixture-template") / "data"
    with Store(data_dir) as store:
        _full_fixture(store)
    return data_dir / "store.duckdb"


def _copy_fixture(template: Path, tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    shutil.copy2(template, data_dir / "store.duckdb")
    return data_dir


def _settings_namespace(data_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(data_dir=data_dir, warmup_weeks=60, window_weeks=104),
        tickers=[SimpleNamespace(ticker=FIXTURE_TICKER, sector="Technology", sector_etf="XLK")],
    )


FIXTURE_TICKERS = [
    SimpleNamespace(ticker=symbol, sector="Technology", sector_etf="XLK")
    for symbol in (FIXTURE_TICKER, *EXTRA_TICKERS)
]


def _fixture_service(store: Store, doc: Path) -> FeatureService:
    service = FeatureService(store, spf_columns_doc=doc)
    service.settings["xs"] = {"min_universe": 3, "min_sector_size": 3}
    return service


def _every_feature(service: FeatureService, as_of: datetime) -> dict[str, FeatureValue]:
    base, xs = service.compute_cross_section(as_of, FIXTURE_TICKERS)
    return {
        **base[FIXTURE_TICKER],
        **service.compute_global(as_of).values,
        **xs[FIXTURE_TICKER],
    }


@pytest.fixture
def spf_doc(tmp_path: Path) -> Path:
    path = tmp_path / "spf_columns.md"
    path.write_text(SPF_DOC_VERIFIED, encoding="utf-8")
    return path


def test_future_poisoning_leaves_every_registered_feature_identical(
    tmp_path: Path, full_fixture_template: Path, spf_doc: Path
) -> None:
    """Generic leak test over ALL registered features: ticker, global, and xs."""
    with Store(_copy_fixture(full_fixture_template, tmp_path)) as store:
        before = _every_feature(_fixture_service(store, spf_doc), AS_OF)
        poison = store.poison_observations_after(AS_OF)
        after = _every_feature(_fixture_service(store, spf_doc), AS_OF)
    assert poison["poisoned_rows"] > 0 and poison["future_splits"] == 1
    assert set(before) == set(REGISTRY)
    assert {spec.module for spec in REGISTRY.values()} == {
        "technical", "fundamental", "valuation", "technical_rel", "macro", "fed", "market", "xs",
        "events", "news",
    }
    # events/news have their own fixtures (tests/test_events_news.py); this fixture
    # stores no filing/news ledger, so they are NULL here but still compared below.
    events_news = {
        name for name, spec in REGISTRY.items()
        if spec.module in {"events", "news"}
        or (spec.base_feature and REGISTRY[spec.base_feature].module in {"events", "news"})
    }
    not_ok = {
        name: value.reason
        for name, value in before.items()
        if value.status != "OK" and name not in events_news
    }
    assert not not_ok, not_ok
    for name in REGISTRY:
        assert _same(before[name], after[name]), name


def test_market_cap_undoes_future_split_rescaling(
    tmp_path: Path, full_fixture_template: Path
) -> None:
    with Store(_copy_fixture(full_fixture_template, tmp_path)) as store:
        values = FeatureService(store).compute(FIXTURE_TICKER, AS_OF, "Technology").values
    market_cap = values["log_market_cap"].details["market_cap"]
    assert market_cap["price_rescaling_factor"] == 2.0
    assert market_cap["value"] == pytest.approx(market_cap["close"] * 2.0 * 50.0)


def test_excluded_sector_skips_dcf(tmp_path: Path, full_fixture_template: Path) -> None:
    with Store(_copy_fixture(full_fixture_template, tmp_path)) as store:
        values = FeatureService(store).compute(FIXTURE_TICKER, AS_OF, "Financials").values
    for name in ("dcf_to_mcap", "dcf_log_ratio", "dcf_g0", "dcf_r"):
        assert values[name].reason == "DCF not meaningful for sector"


# --------------------------------------------------------------------------- AsOfPanel


def test_asof_panel_matches_visible_observations_with_revisions(tmp_path: Path) -> None:
    rows = []
    for index in range(30):
        event = date(2024, 1, 1) + timedelta(days=7 * index)
        for vintage in range(3):
            available = _utc(event + timedelta(days=3 + 20 * vintage))
            rows.append(
                _row(
                    "global",
                    "fred_series",
                    "REVISED",
                    "REVISED",
                    event,
                    available,
                    float(index * 10 + vintage),
                )
            )
            rows.append(
                _row(
                    "global",
                    "fred_series",
                    "REVISED",
                    "OTHER",
                    event,
                    available,
                    float(-index - vintage),
                )
            )
    with Store(tmp_path / "data") as store:
        _write(store, rows)
        panel = AsOfPanel(store, "global", "fred_series", "REVISED")
        prefixed = AsOfPanel(store, "global", "fred_series", "REVISED", field_prefix="REV")
        for offset in range(0, 260, 5):
            cutoff = _utc(date(2023, 12, 25) + timedelta(days=offset), 12)
            expected = visible_observations(
                store, cutoff, scope="global", dataset="fred_series", key="REVISED"
            )
            actual = panel.at(cutoff)
            pd.testing.assert_frame_equal(
                actual.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False
            )
            assert (pd.to_datetime(actual["available_time"]) <= cutoff.replace(tzinfo=None)).all()
            expected_prefixed = visible_observations(
                store,
                cutoff,
                scope="global",
                dataset="fred_series",
                key="REVISED",
                field_prefix="REV",
            )
            pd.testing.assert_frame_equal(
                prefixed.at(cutoff).reset_index(drop=True),
                expected_prefixed.reset_index(drop=True),
                check_dtype=False,
            )


# --------------------------------------------------------------------------- CLI


def test_feature_cli_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_fixture_template: Path
) -> None:
    data_dir = _copy_fixture(full_fixture_template, tmp_path)
    monkeypatch.setattr(cli, "load_settings", lambda: _settings_namespace(data_dir))

    listed = runner.invoke(cli.app, ["features", "list", "--module", "valuation"])
    assert listed.exit_code == 0, listed.stdout
    assert "dcf_log_ratio" in listed.stdout and "ret_1w" not in listed.stdout

    old_modules = (TICKER_MODULES | GLOBAL_MODULES) - {"events", "news"}
    ticker_count = sum(
        spec.module in TICKER_MODULES - {"events", "news"} for spec in REGISTRY.values()
    )
    global_count = sum(spec.module in GLOBAL_MODULES for spec in REGISTRY.values())
    xs_count = sum(spec.module == "xs" for spec in REGISTRY.values())
    modules_option = ["--modules", ",".join(sorted(old_modules))]
    built = runner.invoke(
        cli.app, ["features", "build", "--as-of", "2025-06-27", *modules_option]
    )
    assert built.exit_code == 0, built.stdout
    assert f"{FIXTURE_TICKER}: OK={ticker_count} MISSING=0" in built.stdout
    assert f"GLOBAL: OK={global_count} MISSING=0" in built.stdout
    rebuilt = runner.invoke(
        cli.app, ["features", "build", "--as-of", "2025-06-27", *modules_option]
    )
    assert rebuilt.exit_code == 0, rebuilt.stdout
    with Store(data_dir, read_only=True) as store:
        assert len(store.read_feature_values(ticker=FIXTURE_TICKER)) == ticker_count
        assert len(store.read_feature_values(ticker="*")) == global_count

    # One configured ticker: every xs feature is NULL because the universe is too small.
    built_xs = runner.invoke(cli.app, ["features", "build-xs"])
    assert built_xs.exit_code == 0, built_xs.stdout
    assert f"{FIXTURE_TICKER}: OK=0 MISSING={xs_count}" in built_xs.stdout
    assert "universe too small (n=1 < min_universe=20)" in built_xs.stdout

    shown_global = runner.invoke(cli.app, ["features", "show", "GLOBAL", "--last", "1"])
    assert shown_global.exit_code == 0, shown_global.stdout
    assert "cpi_yoy" in shown_global.stdout and "rsi_14" not in shown_global.stdout
    shown_with = runner.invoke(
        cli.app, ["features", "show", FIXTURE_TICKER, "--last", "1", "--with-global"]
    )
    assert shown_with.exit_code == 0, shown_with.stdout
    assert "rsi_14" in shown_with.stdout and "sep_ff_longrun" in shown_with.stdout

    shown = runner.invoke(
        cli.app,
        ["features", "show", FIXTURE_TICKER, "--last", "1", "--csv", str(tmp_path / "show.csv")],
    )
    assert shown.exit_code == 0, shown.stdout
    assert "rsi_14" in shown.stdout and (tmp_path / "show.csv").is_file()

    coverage = runner.invoke(cli.app, ["features", "coverage", "--module", "technical"])
    assert coverage.exit_code == 0, coverage.stdout
    assert "vol_21d | technical | 1 | 0 | 2025-06-27" in coverage.stdout
    coverage_all = runner.invoke(cli.app, ["features", "coverage"])
    assert "cpi_yoy | macro | 1 | 0 | 2025-06-27" in coverage_all.stdout
    assert "xs_rank__ret_4w | xs | 0 | 1 | NA | universe too small" in coverage_all.stdout

    for feature, expected in (
        ("cpi_yoy", "available_time"),
        ("sep_ff_cur_year_minus_now", "vintage_release_date"),
        ("spf_tbill_chg_1q", "2025Q2"),
        ("xs_rank__ret_4w", "universe too small"),
        ("rel_sector_ret_4w", "XLK"),
    ):
        result = runner.invoke(
            cli.app,
            ["features", "explain", FIXTURE_TICKER, "--date", "2025-06-27", "--feature", feature],
        )
        assert result.exit_code == 0, result.stdout
        assert expected in result.stdout, (feature, result.stdout)

    explained = runner.invoke(
        cli.app,
        [
            "features",
            "explain",
            FIXTURE_TICKER,
            "--date",
            "2025-06-27",
            "--feature",
            "dcf_log_ratio",
        ],
    )
    assert explained.exit_code == 0, explained.stdout
    assert "equity_value" in explained.stdout and "price_actual" in explained.stdout

    leak = runner.invoke(
        cli.app, ["features", "leak-check", FIXTURE_TICKER, "--date", "2025-06-27"]
    )
    assert leak.exit_code == 0, leak.stdout
    assert "Differences: []" in leak.stdout

    splits = runner.invoke(cli.app, ["features", "check-splits", FIXTURE_TICKER])
    assert splits.exit_code == 0, splits.stdout
    assert str(FUTURE_SPLIT) in splits.stdout
