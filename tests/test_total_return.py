"""Total-return index tests: fetch independence, splits, gaps (fixtures only, no network)."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timezone
from pathlib import Path

import pandas as pd
import pytest

from stockforecast.asof import AsOfPanel, LedgerView, total_return_index
from stockforecast.calendar_utils import grid_as_of
from stockforecast.features.service import FeatureService
from stockforecast.store import Store
from stockforecast.train.target import OK, PriceSeries, compute_target

TICKER = "FIXT"
DAYS = [value.date() for value in pd.bdate_range("2025-01-02", periods=320)]
DIVIDEND_INDEXES = (60, 125, 190, 250, 300)
DIVIDEND = 0.60


def _utc(day: date, hour: int = 21) -> datetime:
    return datetime.combine(day, time(hour), tzinfo=timezone.utc)


def _closes(scale: float = 100.0) -> list[float]:
    return [
        scale * math.exp(0.0006 * index + 0.03 * math.sin(index / 6.0))
        for index in range(len(DAYS))
    ]


def _yahoo_adj(closes: list[float], dividends: dict[int, float], fetch_index: int) -> list[float]:
    """yfinance-style adj_close as seen by a fetch on DAYS[fetch_index].

    Every close before an ex-date (that the fetch knows) is multiplied by
    (1 - dividend / close on the day before the ex-date).
    """
    adjusted = []
    for index, close in enumerate(closes):
        factor = 1.0
        for ex_index, amount in dividends.items():
            if index < ex_index <= fetch_index:
                factor *= 1.0 - amount / closes[ex_index - 1]
        adjusted.append(close * factor)
    return adjusted


def _row(scope, key, field, day, value, fetched):
    return {
        "scope": scope,
        "dataset": "price_daily",
        "key": key,
        "field": field,
        "event_time": day,
        "available_time": _utc(day),
        "value_num": value,
        "value_text": None,
        "source": "test_fixture",
        "fetched_at": fetched,
    }


def _rows(
    scope: str,
    key: str,
    closes: list[float],
    dividends: dict[int, float],
    fetch_index: int,
    indexes: range,
    splits: dict[int, float] | None = None,
    skip: set[int] = frozenset(),
) -> list[dict]:
    """Rows one fetch on DAYS[fetch_index] stores for ``indexes`` (adj on its own basis)."""
    fetched = _utc(DAYS[fetch_index], 23)
    adjusted = _yahoo_adj(closes, dividends, fetch_index)
    rows = []
    for index in indexes:
        if index in skip:
            continue
        day = DAYS[index]
        rows.append(_row(scope, key, "close", day, closes[index], fetched))
        rows.append(_row(scope, key, "adj_close", day, adjusted[index], fetched))
        if index in dividends:
            rows.append(_row(scope, key, "dividend", day, dividends[index], fetched))
        if splits and index in splits:
            rows.append(_row(scope, key, "split_ratio", day, splits[index], fetched))
    return rows


def _store(path: Path, ticker_rows: list[dict]) -> Store:
    store = Store(path)
    spy = _closes(400.0)
    rows = ticker_rows + _rows("global", "SPY", spy, {}, len(DAYS) - 1, range(len(DAYS)))
    store.write_observations(pd.DataFrame(rows, dtype=object), "fixture-run")
    return store


DIVIDENDS = {index: DIVIDEND for index in DIVIDEND_INDEXES}
LAST = len(DAYS) - 1
FETCH_BOUNDARY = 200  # first fetch ends 2025-10-09; the 2025-12-18 dividend comes after it
GRID_DATE = date(2025, 10, 3)  # base before the boundary, target week 2025-12-22..26 after
FEATURE_DATE = date(2025, 12, 26)  # ret_12w looks back to 2025-10-03, across both


def _features(store: Store, friday: date) -> dict:
    return FeatureService(store).compute(TICKER, grid_as_of(friday), "Technology").values


def _target(store: Store, friday: date) -> dict:
    latest = _utc(DAYS[LAST])
    spy = PriceSeries.from_panel(AsOfPanel(store, "global", "price_daily", "SPY"), latest)
    stock = PriceSeries.from_panel(
        AsOfPanel(store, "ticker", "price_daily", TICKER), latest, spy.trading_days()
    )
    return compute_target(friday, 12, stock, spy, None, latest)


# --------------------------------------------------------------------------- tests


def test_index_ratios_match_single_fetch_adj_close_within_a_tenth_of_a_percent(
    tmp_path: Path,
) -> None:
    closes = _closes()
    rows = _rows("ticker", TICKER, closes, DIVIDENDS, LAST, range(len(DAYS)))
    with _store(tmp_path / "single", rows) as store:
        index = total_return_index(store, "ticker", TICKER, _utc(DAYS[LAST]), DAYS[0], DAYS[LAST])
    adjusted = _yahoo_adj(closes, DIVIDENDS, LAST)
    width = 60  # 12 weeks of trading days
    worst = 0.0
    for start in range(len(DAYS) - width):
        end = start + width
        ratio = index.ratio(DAYS[start], DAYS[end])
        assert ratio.value is not None, ratio.reason
        worst = max(worst, abs(ratio.value / (adjusted[end] / adjusted[start]) - 1.0))
    print(f"max relative difference of 12-week ratios, index vs adj_close: {worst:.6%}")
    assert 0.0 < worst < 0.001


def test_two_fetches_with_a_dividend_between_equal_the_single_fetch(tmp_path: Path) -> None:
    closes = _closes()
    single_rows = _rows("ticker", TICKER, closes, DIVIDENDS, LAST, range(len(DAYS)))
    first = _rows("ticker", TICKER, closes, DIVIDENDS, FETCH_BOUNDARY, range(FETCH_BOUNDARY + 1))
    second = _rows("ticker", TICKER, closes, DIVIDENDS, LAST, range(FETCH_BOUNDARY + 1, LAST + 1))
    # The fixture really has two adj_close bases: a dividend after the first fetch.
    assert any(FETCH_BOUNDARY < ex <= LAST for ex in DIVIDEND_INDEXES)
    assert first[1]["value_num"] != single_rows[1]["value_num"]

    with _store(tmp_path / "single", single_rows) as store:
        single_target = _target(store, GRID_DATE)
        single_features = _features(store, FEATURE_DATE)
    with _store(tmp_path / "split", first + second) as store:
        split_target = _target(store, GRID_DATE)
        split_features = _features(store, FEATURE_DATE)

    assert single_target["label_status"] == split_target["label_status"] == OK
    assert split_target["y_total"] == pytest.approx(single_target["y_total"], rel=1e-12)
    assert split_target["y_excess"] == pytest.approx(single_target["y_excess"], rel=1e-12)
    for name in ("ret_12w", "ret_4w", "vol_63d", "rsi_14", "sma50_ratio", "beta_252d"):
        assert single_features[name].status == "OK", (name, single_features[name].reason)
        assert split_features[name].value == pytest.approx(
            single_features[name].value, rel=1e-12
        ), name


def test_split_between_two_fetches_has_no_jump_in_returns(tmp_path: Path) -> None:
    split_index, ratio = 230, 4.0
    fetch_one = split_index - 5
    new_basis = _closes()
    # Fetch one (before the split) stores the old share basis: quotes 4x higher.
    first = _rows(
        "ticker", TICKER, [value * ratio for value in new_basis], {}, fetch_one,
        range(fetch_one + 1),
    )
    second = _rows(
        "ticker", TICKER, new_basis, {}, LAST, range(fetch_one + 1, LAST + 1),
        splits={split_index: ratio},
    )
    single = _rows(
        "ticker", TICKER, new_basis, {}, LAST, range(len(DAYS)), splits={split_index: ratio}
    )
    friday = date(2025, 12, 12)  # ret_12w spans the fetch boundary and the split
    with _store(tmp_path / "two", first + second) as store:
        index = total_return_index(store, "ticker", TICKER, _utc(DAYS[LAST]), DAYS[0], DAYS[LAST])
        two_features = _features(store, friday)
        two_target = _target(store, date(2025, 9, 26))
    with _store(tmp_path / "one", single) as store:
        one_features = _features(store, friday)
        one_target = _target(store, date(2025, 9, 26))
    biggest = max(abs(value) for _, value, _ in index.log_returns() if value is not None)
    assert biggest < 0.02  # a 4-for-1 jump would be ln(4) = 1.39
    assert two_features["ret_12w"].status == "OK"
    assert two_features["ret_12w"].value == pytest.approx(one_features["ret_12w"].value)
    assert two_target["y_total"] == pytest.approx(one_target["y_total"])


def test_missing_trading_day_inside_window_is_null_with_reason(tmp_path: Path) -> None:
    hole = 290
    rows = _rows("ticker", TICKER, _closes(), DIVIDENDS, LAST, range(len(DAYS)), skip={hole})
    friday = date(2026, 3, 13)
    with _store(tmp_path / "hole", rows) as store:
        index = total_return_index(store, "ticker", TICKER, _utc(DAYS[LAST]), DAYS[0], DAYS[LAST])
        features = _features(store, friday)
        target = _target(store, date(2025, 12, 12))
        ledger = LedgerView(store, "ticker", "price_daily", TICKER)
    missing = DAYS[hole]
    across = index.ratio(DAYS[hole - 10], DAYS[hole + 5])
    assert across.value is None and str(missing) in str(across.reason)
    assert index.ratio(DAYS[hole + 1], DAYS[hole + 5]).value is not None
    assert features["ret_12w"].status == "MISSING" and features["ret_12w"].value is None
    assert str(missing) in features["ret_12w"].reason
    assert target["y_total"] is None and str(missing) in target["label_reason"]
    assert ledger.segments  # ledger was readable; the gap came from the SPY calendar
