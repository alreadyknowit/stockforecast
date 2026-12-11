"""Events (8-K / Form 4) and news (FinBERT tone, attention) feature tests.

Fixture stores only; no network, no torch (a fake scorer replaces FinBERT).
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.asof import LedgerView, NewsSentimentLookup
from stockforecast.calendar_utils import session_close_utc
from stockforecast.features.events import EventsCalculator, compute_events, item_groups
from stockforecast.features.news import compute_news, dedupe_items, relevance_pattern
from stockforecast.features.registry import feature_registry, load_feature_config
from stockforecast.features.sentiment import score_news
from stockforecast.features.service import FeatureService
from stockforecast.store import Store

runner = CliRunner()
SETTINGS = load_feature_config()
REGISTRY = feature_registry(SETTINGS)
MODEL_ID = SETTINGS["news"]["model_id"]
REVISION = SETTINGS["news"]["model_revision"]
EVENTS = sorted(name for name, spec in REGISTRY.items() if spec.module == "events")
NEWS = sorted(name for name, spec in REGISTRY.items() if spec.module == "news")


def _utc(day: date, hour: int = 21, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=timezone.utc)


def _row(dataset, key, field, event, available, value=1.0, text=None, scope="ticker"):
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
        "fetched_at": available,
    }


def _write(store: Store, rows: list[dict]) -> None:
    store.write_observations(pd.DataFrame(rows, dtype=object), "fixture-run")


def _filing(form: str, accession: str, available: datetime, items=(), event=None) -> dict:
    text = json.dumps({"accession": accession, "items": list(items)})
    return _row(
        "edgar_filing", "AAPL", f"{form}:{accession}", event or available.date(), available,
        text=text,
    )


def _ledger(store, dataset, key, start, end, status="OK", reason=None, scope="ticker"):
    store.record_coverage(scope, dataset, key, "fixture", start, end, status, reason, 0, "r")


def _sessions(start: date, end: date) -> list[date]:
    return [value.date() for value in pd.bdate_range(start, end)]


def _price_frame(days: list[date], as_of: datetime, scale: float) -> pd.DataFrame:
    visible = [day for day in days if _utc(day) <= as_of]
    return pd.DataFrame(
        {"event_time": visible, "tr_index": [scale + index for index, _ in enumerate(visible)]}
    )


# --------------------------------------------------------------------------- events


def _events_store(tmp_path: Path, rows: list[dict], ledger_parts=None) -> Store:
    store = Store(tmp_path / "data")
    if rows:
        _write(store, rows)
    for part in ledger_parts or [(date(2024, 1, 1), date(2026, 12, 31), "OK", None)]:
        _ledger(store, "edgar_filing", "AAPL", *part)
    _ledger(store, "price_daily", "SPY", date(2024, 1, 1), date(2026, 12, 31), scope="global")
    return store


def _events(store: Store, as_of: datetime, days: list[date] | None = None):
    days = days or _sessions(date(2025, 1, 1), date(2026, 12, 31))
    service = FeatureService(store)
    rows = service._panel("ticker", "edgar_filing", "AAPL").at(as_of)
    return EventsCalculator(
        "AAPL",
        as_of,
        rows,
        LedgerView(store, "ticker", "edgar_filing", "AAPL"),
        _price_frame(days, as_of, 100.0),
        _price_frame(days, as_of, 500.0),
        LedgerView(store, "global", "price_daily", "SPY"),
        SETTINGS,
    )


def test_zero_only_when_whole_window_is_ledger_ok(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 5, 15))
    with _events_store(tmp_path / "ok", []) as store:
        calc = _events(store, as_of)
        material = calc.count("8-K", 91, lambda f: "material" in f.groups)
        form4 = calc.count("4", 91)
    assert (material.status, material.value) == ("OK", 0.0)
    assert (form4.status, form4.value) == ("OK", 0.0)

    parts = [
        (date(2024, 1, 1), date(2026, 3, 31), "OK", None),
        (date(2026, 4, 1), date(2026, 4, 30), "MISSING", "fixture outage"),
        (date(2026, 5, 1), date(2026, 12, 31), "OK", None),
    ]
    with _events_store(tmp_path / "gap", [], parts) as store:
        values = compute_events(
            "AAPL", as_of, pd.DataFrame(), LedgerView(store, "ticker", "edgar_filing", "AAPL"),
            pd.DataFrame(), pd.DataFrame(), LedgerView(store, "global", "price_daily", "SPY"),
            SETTINGS, REGISTRY,
        )
    for name in ("count_8k_material_13w", "form4_count_13w", "exec_change_26w"):
        assert values[name].value is None and values[name].status == "MISSING"
        assert "MISSING 2026-04-01..2026-04-30" in values[name].reason, name


def test_amendments_excluded_and_items_grouped_from_config(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 6, 26))
    day = date(2026, 5, 4)
    rows = [
        _filing("8-K", "a1", _utc(day, 20), ["1.01", "9.01"], event=date(2025, 1, 1)),
        _filing("8-K/A", "a2", _utc(day + timedelta(days=1), 20), ["1.01", "4.02"]),
        _filing("8-K", "a3", _utc(day + timedelta(days=2), 20), ["5.02"]),
        _filing("8-K", "a4", _utc(day + timedelta(days=3), 20), ["4.02", "9.01"]),
        _filing("8-K", "a5", _utc(day + timedelta(days=4), 20), ["8.01", "9.01"]),
        _filing("4", "f1", _utc(day, 22)),
        _filing("4/A", "f2", _utc(day, 23)),
        # Accepted after as_of although its event_time is inside the window: invisible.
        _filing("8-K", "late", _utc(date(2026, 6, 27), 20), ["4.02"], event=date(2026, 6, 1)),
    ]
    assert item_groups(("4.02", "9.01"), SETTINGS["events"]) == ("material", "red_flag")
    assert item_groups(("2.02", "9.01"), SETTINGS["events"]) == ("earnings",)
    assert item_groups(("9.01", "5.07", "7.01", "8.01"), SETTINGS["events"]) == ()
    with _events_store(tmp_path, rows) as store:
        calc = _events(store, as_of)
        values = compute_events(
            "AAPL", as_of, FeatureService(store)._panel("ticker", "edgar_filing", "AAPL").at(as_of),
            calc.ledger, pd.DataFrame(), pd.DataFrame(), calc.spy_ledger, SETTINGS, REGISTRY,
        )
    assert values["count_8k_material_13w"].value == 2  # a1, a4 (a2 is an amendment)
    assert values["exec_change_26w"].value == 1
    assert values["red_flag_8k_52w"].value == 1
    assert values["form4_count_13w"].value == 1
    # Four non-amended 8-Ks in 91 days and in 365 days: 4 / (4 / 4) = 4.
    assert values["filing_8k_activity_ratio"].value == pytest.approx(4.0)
    assert values["form4_activity_ratio"].value == pytest.approx(4.0)


def _reaction(tmp_path: Path, filings: list[tuple[str, datetime]], as_of: datetime):
    rows = [_filing("8-K", accession, when, ["2.02", "9.01"]) for accession, when in filings]
    with _events_store(tmp_path, rows) as store:
        return _events(store, as_of).earnings_reaction()


@pytest.mark.parametrize(
    ("accepted", "d0", "d1", "d2"),
    [
        # Monday after the 16:00 New York close (21:00 UTC in November): next session.
        (_utc(date(2026, 11, 2), 21, 30), date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)),
        # Pre-market: the same day's session.
        (_utc(date(2026, 11, 2), 12), date(2026, 10, 30), date(2026, 11, 2), date(2026, 11, 3)),
        # Friday after close: Monday.
        (_utc(date(2026, 10, 30), 21, 30), date(2026, 10, 30), date(2026, 11, 2),
         date(2026, 11, 3)),
        # Summer (EDT): the close is 20:00 UTC, so 20:30 UTC is after the close.
        (_utc(date(2026, 7, 30), 20, 30), date(2026, 7, 30), date(2026, 7, 31), date(2026, 8, 3)),
    ],
)
def test_earnings_reaction_session_timing(tmp_path: Path, accepted, d0, d1, d2) -> None:
    value = _reaction(tmp_path, [("e1", accepted)], _utc(date(2026, 11, 6)))
    assert value.status == "OK", value.reason
    assert (value.details["d0"], value.details["d1"], value.details["d2"]) == (
        d0.isoformat(), d1.isoformat(), d2.isoformat()
    )
    prices = value.details["tr_index"]
    expected = math.log(prices["AAPL_tr_index_d2"] / prices["AAPL_tr_index_d0"]) - math.log(
        prices["SPY_tr_index_d2"] / prices["SPY_tr_index_d0"]
    )
    assert value.value == pytest.approx(expected)
    assert value.details["accession"] == "e1"


def test_session_close_is_dst_aware() -> None:
    assert session_close_utc(date(2026, 7, 30)).hour == 20
    assert session_close_utc(date(2026, 11, 2)).hour == 21


def test_earnings_reaction_uses_previous_event_until_d2_closes(tmp_path: Path) -> None:
    filings = [
        ("july", _utc(date(2026, 7, 30), 20, 30)),
        ("november", _utc(date(2026, 11, 2), 21, 30)),
    ]
    before = _reaction(tmp_path / "a", filings, _utc(date(2026, 11, 3), 21))
    assert before.status == "OK", before.reason
    assert before.details["accession"] == "july"
    assert (before.details["d0"], before.details["d2"]) == ("2026-07-30", "2026-08-03")
    assert before.details["skipped_events"][0]["accession"] == "november"
    after = _reaction(tmp_path / "b", filings, _utc(date(2026, 11, 4), 21))
    assert after.details["accession"] == "november"


def test_earnings_reaction_null_when_event_too_old(tmp_path: Path) -> None:
    value = _reaction(
        tmp_path, [("old", _utc(date(2026, 4, 30), 20, 30))], _utc(date(2026, 11, 6))
    )
    assert value.status == "MISSING" and "(> 120)" in value.reason


# --------------------------------------------------------------------------- news


def _news(news_id: str, available: datetime, headline: str, key: str = "AAPL") -> dict:
    text = json.dumps({"headline": headline, "id": news_id})
    return _row("news_company", key, f"headline:{news_id}", available.date(), available, text=text)


def test_relevance_is_whole_word_and_uses_aliases() -> None:
    apple = relevance_pattern("AAPL", ["Apple"])
    assert apple.search("Apple's iPhone sales beat")
    assert apple.search("AAPL gains") and apple.search("$AAPL gains")
    assert not apple.search("aapl gains")
    assert not apple.search("Applebee's opens new stores")
    assert not apple.search("Pineapple prices jump")
    jnj = relevance_pattern("JNJ", ["Johnson & Johnson", "J&J"])
    assert jnj.search("J&J talc ruling") and jnj.search("johnson & johnson earnings")
    assert not relevance_pattern("XOM", []).search("Exxon output rises")


def test_ticker_relevance_is_case_sensitive() -> None:
    deere = relevance_pattern("DE", ["Deere"])
    assert not deere.search("Banco de Chile reports profit")
    assert deere.search("Deere (DE) beats estimates")
    assert deere.search("$DE rallies") and deere.search("deere cuts outlook")


def test_dedupe_identical_headlines_within_three_days_keeps_earliest() -> None:
    base = pd.Timestamp("2026-03-01 10:00")
    items = pd.DataFrame(
        {
            "news_id": ["1", "2", "3", "4"],
            "available_time": [
                base, base + pd.Timedelta(days=1), base + pd.Timedelta(days=4),
                base + pd.Timedelta(hours=1),
            ],
            "headline": ["Apple  Beats", "apple beats", "Apple beats", "Other story"],
        }
    )
    kept = dedupe_items(items, 3)
    assert list(kept["news_id"]) == ["1", "4", "3"]


class FakeScorer:
    model_id = MODEL_ID
    model_revision = REVISION

    def __init__(self) -> None:
        self.calls = 0

    def score(self, texts: list[str]) -> list[tuple[float, float, float]]:
        self.calls += len(texts)
        result = []
        for text in texts:
            positive = 0.8 if "beats" in text else 0.1
            negative = 0.7 if "falls" in text else 0.1
            result.append((positive, negative, 1.0 - positive - negative))
        return result


def _news_store(tmp_path: Path, first: date, days: int, ledger_start: date) -> Store:
    store = Store(tmp_path / "data")
    rows = []
    for index in range(days):
        day = first + timedelta(days=index)
        verb = "beats" if index % 3 else "falls"
        rows.append(_news(f"r{index}", _utc(day, 14), f"Apple {verb} estimate number {index}"))
        rows.append(_news(f"o{index}", _utc(day, 15), f"Market wrap number {index}"))
    _write(store, rows)
    _ledger(store, "news_company", "AAPL", ledger_start, date(2026, 12, 31))
    return store


def _news_values(store: Store, as_of: datetime) -> dict:
    service = FeatureService(store)
    return compute_news(
        "AAPL",
        as_of,
        service._panel("ticker", "news_company", "AAPL").at(as_of),
        LedgerView(store, "ticker", "news_company", "AAPL"),
        NewsSentimentLookup(store, "AAPL", REVISION),
        ["Apple"],
        SETTINGS,
        REGISTRY,
    )


def test_news_history_start_blocks_windows_that_start_earlier(tmp_path: Path) -> None:
    with _news_store(tmp_path, date(2025, 12, 11), 30, date(2025, 11, 28)) as store:
        score_news(store, "AAPL", FakeScorer(), SETTINGS)
        values = _news_values(store, _utc(date(2026, 1, 2)))
    tone = values["news_tone_4w"]
    assert tone.status == "MISSING"
    assert tone.reason == "window starts 2025-12-05, news history starts 2025-12-11"
    assert values["news_count_1w"].status == "OK" and values["news_count_1w"].value == 14
    assert values["news_tone_1w"].status == "OK"
    with Store(tmp_path / "empty") as store:
        _ledger(store, "news_company", "AAPL", date(2025, 1, 1), date(2026, 12, 31))
        empty = _news_values(store, _utc(date(2026, 1, 2)))
    assert empty["news_count_1w"].reason == "no news history visible"


def test_news_features_hand_checked_and_unscored_items_make_tone_null(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 6, 26))
    with _news_store(tmp_path, date(2026, 1, 1), 200, date(2025, 12, 1)) as store:
        unscored = _news_values(store, as_of)
        assert unscored["news_tone_4w"].reason == (
            "28 headlines not scored; run features score-news"
        )
        assert unscored["news_count_1w"].status == "OK"
        scorer = FakeScorer()
        first = score_news(store, "AAPL", scorer, SETTINGS)
        second = score_news(store, "AAPL", scorer, SETTINGS)
        values = _news_values(store, as_of)
    assert first.items_scored == 400 and second.items_scored == 0 and scorer.calls == 400
    window = [(as_of - timedelta(days=offset)).date() for offset in range(28)]
    tones = [
        (0.8 - 0.1) if (day - date(2026, 1, 1)).days % 3 else (0.1 - 0.7) for day in window
    ]
    assert values["news_count_1w"].value == 14
    assert values["news_relevant_share_4w"].value == pytest.approx(0.5)
    assert values["news_tone_4w"].value == pytest.approx(sum(tones) / len(tones))
    assert values["news_neg_share_4w"].value == pytest.approx(
        sum(1 for tone in tones if tone < 0) / len(tones)
    )
    assert values["news_volume_ratio_1w_13w"].value == pytest.approx(14 / (182 / 13))
    assert values["news_tone_chg_1w_13w"].status == "OK"
    assert len(values["news_tone_4w"].details["most_extreme_relevant_headlines"]) == 10


def test_truncated_day_nulls_counts_and_shares_but_not_tone(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 6, 26))
    with _news_store(tmp_path, date(2026, 1, 1), 200, date(2025, 12, 1)) as store:
        score_news(store, "AAPL", FakeScorer(), SETTINGS)
        reason = "provider returned 250 items, the per-request maximum; the day is incomplete"
        # Inside the 4-week and 13-week windows, outside the 1-week window.
        _ledger(store, "news_company", "AAPL", date(2026, 6, 10), date(2026, 6, 10),
                "TRUNCATED", reason)
        values = _news_values(store, as_of)
    note = f"window contains TRUNCATED day(s) for AAPL: 2026-06-10 ({reason})"
    assert values["news_relevant_share_4w"].status == "MISSING"
    assert values["news_relevant_share_4w"].reason == note
    assert values["news_volume_ratio_1w_13w"].status == "MISSING"
    assert values["news_volume_ratio_1w_13w"].reason == note
    # The 1-week window has no TRUNCATED day, so the count stays computed.
    assert values["news_count_1w"].status == "OK" and values["news_count_1w"].value == 14
    for name in ("news_tone_4w", "news_neg_share_4w", "news_tone_chg_1w_13w"):
        assert values[name].status == "OK", name
        assert values[name].details["truncation"] == note
    assert "truncation" not in values["news_tone_1w"].details


def test_truncated_day_in_the_short_window_nulls_the_count(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 6, 26))
    with _news_store(tmp_path, date(2026, 1, 1), 200, date(2025, 12, 1)) as store:
        score_news(store, "AAPL", FakeScorer(), SETTINGS)
        _ledger(store, "news_company", "AAPL", date(2026, 6, 24), date(2026, 6, 24),
                "TRUNCATED", "provider returned 250 items")
        values = _news_values(store, as_of)
    assert values["news_count_1w"].status == "MISSING"
    assert "TRUNCATED day(s) for AAPL: 2026-06-24" in values["news_count_1w"].reason
    assert values["news_tone_1w"].status == "OK"
    assert "2026-06-24" in values["news_tone_1w"].details["truncation"]


# --------------------------------------------------------------------------- leak check


def _leak_fixture(store: Store) -> None:
    days = _sessions(date(2025, 6, 2), date(2026, 12, 31))
    rows = []
    for index, day in enumerate(days):
        for key, scope, base in (("AAPL", "ticker", 100.0), ("SPY", "global", 500.0)):
            value = base * (1 + 0.001 * math.sin(index))
            rows.append(_row("price_daily", key, "adj_close", day, _utc(day), value, scope=scope))
            rows.append(_row("price_daily", key, "close", day, _utc(day), value, scope=scope))
    for quarter, day in enumerate([date(2025, 10, 30), date(2026, 1, 29), date(2026, 4, 30),
                                   date(2026, 7, 30), date(2026, 10, 29)]):
        rows.append(_filing("8-K", f"earn{quarter}", _utc(day, 20, 30), ["2.02", "9.01"]))
        rows.append(_filing("8-K", f"mat{quarter}", _utc(day + timedelta(days=9), 21), ["1.01"]))
        for offset in range(0, 60, 6):
            rows.append(_filing("4", f"f{quarter}-{offset}", _utc(day + timedelta(days=offset))))
    _write(store, rows)
    _ledger(store, "edgar_filing", "AAPL", date(2024, 1, 1), date(2026, 12, 31))
    _ledger(store, "price_daily", "SPY", date(2025, 6, 2), date(2026, 12, 31), scope="global")
    _ledger(store, "price_daily", "AAPL", date(2025, 6, 2), date(2026, 12, 31))
    news = []
    for index in range(330):
        day = date(2026, 1, 1) + timedelta(days=index)
        verb = "beats" if index % 3 else "falls"
        news.append(_news(f"r{index}", _utc(day, 14), f"Apple {verb} estimate number {index}"))
        news.append(_news(f"o{index}", _utc(day, 15), f"Market wrap number {index}"))
    _write(store, news)
    _ledger(store, "news_company", "AAPL", date(2025, 12, 1), date(2026, 12, 31))
    score_news(store, "AAPL", FakeScorer(), SETTINGS, now=_utc(date(2026, 12, 31)))


def test_leak_check_poisoning_leaves_events_and_news_identical(tmp_path: Path) -> None:
    as_of = _utc(date(2026, 6, 26))
    with Store(tmp_path / "data") as store:
        _leak_fixture(store)
        before = FeatureService(store).compute("AAPL", as_of, "Technology", aliases=["Apple"])
        store.poison_observations_after(as_of)
        poison = store.poison_events_and_news_after(
            as_of, items=cli.LEAK_CHECK_FILING_ITEMS, headline=cli.LEAK_CHECK_HEADLINE
        )
        after = FeatureService(store).compute("AAPL", as_of, "Technology", aliases=["Apple"])
    assert poison["future_filings_rewritten"] > 0 and poison["future_headlines_rewritten"] > 0
    assert poison["synthetic_future_rows"] == 3 and poison["future_sentiment_rows_changed"] > 0
    not_ok = {
        name: before.values[name].reason
        for name in EVENTS + NEWS
        if before.values[name].status != "OK"
    }
    assert not not_ok, not_ok
    for name in EVENTS + NEWS:
        left, right = before.values[name], after.values[name]
        assert (left.status, left.reason) == (right.status, right.reason), name
        assert left.value == pytest.approx(right.value, rel=1e-12, abs=1e-12), name


# --------------------------------------------------------------------------- CLI


def test_events_and_news_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    with Store(data_dir) as store:
        _leak_fixture(store)
        _write(store, [_filing("8-K/A", "amend1", _utc(date(2026, 5, 5)), ["5.02"])])
        store.connection.execute("DELETE FROM news_sentiment WHERE news_id LIKE 'o%'")
    tickers = [SimpleNamespace(ticker="AAPL", sector="Technology", sector_etf="XLK",
                               aliases=["Apple"])]
    monkeypatch.setattr(
        cli, "load_settings",
        lambda: SimpleNamespace(settings=SimpleNamespace(data_dir=data_dir), tickers=tickers),
    )
    scorer = FakeScorer()
    monkeypatch.setattr(cli, "_news_scorer", lambda *args: scorer)

    first = runner.invoke(cli.app, ["features", "score-news", "--tickers", "AAPL"])
    assert first.exit_code == 0, first.stdout
    assert "AAPL: items scored: 330" in first.stdout and REVISION in first.stdout
    second = runner.invoke(cli.app, ["features", "score-news", "--tickers", "AAPL"])
    assert second.exit_code == 0, second.stdout
    assert "AAPL: items scored: 0" in second.stdout and scorer.calls == 330

    shown = runner.invoke(cli.app, ["features", "events-show", "AAPL", "--since", "2026-05-01"])
    assert shown.exit_code == 0, shown.stdout
    assert "8-K/A | amend1 | 5.02 | leadership | no (amendment)" in shown.stdout
    assert "2.02,9.01 | earnings | yes" in shown.stdout
    assert "Form 4 filings per quarter" in shown.stdout

    explained = runner.invoke(
        cli.app,
        ["features", "explain", "AAPL", "--date", "2026-06-26", "--feature",
         "earnings_reaction_abn"],
    )
    assert explained.exit_code == 0, explained.stdout
    for text in ("earn2", "'d0': '2026-04-30'", "'d1': '2026-05-01'", "'d2': '2026-05-04'",
                 "AAPL_tr_index_d0", "SPY_tr_index_d2"):
        assert text in explained.stdout, text
    news = runner.invoke(
        cli.app, ["features", "explain", "AAPL", "--date", "2026-06-26", "--feature",
                  "news_tone_4w"],
    )
    assert news.exit_code == 0, news.stdout
    for text in ("Status: OK", "news_history_start", "ledger_status", "after_dedupe",
                 "most_extreme_relevant_headlines"):
        assert text in news.stdout, text


# --------------------------------------------------------------------------- asof accessors


def test_ledger_view_window_reason_names_each_uncovered_range(tmp_path: Path) -> None:
    with Store(tmp_path / "data") as store:
        _ledger(store, "news_company", "AAPL", date(2026, 1, 1), date(2026, 1, 31))
        _ledger(store, "news_company", "AAPL", date(2026, 2, 1), date(2026, 2, 10), "ERROR",
                "HTTP 500")
        view = LedgerView(store, "ticker", "news_company", "AAPL")
    assert view.window_reason(date(2026, 1, 5), date(2026, 1, 31)) is None
    reason = view.window_reason(date(2026, 1, 20), date(2026, 2, 20))
    assert "ERROR 2026-02-01..2026-02-10 (HTTP 500)" in reason
    assert "NEVER_ATTEMPTED 2026-02-11..2026-02-20" in reason


def test_news_items_to_score_respects_availability_and_revision(tmp_path: Path) -> None:
    from stockforecast.asof import news_items_to_score

    with Store(tmp_path / "data") as store:
        _write(store, [
            _news("1", _utc(date(2026, 3, 1)), "Apple beats"),
            _news("2", _utc(date(2026, 3, 5)), "Apple falls"),
        ])
        early = news_items_to_score(store, "AAPL", REVISION, _utc(date(2026, 3, 2)))
        assert list(early["news_id"]) == ["1"]
        score_news(store, "AAPL", FakeScorer(), SETTINGS, now=_utc(date(2026, 3, 2)))
        later = news_items_to_score(store, "AAPL", REVISION, _utc(date(2026, 3, 6)))
        other = news_items_to_score(store, "AAPL", "other-revision", _utc(date(2026, 3, 6)))
    assert list(later["news_id"]) == ["2"]
    assert list(other["news_id"]) == ["1", "2"]


@pytest.mark.live
def test_finbert_scorer_live() -> None:
    from stockforecast.features.sentiment import FinbertScorer

    scorer = FinbertScorer(MODEL_ID, REVISION, batch_size=2)
    good, bad = scorer.score(["Apple profit soars to record", "Apple shares plunge on probe"])
    assert sum(good) == pytest.approx(1.0) and good[0] > good[1]
    assert bad[1] > bad[0]
