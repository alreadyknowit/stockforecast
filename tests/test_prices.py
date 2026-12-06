from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.ingest.prices import (
    NORMALIZED_COLUMNS,
    TiingoPriceClient,
    TiingoRateLimitError,
    YahooPriceClient,
    fetch_prices,
)
from stockforecast.store import Store

runner = CliRunner()
START = date(2025, 1, 1)
END = date(2025, 1, 10)


def bars(*days: date, null_dates: set[date] | None = None) -> pd.DataFrame:
    null_dates = null_dates or set()
    rows = []
    for index, day in enumerate(days):
        row = {
            "event_time": day,
            "open": 100.0 + index,
            "high": 102.0 + index,
            "low": 99.0 + index,
            "close": 101.0 + index,
            "adj_close": 100.5 + index,
            "volume": 1000 + index,
            "dividend": 0.0,
            "split_ratio": 0.0,
        }
        if day in null_dates:
            row["close"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)


class FakeClient:
    def __init__(self, response, source: str = "yfinance"):
        self.response = response
        self.source = source
        self.calls = []

    def fetch_daily(self, symbol, start, end):
        self.calls.append((symbol, start, end))
        if isinstance(self.response, Exception):
            raise self.response
        if callable(self.response):
            result = self.response(len(self.calls))
        else:
            result = self.response
        return result.copy(), {"source": self.source}


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=NORMALIZED_COLUMNS)


def test_successful_fetch_stores_point_in_time_fields_and_event_only_rows(tmp_path) -> None:
    days = (date(2025, 1, 2), date(2025, 1, 3))
    frame = bars(*days)
    frame.loc[0, "dividend"] = 0.25
    frame.loc[1, "split_ratio"] = 2.0
    yahoo = FakeClient(frame)
    with Store(tmp_path / "data") as store:
        summaries = fetch_prices(
            store, [("ticker", "AAPL")], days[0], END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        observations = store.query_observations(scope="ticker", dataset="price_daily", key="AAPL")
        coverage = store.coverage_report(scope="ticker", dataset="price_daily", key="AAPL")

    assert len(yahoo.calls) == 1
    assert summaries[0].rows_written == 14
    assert set(observations["field"]) == {
        "open", "high", "low", "close", "adj_close", "volume", "dividend", "split_ratio"
    }
    assert observations.loc[
        (observations["event_time"] == pd.Timestamp(days[0]))
        & (observations["field"] == "close"),
        "available_time",
    ].iloc[0] == pd.Timestamp("2025-01-02T21:00:00Z").tz_localize(None)
    assert observations.loc[observations["field"] == "dividend", "event_time"].tolist() == [
        pd.Timestamp(days[0])
    ]
    assert observations.loc[
        observations["field"] == "split_ratio", "event_time"
    ].tolist() == [pd.Timestamp(days[1])]
    okay = coverage[coverage["status"] == "OK"].iloc[0]
    assert okay["row_count"] == 2


def test_second_identical_run_fetches_nothing(tmp_path) -> None:
    yahoo = FakeClient(bars(date(2025, 1, 2), date(2025, 1, 3)))
    with Store(tmp_path / "data") as store:
        first = fetch_prices(
            store, [("ticker", "AAPL")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        second = fetch_prices(
            store, [("ticker", "AAPL")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )

    assert first[0].rows_written == 12
    assert second[0].nothing_to_fetch
    assert len(yahoo.calls) == 1


def test_recent_listing_records_earlier_missing_and_covered_rows(tmp_path) -> None:
    yahoo = FakeClient(bars(date(2025, 1, 3), date(2025, 1, 6)))
    with Store(tmp_path / "data") as store:
        fetch_prices(
            store, [("ticker", "IPO")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        coverage = store.coverage_report(scope="ticker", dataset="price_daily", key="IPO")

    missing = coverage[coverage["status"] == "MISSING"].iloc[0]
    okay = coverage[coverage["status"] == "OK"].iloc[0]
    assert missing["range_start"] == START
    assert missing["range_end"] == date(2025, 1, 2)
    assert missing["reasons"] == "no price history before 2025-01-03"
    assert okay["range_start"] == date(2025, 1, 3)
    assert okay["range_end"] == END
    assert okay["row_count"] == 2


def test_empty_result_is_missing_and_is_only_retried_on_request(tmp_path) -> None:
    yahoo = FakeClient(empty_bars())
    with Store(tmp_path / "data") as store:
        first = fetch_prices(
            store, [("ticker", "NONE")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        default_retry = fetch_prices(
            store, [("ticker", "NONE")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        explicit_retry = fetch_prices(
            store, [("ticker", "NONE")], START, END,
            retry_missing=True, yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        coverage = store.coverage_report(scope="ticker", dataset="price_daily", key="NONE")

    assert "provider returned no data" in first[0].missing[0]
    assert default_retry[0].nothing_to_fetch
    assert explicit_retry[0].missing
    assert len(yahoo.calls) == 2
    assert set(coverage["status"]) == {"MISSING"}


def test_error_retries_on_next_run(tmp_path) -> None:
    def response(call: int):
        if call <= 4:
            raise RuntimeError("upstream unavailable")
        return bars(date(2025, 1, 2))

    yahoo = FakeClient(response)
    with Store(tmp_path / "data") as store:
        first = fetch_prices(
            store, [("ticker", "AAPL")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )
        second = fetch_prices(
            store, [("ticker", "AAPL")], START, END,
            yahoo_client=yahoo, sleep=lambda _seconds: None,
        )

    assert "upstream unavailable" in first[0].errors[0]
    assert second[0].rows_written == 6
    assert len(yahoo.calls) == 5


def test_tiingo_fallback_stores_tiingo_as_coverage_source(tmp_path) -> None:
    yahoo = FakeClient(RuntimeError("Yahoo unavailable"))
    tiingo = FakeClient(bars(date(2025, 1, 2)), source="tiingo")
    with Store(tmp_path / "data") as store:
        summaries = fetch_prices(
            store, [("global", "SPY")], START, END,
            tiingo_api_key="token", yahoo_client=yahoo, tiingo_client=tiingo,
            sleep=lambda _seconds: None,
        )
        coverage = store.coverage_report(scope="global", dataset="price_daily", key="SPY")

    assert summaries[0].rows_written == 6
    assert len(yahoo.calls) == 4
    assert len(tiingo.calls) == 1
    assert coverage.loc[0, "source"] == "tiingo"


def test_tiingo_429_stops_fallback_for_remainder_of_run(tmp_path) -> None:
    yahoo = FakeClient(RuntimeError("Yahoo unavailable"))
    tiingo = FakeClient(TiingoRateLimitError("Tiingo rate limit reached"), source="tiingo")
    with Store(tmp_path / "data") as store:
        summaries = fetch_prices(
            store,
            [("global", "SPY"), ("global", "QQQ")],
            START,
            END,
            tiingo_api_key="token",
            yahoo_client=yahoo,
            tiingo_client=tiingo,
            sleep=lambda _seconds: None,
        )
        report = store.coverage_report(dataset="price_daily", status="ERROR")

    assert len(tiingo.calls) == 1
    assert "Tiingo rate limit" in summaries[0].errors[0]
    assert len(report) == 2


def test_null_provider_rows_are_not_stored_and_are_missing(tmp_path) -> None:
    null_day = date(2025, 1, 3)
    frame = bars(date(2025, 1, 2), null_day, date(2025, 1, 6), null_dates={null_day})
    with Store(tmp_path / "data") as store:
        fetch_prices(
            store, [("ticker", "AAPL")], date(2025, 1, 2), END,
            yahoo_client=FakeClient(frame), sleep=lambda _seconds: None,
        )
        observations = store.query_observations(scope="ticker", dataset="price_daily", key="AAPL")
        coverage = store.coverage_report(scope="ticker", dataset="price_daily", key="AAPL")

    assert null_day not in {pd.Timestamp(value).date() for value in observations["event_time"]}
    missing = coverage[coverage["status"] == "MISSING"].iloc[0]
    assert missing["range_start"] == null_day
    assert missing["range_end"] == null_day
    assert missing["reasons"] == "provider returned null values"


def test_tiingo_429_response_is_explicit_and_does_not_retry() -> None:
    class Response:
        status_code = 429
        text = "Too many requests"

        def raise_for_status(self):
            raise AssertionError("429 should be handled before HTTP status")

    class Session:
        calls = 0

        def get(self, *_args, **_kwargs):
            self.calls += 1
            return Response()

    session = Session()
    client = TiingoPriceClient("token", session=session)
    with pytest.raises(TiingoRateLimitError, match="HTTP 429"):
        client.fetch_daily("AAPL", START, END)
    assert session.calls == 1


def test_tiingo_prices_are_split_adjusted_but_adj_close_is_provider_adjusted() -> None:
    class Response:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return [
                {
                    "date": "2025-01-02T00:00:00Z",
                    "open": 99.0,
                    "high": 101.0,
                    "low": 98.0,
                    "close": 100.0,
                    "adjClose": 49.0,
                    "volume": 1000,
                    "divCash": 0.0,
                    "splitFactor": 1.0,
                },
                {
                    "date": "2025-01-03T00:00:00Z",
                    "open": 49.0,
                    "high": 51.0,
                    "low": 48.0,
                    "close": 50.0,
                    "adjClose": 50.0,
                    "volume": 2000,
                    "divCash": 0.0,
                    "splitFactor": 2.0,
                },
            ]

    class Session:
        def get(self, *_args, **_kwargs):
            return Response()

    daily, metadata = TiingoPriceClient("token", session=Session()).fetch_daily(
        "AAPL", START, END
    )

    assert metadata["source"] == "tiingo"
    assert daily.loc[0, "close"] == 50.0
    assert daily.loc[0, "adj_close"] == 49.0
    assert daily.loc[0, "volume"] == 2000
    assert pd.isna(daily.loc[0, "split_ratio"])
    assert daily.loc[1, "split_ratio"] == 2.0


def test_dry_run_has_no_calls_and_does_not_create_store(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "not_created"
    config = SimpleNamespace(
        settings=SimpleNamespace(
            warmup_weeks=1,
            window_weeks=1,
            price_buffer_days=14,
            data_dir=data_dir,
            benchmarks=["SPY", "QQQ"],
            price_symbol_delay_seconds=0.0,
        ),
        tickers=[SimpleNamespace(ticker="AAPL", sector_etf="XLK")],
        secrets={"TIINGO_API_KEY": None},
    )
    monkeypatch.setattr(cli, "load_settings", lambda: config)

    result = runner.invoke(cli.app, ["fetch", "prices", "--tickers", "AAPL", "--dry-run"])

    assert result.exit_code == 0, result.stdout
    assert "WOULD fetch" in result.stdout
    assert "sector/XLK" in result.stdout
    assert "global/SPY" in result.stdout
    assert "global/QQQ" in result.stdout
    assert not data_dir.exists()


@pytest.mark.live
def test_live_yahoo_prices_for_aapl_last_30_days() -> None:
    from datetime import timedelta

    today = datetime.now(timezone.utc).date()
    daily, metadata = YahooPriceClient().fetch_daily("AAPL", today - timedelta(days=30), today)

    assert metadata["source"] == "yfinance"
    assert not daily.empty
    assert {"open", "high", "low", "close", "adj_close", "volume"}.issubset(daily.columns)
    assert daily.loc[:, ["open", "high", "low", "close", "adj_close", "volume"]].notna().all().all()
