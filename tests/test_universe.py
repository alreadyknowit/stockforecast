"""`universe check` rules on mocked SEC and price clients (no network)."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from stockforecast.progress import ProgressPrinter
from stockforecast.universe import (
    check_universe,
    checked_file_text,
    is_ambiguous_ticker,
    load_universe,
)

TODAY = date(2026, 12, 10)
FIRST_GRID = date(2023, 10, 20)


def submissions(form: str = "10-K") -> dict:
    return {
        "filings": {
            "recent": {
                "form": ["4", form, "10-Q"],
                "filingDate": ["2026-11-01", "2026-02-01", "2026-10-30"],
            },
            "files": [],
        }
    }


def concept(*rows: tuple[str, str, int]) -> dict:
    """rows: (accession, end, value) of 10-Q facts filed on the same day."""
    return {
        "units": {
            "shares": [
                {"accn": accn, "end": end, "val": value, "form": "10-Q", "filed": "2026-10-30"}
                for accn, end, value in rows
            ]
        }
    }


SINGLE = concept(("0001-26-1", "2026-10-15", 1000))


class FakeEdgar:
    def __init__(
        self, tickers: dict[str, str], subs: dict | None = None, facts: dict | None = None
    ):
        self.tickers = tickers
        self.subs = subs or {}
        self.facts = facts or {}
        self.calls: list[str] = []

    def get_company_tickers(self) -> dict:
        return {
            str(i): {"ticker": ticker, "cik_str": int(cik)}
            for i, (ticker, cik) in enumerate(self.tickers.items())
        }

    def get_submissions(self, cik: str) -> dict:
        self.calls.append(f"submissions {cik}")
        return self.subs.get(cik, submissions())

    def get_submissions_file(self, name: str) -> dict:
        return {}

    def get_company_concept(self, cik: str, taxonomy: str, tag: str):
        self.calls.append(f"concept {cik}")
        return self.facts.get(cik, SINGLE)


class FakePrices:
    def __init__(self, spans: dict[str, tuple[date, date] | None]):
        self.spans = spans

    def fetch_daily(self, symbol: str, start: date, end: date):
        span = self.spans.get(symbol, (start, TODAY - timedelta(days=1)))
        if span is None:
            return pd.DataFrame(columns=["event_time", "close"]), {}
        first, last = max(span[0], start), min(span[1], end)
        days = pd.date_range(first, last, freq="7D").date.tolist()
        if days[-1] != last:
            days.append(last)
        return pd.DataFrame({"event_time": days, "close": 10.0}), {"source": "fake"}


def entry_yaml(ticker: str, sector: str = "Technology", etf: str = "XLK") -> str:
    return f"- ticker: {ticker}\n  sector: {sector}\n  sector_etf: {etf}\n  # size: large\n"


def run(tmp_path: Path, text: str, edgar: FakeEdgar, prices: FakePrices, min_sector: int = 1):
    path = tmp_path / "tickers.yaml"
    path.write_text(text, encoding="utf-8")
    results = check_universe(
        load_universe(path),
        edgar_client=edgar,
        price_client=prices,
        data_dir=tmp_path / "data",
        today=TODAY,
        first_grid_date=FIRST_GRID,
        price_buffer_days=14,
        min_sector_size=min_sector,
        sleep=lambda _seconds: None,
    )
    return {check.ticker: check for check in results}, results, path


CIKS = {
    "ABCD": "1",
    "FRGN": "2",
    "DUAL": "3",
    "NEWB": "4",
    "OLDX": "5",
    "NOSX": "6",
    "BADX": "7",
    "HOLD": "10",
    "CAT": "8",
    "KO": "9",
}


def test_each_fail_rule_and_pass(tmp_path: Path) -> None:
    edgar = FakeEdgar(
        CIKS,
        subs={
            "0000000002": submissions("20-F"),
            "0000000010": {"filings": {"recent": {"form": ["S-8 POS"],
                                                   "filingDate": ["2026-07-01"]}, "files": []}},
        },
        facts={
            "0000000003": concept(
                ("0001-26-9", "2026-10-15", 1000), ("0001-26-9", "2026-10-15", 50)
            )
        },
    )
    prices = FakePrices(
        {
            "NEWB": (date(2024, 3, 1), TODAY),
            "OLDX": (date(2020, 1, 1), TODAY - timedelta(days=20)),
            "XLB": None,
        }
    )
    text = "# header comment\n" + "".join(
        [
            entry_yaml("ABCD"),
            entry_yaml("ZZZZ"),
            entry_yaml("FRGN"),
            entry_yaml("DUAL"),
            entry_yaml("NEWB"),
            entry_yaml("OLDX"),
            "- ticker: NOSX\n  sector: Technology\n",
            entry_yaml("BADX", "Materials", "XLB"),
            entry_yaml("HOLD"),
        ]
    )
    by_ticker, _, _ = run(tmp_path, text, edgar, prices)

    assert by_ticker["ABCD"].status == "PASS"
    expected = {
        "ZZZZ": "no_cik",
        "FRGN": "foreign_filer",
        "DUAL": "multi_class",
        "NEWB": "too_new",
        "OLDX": "stale",
        "NOSX": "sector",
        "BADX": "sector",
        "HOLD": "no_annual_report",
    }
    for ticker, rule in expected.items():
        check = by_ticker[ticker]
        assert check.status == "FAIL", ticker
        assert any(reason.startswith(f"{rule}:") for reason in check.fails), check.fails
    assert "20-F" in by_ticker["FRGN"].reason
    assert "XLB has no prices" in by_ticker["BADX"].reason
    # No issuer requests for a ticker missing from the SEC map.
    assert not any(call.endswith(" ZZZZ") for call in edgar.calls)


def test_warn_rules_small_sector_and_ambiguous(tmp_path: Path) -> None:
    edgar = FakeEdgar(CIKS)
    prices = FakePrices({})
    text = "".join(
        [
            entry_yaml("ABCD"),
            entry_yaml("CAT", "Industrials", "XLI"),
            entry_yaml("KO", "Industrials", "XLI"),
            entry_yaml("ZZZZ", "Industrials", "XLI"),
        ]
    )
    by_ticker, _, _ = run(tmp_path, text, edgar, prices, min_sector=2)

    assert by_ticker["ABCD"].status == "WARN"
    assert by_ticker["ABCD"].warns[0].startswith("small_sector: 1 passing")
    # Industrials has two passing tickers (ZZZZ fails), so no small_sector there.
    for ticker in ("CAT", "KO"):
        assert by_ticker[ticker].status == "WARN"
        assert [w.split(":")[0] for w in by_ticker[ticker].warns] == ["ambiguous_ticker"]
    assert is_ambiguous_ticker("DE") and is_ambiguous_ticker("DECK")
    assert not is_ambiguous_ticker("AAPL")


def test_write_keeps_pass_and_warn_entries_with_comments(tmp_path: Path) -> None:
    edgar = FakeEdgar(CIKS)
    prices = FakePrices({})
    text = (
        "# Proposed universe\n# --- Technology ---\n"
        + entry_yaml("ABCD")
        + entry_yaml("ZZZZ")
        + entry_yaml("CAT")
    )
    _, results, path = run(tmp_path, text, edgar, prices)

    written = checked_file_text(path.read_text(), results, TODAY, path.name)
    lines = written.splitlines()
    assert lines[0].startswith("# universe check 2026-12-10 of tickers.yaml: kept 2, removed 1")
    assert "ZZZZ (no_cik:" in lines[0]
    assert "# Proposed universe" in lines and "# --- Technology ---" in lines
    assert written.count("# size: large") == 2
    tickers = [item["ticker"] for item in yaml.safe_load(written)]
    assert tickers == ["ABCD", "CAT"]


def test_progress_line_has_index_items_elapsed_and_eta() -> None:
    ticks = iter([0.0, 10.0, 20.0])
    lines: list[str] = []
    progress = ProgressPrinter(4, "articles written", lines.append, clock=lambda: next(ticks))
    progress("AAPL", 3)
    progress("MSFT", 0)
    assert lines == [
        "[1/4] AAPL: articles written=3, elapsed 10s, ETA 30s",
        "[2/4] MSFT: articles written=0, elapsed 20s, ETA 20s",
    ]


def test_listed_ciks_use_the_first_with_a_10k_and_report_it(tmp_path: Path) -> None:
    no_annual = {"filings": {"recent": {"form": ["8-K12B", "4"],
                                        "filingDate": ["2026-07-01", "2026-11-30"]},
                             "files": []}}
    edgar = FakeEdgar({"XOMX": "20"}, subs={"0000000020": no_annual})
    text = (
        entry_yaml("XOMX", "Energy", "XLE")
        + '  ciks: ["0000000020", "21"]\n'
        + entry_yaml("SOLO", "Energy", "XLE")
    )
    edgar.tickers["SOLO"] = "30"
    checks, _, _ = run(tmp_path, text, edgar, FakePrices({}))
    assert checks["XOMX"].status == "PASS"
    assert "cik_used: 0000000021 (first of 0000000020, 0000000021 with a 10-K)" in (
        checks["XOMX"].reason
    )
    assert "concept 0000000021" in edgar.calls
    # Without the predecessor the same ticker fails as a new registrant.
    alone = FakeEdgar({"XOMX": "20"}, subs={"0000000020": no_annual})
    single, _, _ = run(tmp_path, entry_yaml("XOMX", "Energy", "XLE"), alone, FakePrices({}))
    assert single["XOMX"].status == "FAIL"
    assert "no_annual_report" in single["XOMX"].reason
    assert "cik_used" not in checks["SOLO"].reason
