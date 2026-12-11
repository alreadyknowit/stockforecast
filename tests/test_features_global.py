"""Macro, Fed-expectation, market, and cross-sectional feature tests (temp fixture stores only)."""

from __future__ import annotations

import json
import math
import statistics
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.features.cross_section import compute_cross_section
from stockforecast.features.fed import read_spf_mapping
from stockforecast.features.macro import MACRO_SERIES
from stockforecast.features.market import compute_market, compute_technical_rel
from stockforecast.features.registry import feature_registry, load_feature_config
from stockforecast.features.service import FeatureService
from stockforecast.features.types import ALL_MODULES
from stockforecast.settings import PROJECT_ROOT
from stockforecast.store import Store

runner = CliRunner()
SETTINGS = load_feature_config()
REGISTRY = feature_registry(SETTINGS)
FETCHED_AT = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
VERIFIED_DOC = """| Suffix | Type | Period represented |
| --- | --- | --- |
| `1` | Historical value | The quarter before the survey quarter (`t−1`). |
| `2` | Forecast / nowcast | The current survey quarter (`t`). |
| `3` | Forecast | One quarter after the survey quarter (`t+1`). |
"""


def _eod(day: date) -> datetime:
    return datetime.combine(day, time(23, 59, 59), tzinfo=timezone.utc)


def _as_of(day: date) -> datetime:
    return datetime.combine(day, time(21), tzinfo=timezone.utc)


def _row(dataset, key, field, event, available, value, text=None, scope="global"):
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


def _fred(series_id: str, event: date, available: datetime, value: float) -> dict:
    return _row("fred_series", series_id, series_id, event, available, value)


def _write(store: Store, rows: list[dict]) -> None:
    store.write_observations(pd.DataFrame(rows, dtype=object), "test-fixture-run")


def _months(first: date, count: int) -> list[date]:
    return [
        date(first.year + (first.month - 1 + i) // 12, (first.month - 1 + i) % 12 + 1, 1)
        for i in range(count)
    ]


def _service(store: Store, tmp_path: Path, doc: str | None = VERIFIED_DOC) -> FeatureService:
    path = tmp_path / "spf_columns.md"
    if doc is not None:
        path.write_text(doc, encoding="utf-8")
    return FeatureService(store, spf_columns_doc=path)


# --------------------------------------------------------------------------- registry


def test_every_registered_feature_has_description_module_history_and_inputs() -> None:
    for name, spec in REGISTRY.items():
        assert spec.description.strip(), name
        assert spec.module in ALL_MODULES, name
        assert spec.min_history >= 1, name
        assert spec.inputs and all(item.strip() for item in spec.inputs), name


def test_xs_and_sector_flags_match_the_specified_lists() -> None:
    xs = {name for name, spec in REGISTRY.items() if spec.xs}
    sector = {name for name, spec in REGISTRY.items() if spec.sector_rel}
    valuation = {
        "earnings_yield", "fcf_yield", "ev_to_ebitda_ttm", "ev_to_sales_ttm", "ps_ttm", "pb",
        "dcf_log_ratio",
    }
    growth = {"rev_ttm_growth_yoy", "op_margin_ttm", "gross_margin_ttm"}
    assert sector == valuation | growth
    assert xs == valuation | growth | {
        "ret_4w", "ret_12w", "ret_52w", "mom_12_1", "vol_63d", "beta_252d", "rsi_14",
        "net_debt_to_ebitda", "roe_ttm", "accruals_ratio",
        "earnings_reaction_abn", "form4_activity_ratio", "filing_8k_activity_ratio",
        "news_tone_4w", "news_volume_ratio_1w_13w",
    }
    assert {f"xs_rank__{name}" for name in xs} | {f"xs_sector_diff__{n}" for n in sector} == {
        name for name, spec in REGISTRY.items() if spec.module == "xs"
    }


def test_macro_features_only_use_configured_series() -> None:
    configured = {
        item["id"]
        for item in yaml.safe_load((PROJECT_ROOT / "configs/macro_series.yaml").read_text())
    }
    assert set(MACRO_SERIES) <= configured
    for spec in REGISTRY.values():
        assert set(spec.series) <= configured, spec.name


# --------------------------------------------------------------------------- macro


def test_cpi_yoy_uses_the_vintage_visible_at_as_of(tmp_path: Path) -> None:
    rows = []
    for event in _months(date(2024, 1, 1), 18):  # 2024-01 .. 2025-06
        rows.append(_fred("CPIAUCSL", event, _eod(event + timedelta(days=41)), 100.0))
    # May 2025 first printed at 101.0 (2025-06-11), revised to 102.0 on 2025-06-20, and
    # revised again "today" to 150.0 - that value must never be used for 2025 cutoffs.
    may = date(2025, 5, 1)
    rows.append(_fred("CPIAUCSL", may, _eod(date(2025, 6, 11)), 101.0))
    rows.append(_fred("CPIAUCSL", may, _eod(date(2025, 6, 20)), 102.0))
    rows.append(_fred("CPIAUCSL", may, _eod(date(2026, 12, 1)), 150.0))
    rows = [row for row in rows if not (row["event_time"] == may and row["value_num"] == 100.0)]
    with Store(tmp_path / "data") as store:
        _write(store, rows)
        service = _service(store, tmp_path)
        before = service.compute_global(_as_of(date(2025, 6, 18))).values
        after = service.compute_global(_as_of(date(2025, 6, 27))).values
    assert before["cpi_yoy"].value == pytest.approx(1.0)
    assert after["cpi_yoy"].value == pytest.approx(2.0)
    used = after["cpi_yoy"].details["observations"][-1]
    assert used["value"] == 102.0 and used["available_time"].startswith("2025-06-20")
    assert after["cpi_yoy_age_days"].value == pytest.approx(
        (_as_of(date(2025, 6, 27)) - _eod(date(2025, 6, 20))).total_seconds() / 86400
    )


def test_stale_series_is_null_with_reason_and_age_is_emitted(tmp_path: Path) -> None:
    rows = [
        _fred("CPIAUCSL", event, _eod(event + timedelta(days=41)), 100.0 + index)
        for index, event in enumerate(_months(date(2023, 1, 1), 24))  # last: 2024-12
    ]
    as_of = _as_of(date(2025, 6, 27))
    with Store(tmp_path / "data") as store:
        _write(store, rows)
        values = _service(store, tmp_path).compute_global(as_of).values
    age = (as_of - _eod(date(2025, 1, 11))).total_seconds() / 86400
    assert values["cpi_yoy"].status == "MISSING" and values["cpi_yoy"].value is None
    assert values["cpi_yoy"].reason.startswith(f"stale: age {age:.1f} d > max 75 d")
    assert values["cpi_yoy_age_days"].status == "OK"
    assert values["cpi_yoy_age_days"].value == pytest.approx(age)
    assert values["real_10y_proxy"].status == "MISSING"


def test_missing_ledger_range_explains_null_hy_spread(tmp_path: Path) -> None:
    first = date(2023, 12, 5)
    days = [first + timedelta(days=offset) for offset in range(120)]
    with Store(tmp_path / "data") as store:
        run_id = store.begin_run("test fixture")
        store.record_coverage(
            "global", "fred_series", "BAMLH0A0HYM2", "test_fixture", date(2021, 8, 11),
            date(2023, 12, 4), "MISSING", "series has no observations before 2023-12-05", 0,
            run_id,
        )
        store.record_coverage(
            "global", "fred_series", "BAMLH0A0HYM2", "test_fixture", first,
            days[-1], "OK", None, len(days), run_id,
        )
        _write(
            store,
            [_fred("BAMLH0A0HYM2", day, _eod(day + timedelta(days=1)), 3.0) for day in days],
        )
        service = _service(store, tmp_path)
        early = service.compute_global(_as_of(date(2023, 11, 3))).values
        partial = service.compute_global(_as_of(date(2023, 12, 22))).values
        later = service.compute_global(_as_of(date(2024, 2, 2))).values
    reason = "ledger MISSING for BAMLH0A0HYM2 2021-08-11..2023-12-04: series has no observations"
    assert early["hy_spread"].value is None and reason in early["hy_spread"].reason
    assert partial["hy_spread"].status == "OK"
    assert reason in partial["hy_spread_chg_4w"].reason  # its 4-week-ago point predates data
    assert later["hy_spread"].value == 3.0 and later["hy_spread_chg_4w"].value == 0.0


# --------------------------------------------------------------------------- SEP / SPF


def _sep_rows() -> list[dict]:
    rows = []
    # 2026 projection: unchanged at the June 2026 SEP, so it keeps its December 2025 vintage.
    rows.append(_fred("FEDTARMD", date(2026, 1, 1), _eod(date(2025, 12, 10)), 3.4))
    # 2027 projection changed in June 2026.
    rows.append(_fred("FEDTARMD", date(2027, 1, 1), _eod(date(2025, 12, 10)), 3.1))
    rows.append(_fred("FEDTARMD", date(2027, 1, 1), _eod(date(2026, 6, 17)), 3.6))
    # A later SEP (after the as_of) must be invisible.
    rows.append(_fred("FEDTARMD", date(2026, 1, 1), _eod(date(2026, 9, 16)), 9.9))
    rows.append(_fred("FEDTARMDLR", date(2026, 6, 17), _eod(date(2026, 6, 17)), 3.1))
    rows.append(_fred("FEDTARCTM", date(2026, 1, 1), _eod(date(2025, 12, 10)), 3.5))
    rows.append(_fred("FEDTARCTMLR", date(2025, 12, 10), _eod(date(2025, 12, 10)), 3.0))
    for offset in range(30):
        day = date(2026, 6, 10) + timedelta(days=offset)
        rows.append(_fred("DFEDTARU", day, _eod(day), 4.0))
        rows.append(_fred("DFEDTARL", day, _eod(day), 3.75))
    return rows


def test_sep_uses_each_observation_latest_vintage(tmp_path: Path) -> None:
    as_of = _as_of(date(2026, 7, 3))
    with Store(tmp_path / "data") as store:
        _write(store, _sep_rows())
        values = _service(store, tmp_path).compute_global(as_of).values
    current, following = values["sep_ff_cur_year_minus_now"], values["sep_ff_next_year_minus_now"]
    assert current.value == pytest.approx(3.4 - 3.875)
    assert current.details["vintage_release_date"] == "2025-12-10"
    assert following.value == pytest.approx(3.6 - 3.875)
    assert following.details["vintage_release_date"] == "2026-06-17"
    assert values["sep_ff_longrun"].value == 3.1
    assert values["sep_age_days"].value == pytest.approx(
        (as_of - _eod(date(2026, 6, 17))).total_seconds() / 86400
    )


def test_sep_next_year_null_when_not_yet_visible(tmp_path: Path) -> None:
    rows = [row for row in _sep_rows() if row["event_time"] != date(2027, 1, 1)]
    with Store(tmp_path / "data") as store:
        _write(store, rows)
        values = _service(store, tmp_path).compute_global(_as_of(date(2026, 7, 3))).values
    assert values["sep_ff_cur_year_minus_now"].status == "OK"
    assert values["sep_ff_next_year_minus_now"].reason == (
        "no visible FEDTARMD projection for 2027 at as_of"
    )


def _spf(variable: str, survey: str, deadline: date, release: date, current: float, nxt: float):
    text = json.dumps({"survey": survey, "release_flag": None})
    return [
        _row("spf_mean_level", variable, f"{variable}:{variable}{suffix}", deadline,
             _eod(release), value, text)
        for suffix, value in (("1", current - 1.0), ("2", current), ("3", nxt))
    ]


def _spf_store_rows() -> list[dict]:
    rows = []
    surveys = (
        ("2025Q1", date(2025, 2, 11), date(2025, 2, 14), 0.0),
        ("2025Q2", date(2025, 5, 13), date(2025, 5, 16), 1.0),
        ("2025Q3", date(2025, 8, 12), date(2025, 8, 15), 50.0),  # released after the as_of
    )
    for survey, deadline, release, shift in surveys:
        rows += _spf("TBILL", survey, deadline, release, 4.2 + shift, 4.0 + shift)
        rows += _spf("TBOND", survey, deadline, release, 4.5 + shift, 4.6 + shift)
        rows += _spf("UNEMP", survey, deadline, release, 4.1 + shift, 4.3 + shift)
        rows += _spf("RGDP", survey, deadline, release, 100.0 + shift, 101.0 + shift)
    for offset in range(10):
        day = date(2025, 6, 18) + timedelta(days=offset)
        rows.append(_fred("DGS3MO", day, _eod(day), 4.4))
    return rows


def test_spf_features_from_the_latest_visible_survey(tmp_path: Path) -> None:
    as_of = _as_of(date(2025, 6, 27))
    with Store(tmp_path / "data") as store:
        _write(store, _spf_store_rows())
        values = _service(store, tmp_path).compute_global(as_of).values
    assert values["spf_tbill_chg_1q"].value == pytest.approx(-0.2)
    assert values["spf_tbill_chg_1q"].details["survey"] == "2025Q2"
    assert values["spf_tbond_chg_1q"].value == pytest.approx(0.1)
    assert values["spf_unemp_chg_1q"].value == pytest.approx(0.2)
    assert values["spf_rgdp_growth_next_q_annualized"].value == pytest.approx(
        100.0 * ((102.0 / 101.0) ** 4 - 1.0)
    )
    assert values["spf_tbill_fwd_minus_spot"].value == pytest.approx(5.0 - 4.4)
    assert values["spf_survey_age_days"].value == pytest.approx(
        (as_of - _eod(date(2025, 5, 16))).total_seconds() / 86400
    )


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ("Suffix meanings: UNVERIFIED\n" + VERIFIED_DOC, "UNVERIFIED"),
        (None, "not found"),
        ("| `2` | Forecast | something |\n", "does not document the suffixes"),
    ],
)
def test_spf_skipped_unless_docs_verify_suffixes(tmp_path: Path, doc, message) -> None:
    with Store(tmp_path / "data") as store:
        _write(store, _spf_store_rows() + _sep_rows())
        service = _service(store, tmp_path, doc)
        values = service.compute_global(_as_of(date(2026, 7, 3))).values
    assert not service.spf_mapping.usable
    for name in ("spf_tbill_chg_1q", "spf_rgdp_growth_next_q_annualized", "spf_survey_age_days"):
        assert values[name].status == "MISSING"
        assert values[name].reason.startswith("SPF skipped:") and message in values[name].reason
    assert values["sep_ff_cur_year_minus_now"].status == "OK"


def test_spf_mapping_reads_current_and_next_quarter_suffixes(tmp_path: Path) -> None:
    path = tmp_path / "doc.md"
    path.write_text(VERIFIED_DOC, encoding="utf-8")
    mapping = read_spf_mapping(path)
    assert (mapping.current_suffix, mapping.next_suffix) == ("2", "3")
    real = read_spf_mapping(PROJECT_ROOT / "docs" / "spf_columns.md")
    assert real.usable and (real.current_suffix, real.next_suffix) == ("2", "3")


# --------------------------------------------------------------------------- market


def _frame(days: list[date], adj: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"event_time": days, "close": adj, "tr_index": adj})


def test_market_features_hand_checked() -> None:
    days = [value.date() for value in pd.bdate_range("2024-01-01", periods=300)]
    spy = [100.0] * 300
    spy[100] = 150.0
    spy[-1] = 110.0
    qqq = [100.0] * 300
    qqq[-1] = 121.0
    values = compute_market(days[-1], _frame(days, spy), _frame(days, qqq), SETTINGS, REGISTRY)
    assert values["spy_ret_4w"].value == pytest.approx(0.1)
    assert values["spy_ret_12w"].value == pytest.approx(0.1)
    assert values["spy_drawdown_252d"].value == pytest.approx(110.0 / 150.0 - 1.0)
    assert values["spy_sma200_ratio"].value == pytest.approx(110.0 / 100.3 - 1.0)
    expected_vol = statistics.stdev([0.0] * 20 + [math.log(1.1)]) * math.sqrt(252)
    assert values["spy_vol_21d"].value == pytest.approx(expected_vol)
    assert values["qqq_minus_spy_ret_12w"].value == pytest.approx(0.11)

    ticker = [50.0] * 299 + [60.0]
    sector = [200.0] * 299 + [210.0]
    relative = compute_technical_rel(
        "FIXT", days[-1], _frame(days, ticker), _frame(days, spy), "XLK",
        _frame(days, sector), SETTINGS, REGISTRY,
    )
    assert relative["rel_spy_ret_4w"].value == pytest.approx(0.1)
    assert relative["rel_spy_ret_52w"].value == pytest.approx(0.2 - (110.0 / 100.0 - 1.0))
    assert relative["sector_etf_ret_12w"].value == pytest.approx(0.05)
    assert relative["sector_etf_minus_spy_ret_12w"].value == pytest.approx(-0.05)
    assert relative["rel_sector_ret_26w"].value == pytest.approx(0.15)

    no_sector = compute_technical_rel(
        "FIXT", days[-1], _frame(days, ticker), _frame(days, spy), "XLX",
        pd.DataFrame(), SETTINGS, REGISTRY,
    )
    assert no_sector["rel_sector_ret_4w"].reason == "no visible price history for sector ETF XLX"
    assert no_sector["rel_spy_ret_4w"].status == "OK"


# --------------------------------------------------------------------------- cross-section


def _xs_settings(min_universe: int, min_sector: int) -> dict:
    return {**SETTINGS, "xs": {"min_universe": min_universe, "min_sector_size": min_sector}}


def test_cross_sectional_rank_with_ties_and_sector_diff() -> None:
    base = {
        "A": {"ret_4w": (1.0, None), "pb": (1.0, None)},
        "B": {"ret_4w": (2.0, None), "pb": (3.0, None)},
        "C": {"ret_4w": (2.0, None), "pb": (5.0, None)},
        "D": {"ret_4w": (3.0, None), "pb": (7.0, None)},
        "E": {"ret_4w": (None, "need 21 trading days, have 3"), "pb": (9.0, None)},
    }
    sectors = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Tech", "E": "Energy"}
    result = compute_cross_section(base, sectors, _xs_settings(4, 4), REGISTRY)
    ranks = {ticker: result[ticker]["xs_rank__ret_4w"].value for ticker in "ABCD"}
    assert ranks == {"A": 0.0, "B": 0.5, "C": 0.5, "D": 1.0}
    assert result["B"]["xs_rank__ret_4w"].details["universe_size"] == 4
    assert result["B"]["xs_rank__ret_4w"].details["tickers_without_value"] == 1
    assert "need 21 trading days" in result["E"]["xs_rank__ret_4w"].reason
    assert result["A"]["xs_sector_diff__pb"].value == pytest.approx(1.0 - 4.0)
    assert result["E"]["xs_sector_diff__pb"].reason.startswith(
        "sector too small (n=1 < min_sector_size=4)"
    )

    small = compute_cross_section(base, sectors, _xs_settings(20, 4), REGISTRY)
    assert small["A"]["xs_rank__ret_4w"].reason == "universe too small (n=4 < min_universe=20)"


def test_build_xs_uses_same_date_values_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    tickers = [SimpleNamespace(ticker=f"T{i}", sector="Tech", sector_etf="XLK") for i in range(4)]
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: SimpleNamespace(
            settings=SimpleNamespace(data_dir=data_dir, warmup_weeks=0, window_weeks=2),
            tickers=tickers,
        ),
    )
    first, second = _as_of(date(2025, 6, 20)), _as_of(date(2025, 6, 27))

    def store_base(day: datetime, offset: float) -> None:
        with Store(data_dir) as store:
            for index, item in enumerate(tickers):
                store.replace_feature_values(
                    item.ticker,
                    day,
                    [
                        {
                            "grid_date": day.date(), "computed_at": FETCHED_AT, "run_id": "fixture",
                            "feature": "ret_4w", "module": "technical",
                            "value": offset + index, "status": "OK", "reason": None,
                        }
                    ],
                )

    def xs_at(day: datetime) -> pd.DataFrame:
        with Store(data_dir, read_only=True) as store:
            values = store.read_feature_values(as_of=day, module="xs")
        return values.sort_values(["ticker", "feature"])[["ticker", "feature", "value", "status"]]

    store_base(first, 0.0)
    store_base(second, 10.0)
    original = load_feature_config

    def small_universe(config_dir=None):
        config = original(config_dir)
        config["xs"] = {"min_universe": 4, "min_sector_size": 4}
        return config

    monkeypatch.setattr("stockforecast.features.service.load_feature_config", small_universe)
    result = runner.invoke(cli.app, ["features", "build-xs", "--modules", "technical"])
    assert result.exit_code == 0, result.stdout
    before = xs_at(first)
    rank = before.loc[before["feature"] == "xs_rank__ret_4w"]
    assert list(rank["value"]) == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])

    # Reverse the order at the other date; the first date's result must not change.
    with Store(data_dir) as store:
        for index, item in enumerate(tickers):
            store.replace_feature_values(
                item.ticker,
                second,
                [
                    {
                        # A recomputed base row carries a new computed_at, which is what
                        # makes the incremental build-xs recompute this as_of.
                        "grid_date": second.date(), "computed_at": datetime.now(timezone.utc),
                        "run_id": "fixture",
                        "feature": "ret_4w", "module": "technical", "value": -index,
                        "status": "OK", "reason": None,
                    }
                ],
            )
    rerun = runner.invoke(cli.app, ["features", "build-xs", "--modules", "technical"])
    assert rerun.exit_code == 0, rerun.stdout
    assert "skipped=1 recomputed=1 (base_recomputed=1) new=0" in rerun.stdout
    pd.testing.assert_frame_equal(
        before.reset_index(drop=True), xs_at(first).reset_index(drop=True)
    )
    after_second = xs_at(second)
    assert list(after_second.loc[after_second["feature"] == "xs_rank__ret_4w", "value"]) == (
        pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])
    )
