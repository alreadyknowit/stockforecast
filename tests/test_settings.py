from pathlib import Path

import pytest

from stockforecast.settings import TickerConfig, load_settings


def test_settings_load_and_mask_secrets(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "settings.yaml").write_text(
        "window_weeks: 104\nwarmup_weeks: 60\nhorizon_weeks: 12\n"
        "data_dir: data\nmodels_dir: models\nlag_weeks_for_weight_learning: 12\n"
        "grid_start: 2023-10-27\n",
        encoding="utf-8",
    )
    (config_dir / "tickers.yaml").write_text(
        "- ticker: AAPL\n  sector: Technology\n  sector_etf: XLK\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("FRED_API_KEY=secret-value\n", encoding="utf-8")
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    resolved = load_settings(config_dir=config_dir, env_file=tmp_path / ".env")
    display = str(resolved.public_settings())

    assert resolved.settings.window_weeks == 104
    assert [ticker.ticker for ticker in resolved.tickers] == ["AAPL"]
    assert resolved.secrets["FRED_API_KEY"] is not None
    assert resolved.public_settings()["FRED_API_KEY"] == "set"
    assert "secret-value" not in display


def test_ticker_ciks_are_normalized_to_ten_digits() -> None:
    item = TickerConfig.model_validate(
        {"ticker": "XOM", "sector": "Energy", "sector_etf": "XLE", "ciks": ["2115436", 34088]}
    )
    assert item.ciks == ["0002115436", "0000034088"]
    assert TickerConfig(ticker="AAPL", sector="Technology", sector_etf="XLK").ciks == []
    with pytest.raises(ValueError):
        TickerConfig.model_validate(
            {"ticker": "X", "sector": "s", "sector_etf": "XLB", "ciks": ["abc"]}
        )
