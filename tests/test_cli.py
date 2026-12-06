from typer.testing import CliRunner

from stockforecast.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_config_show_command_masks_api_keys(monkeypatch) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    assert "window_weeks" in result.stdout
    assert "AAPL" in result.stdout
    assert "FRED_API_KEY: not set" in result.stdout


def test_config_show_marks_set_secrets_without_printing_them(monkeypatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "known-secret-value")
    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    assert "FRED_API_KEY: set" in result.stdout
    assert "known-secret-value" not in result.stdout


def test_window_command() -> None:
    result = runner.invoke(app, ["window", "--today", "2026-12-06"])
    assert result.exit_code == 0
    assert "2023-10-20" in result.stdout
    assert "2026-12-04" in result.stdout
    assert "2026-09-11" in result.stdout
