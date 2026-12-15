from datetime import date
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.cli import app
from stockforecast.store import Store

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_config_show_command_masks_api_keys(monkeypatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "")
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
    # configs/settings.yaml: grid_mode expanding from grid_start 2015-01-02.
    assert "expanding" in result.stdout
    assert "2015-01-02" in result.stdout
    assert "2026-12-04" in result.stdout
    assert "2026-09-11" in result.stdout


def test_purge_observations_requires_yes() -> None:
    result = runner.invoke(app, ["store", "purge-observations", "--dataset", "edgar_fact"])
    assert result.exit_code != 0
    assert "pass --yes" in result.output


def test_coverage_report_distinguishes_empty_ledger_from_no_matches(
    monkeypatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    with Store(data_dir) as store:
        run_id = store.begin_run("coverage fixture")
        store.record_coverage(
            "ticker",
            "edgar_fact",
            "AAPL",
            "test",
            date(2025, 1, 1),
            date(2025, 1, 2),
            "OK",
            None,
            1,
            run_id,
        )
    monkeypatch.setattr(
        cli, "load_settings", lambda: SimpleNamespace(settings=SimpleNamespace(data_dir=data_dir))
    )
    result = runner.invoke(app, ["report", "coverage", "--dataset", "missing_dataset"])
    assert result.exit_code == 0
    assert result.stdout.strip() == "No coverage records match these filters."
