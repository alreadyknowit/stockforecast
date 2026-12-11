"""refresh orchestration, lock, promotion, model pruning, and the launchd installer."""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from stockforecast import cli
from stockforecast.models import registry
from stockforecast.models.registry import (
    MODEL_FILES,
    ModelRegistryError,
    delete_models,
    latest_model_id,
    prune_plan,
    set_latest,
)
from stockforecast.refresh import (
    RefreshContext,
    RefreshLock,
    RefreshOptions,
    parse_incremental,
    refresh_command,
    run_refresh,
    universe_failures,
)
from stockforecast.settings import PROJECT_ROOT

NOW = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
FULL_ORDER = [
    "universe check",
    "fetch prices", "fetch edgar", "fetch macro", "fetch fed", "fetch news",
    "features score-news", "features build", "features build-xs",
    "dataset build", "dataset leak-check",
    "train modules --all", "train combine", "train final --no-promote",
    "report eval --model model_20261212_090000",
    "predict score", "predict AAPL NVDA --no-fetch",
]


def make_model(models_dir: Path, name: str) -> None:
    folder = models_dir / name
    (folder / "predictors").mkdir(parents=True)
    for file in MODEL_FILES:
        (folder / file).write_text("{}\n", encoding="utf-8")
    (folder / "info.json").write_text(
        json.dumps({"model_id": name, "created_at": "2026-12-12T09:00:00+00:00"}),
        encoding="utf-8",
    )


class FakeRunner:
    """Records every command; fails the one named in ``fail``; train final saves a model."""

    def __init__(self, models_dir: Path, fail: str | None = None,
                 output: dict[str, list[str]] | None = None) -> None:
        self.models_dir = models_dir
        self.fail = fail
        self.output = output or {}
        self.calls: list[str] = []

    def __call__(self, argv: list[str], echo) -> int:
        command = " ".join(argv)
        self.calls.append(command)
        for line in self.output.get(command, []):
            echo(line)
        if self.fail and command.startswith(self.fail):
            return 1
        if command == "train final --no-promote":
            make_model(self.models_dir, "model_20261212_090000")
        return 0


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    make_model(root, "model_20261205_090000")
    set_latest(root, "model_20261205_090000")
    return root


def context(tmp_path: Path, models_dir: Path, runner: FakeRunner, lines: list[str]):
    return RefreshContext(
        runner=runner, echo=lines.append, models_dir=models_dir, data_dir=tmp_path / "data",
        clock=lambda: NOW,
    )


def test_steps_run_in_order_and_the_new_model_is_promoted(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir)
    lines: list[str] = []
    result = run_refresh(
        RefreshOptions(predict=("AAPL", "NVDA")), context(tmp_path, models_dir, runner, lines)
    )
    assert runner.calls == FULL_ORDER
    assert result.exit_code == 0
    assert result.previous_model == "model_20261205_090000"
    assert result.new_model == result.promoted_model == "model_20261212_090000"
    assert latest_model_id(models_dir) == "model_20261212_090000"
    names = [step.name for step in result.steps]
    assert names.index("report eval") < names.index("promotion") < names.index("predict score")


def test_first_failure_stops_the_refresh(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir, fail="features build")
    result = run_refresh(RefreshOptions(), context(tmp_path, models_dir, runner, []))
    assert runner.calls[-1] == "features build"
    assert "dataset build" not in runner.calls and "predict score" not in runner.calls
    assert result.exit_code == 1 and result.stopped_at == "features build"
    assert latest_model_id(models_dir) == "model_20261205_090000"


def test_leak_check_failure_keeps_the_previous_latest_model(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(
        models_dir, fail="dataset leak-check",
        output={"dataset leak-check": ["Violations: 3", "  row X: feature after as_of"]},
    )
    result = run_refresh(RefreshOptions(), context(tmp_path, models_dir, runner, []))
    assert result.exit_code == 1
    assert not any(call.startswith("train") for call in runner.calls)
    assert result.promoted_model is None
    assert latest_model_id(models_dir) == "model_20261205_090000"
    assert "leak-check found 3 violation(s)" in result.stop_reason
    assert "stays on model_20261205_090000" in result.promotion_note


def test_evaluation_failure_keeps_the_previous_latest_model(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir, fail="report eval")
    result = run_refresh(RefreshOptions(), context(tmp_path, models_dir, runner, []))
    assert result.new_model == "model_20261212_090000"  # saved, but never promoted
    assert latest_model_id(models_dir) == "model_20261205_090000"
    assert result.stopped_at == "report eval"


def test_universe_fail_stops_with_the_list_and_the_hint(tmp_path: Path, models_dir) -> None:
    output = {"universe check": [
        "ticker  sector       status  reason",
        "AAPL    Technology   PASS    ok",
        "MASI    Health Care  FAIL    not in the SEC ticker map",
        "Per status: PASS=1, WARN=0, FAIL=1 (total 2)",
    ]}
    runner = FakeRunner(models_dir, fail="universe check", output=output)
    result = run_refresh(RefreshOptions(), context(tmp_path, models_dir, runner, []))
    assert runner.calls == ["universe check"]
    assert "MASI" in result.stop_reason and "configs/tickers.yaml" in result.stop_reason
    assert universe_failures(output["universe check"]) == [
        "MASI    Health Care  FAIL    not in the SEC ticker map"
    ]


def test_skip_fetch_and_no_train_skip_their_steps(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir)
    result = run_refresh(
        RefreshOptions(skip_fetch=True, no_train=True), context(tmp_path, models_dir, runner, [])
    )
    assert not any(call.startswith(("fetch", "train", "report")) for call in runner.calls)
    assert runner.calls[-1] == "predict score"
    assert result.exit_code == 0 and result.new_model is None
    assert latest_model_id(models_dir) == "model_20261205_090000"
    skipped = {step.name: step.note for step in result.steps if step.status == "skipped"}
    assert skipped["fetch news"] == "--skip-fetch" and skipped["promotion"] == "--no-train"


def test_lock_blocks_a_second_refresh_and_a_stale_lock_is_removed(
    tmp_path: Path, models_dir
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    lock_path = data_dir / "refresh.lock"
    lock_path.write_text(json.dumps({"pid": os.getpid(), "started_at": "x"}), encoding="utf-8")
    runner = FakeRunner(models_dir)
    lines: list[str] = []
    code = refresh_command(
        RefreshOptions(), context(tmp_path, models_dir, runner, lines), tmp_path / "logs"
    )
    assert code == 2 and runner.calls == []
    assert any("another refresh is running" in line for line in lines)
    assert lock_path.exists()

    finished = subprocess.Popen(["true"])
    finished.wait()
    lock_path.write_text(json.dumps({"pid": finished.pid, "started_at": "x"}), encoding="utf-8")
    lines.clear()
    code = refresh_command(
        RefreshOptions(no_train=True), context(tmp_path, models_dir, runner, lines),
        tmp_path / "logs",
    )
    assert code == 0
    assert any(line.startswith("Stale lock removed") for line in lines)
    assert not lock_path.exists()  # released after the run


def test_lock_status_values(tmp_path: Path) -> None:
    lock = RefreshLock(tmp_path / "refresh.lock", pid_alive=lambda pid: pid == 42)
    assert lock.status()[0] == "free"
    (tmp_path / "refresh.lock").write_text('{"pid": 42}', encoding="utf-8")
    assert lock.status()[0] == "held"
    (tmp_path / "refresh.lock").write_text('{"pid": 7}', encoding="utf-8")
    assert lock.status()[0] == "stale"


def test_every_run_writes_a_log_and_a_json_record(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir, fail="dataset build")
    log_dir = tmp_path / "logs"
    code = refresh_command(RefreshOptions(), context(tmp_path, models_dir, runner, []), log_dir)
    assert code == 1
    record = json.loads((log_dir / "refresh_20261212T090000Z.json").read_text())
    assert record["exit_code"] == 1 and record["stopped_at"] == "dataset build"
    assert [step["name"] for step in record["steps"]][-1] == "dataset build"
    assert record["previous_model"] == "model_20261205_090000"
    assert record["promoted_model"] is None
    text = (log_dir / "refresh_20261212T090000Z.log").read_text()
    assert "Refresh STOPPED at 'dataset build'" in text


def test_dry_run_runs_only_listings_and_changes_nothing(tmp_path: Path, models_dir) -> None:
    runner = FakeRunner(models_dir)
    lines: list[str] = []
    code = refresh_command(
        RefreshOptions(dry_run=True), context(tmp_path, models_dir, runner, lines),
        tmp_path / "logs",
    )
    assert code == 0
    assert runner.calls == [
        "fetch prices --dry-run", "fetch edgar --dry-run", "fetch macro --dry-run",
        "fetch fed --dry-run", "fetch news --dry-run",
        "features build --plan", "features build-xs --plan",
    ]
    assert not (tmp_path / "logs").exists() and not (tmp_path / "data" / "refresh.lock").exists()
    assert latest_model_id(models_dir) == "model_20261205_090000"


def test_parse_incremental_line() -> None:
    assert parse_incremental(
        "Incremental: skipped=10 recomputed=3 (config=1, late_data=2) new=4"
    ) == {"skipped": 10, "recomputed": 3, "new": 4, "reasons": {"config": 1, "late_data": 2}}


# --------------------------------------------------------------------------- prune


def test_prune_keeps_newest_latest_and_unscored_models(tmp_path: Path) -> None:
    root = tmp_path / "models"
    names = [f"model_2026120{i}_090000" for i in range(1, 7)]
    for name in names:
        make_model(root, name)
    set_latest(root, names[0])
    protected = {names[0]: "models/latest.json", names[1]: "referenced by 1 unscored row"}
    delete, kept = prune_plan(root, 2, protected)
    assert delete == names[2:4]
    assert set(kept) == {names[0], names[1], names[4], names[5]}
    with pytest.raises(ModelRegistryError):
        delete_models(root, [names[0]], protected)
    with pytest.raises(ModelRegistryError):
        delete_models(root, ["../elsewhere"], protected)
    assert delete_models(root, delete, protected) == names[2:4]
    assert sorted(item.name for item in root.iterdir() if item.is_dir()) == [
        names[0], names[1], names[4], names[5]
    ]


def test_models_prune_without_yes_only_lists(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "models"
    names = [f"model_2026120{i}_090000" for i in range(1, 5)]
    for name in names:
        make_model(root, name)
    set_latest(root, names[0])
    monkeypatch.setattr(registry, "MODELS_DIR", root)
    monkeypatch.setattr(cli, "_unscored_log_models", lambda: {names[1]: "unscored rows"})
    result = CliRunner().invoke(cli.app, ["models", "prune", "--keep", "1"])
    assert result.exit_code == 0, result.output
    assert f"WOULD delete  {names[2]}" in result.output
    assert "rerun with --yes" in result.output
    assert all((root / name).is_dir() for name in names)
    result = CliRunner().invoke(cli.app, ["models", "prune", "--keep", "1", "--yes"])
    assert result.exit_code == 0, result.output
    assert sorted(item.name for item in root.iterdir() if item.is_dir()) == [
        names[0], names[1], names[3]
    ]


# --------------------------------------------------------------------------- installer


def test_installer_dry_run_prints_the_saturday_schedule() -> None:
    script = PROJECT_ROOT / "scripts" / "install_weekly_refresh.sh"
    result = subprocess.run(
        ["bash", str(script), "--dry-run"], capture_output=True, text=True, check=True
    )
    out = result.stdout
    assert "DRY RUN" in out and "every Saturday at 10:00" in out
    assert "<key>Weekday</key>\n    <integer>6</integer>" in out
    assert "<key>Hour</key>\n    <integer>10</integer>" in out
    assert "<key>Minute</key>\n    <integer>0</integer>" in out
    assert f"<string>{PROJECT_ROOT}/run_pipeline.sh</string>" in out
    assert "launchctl list | grep stockforecast" in out
    plist = Path.home() / "Library" / "LaunchAgents" / "com.stockforecast.refresh.plist"
    assert str(plist) in out


def test_uninstaller_dry_run_changes_nothing() -> None:
    script = PROJECT_ROOT / "scripts" / "uninstall_weekly_refresh.sh"
    result = subprocess.run(
        ["bash", str(script), "--dry-run"], capture_output=True, text=True, check=True
    )
    assert "DRY RUN" in result.stdout and "launchctl bootout" in result.stdout
