"""One command that brings data, features, dataset, models, evaluation and the
prediction log up to date, safely and incrementally (`python -m stockforecast refresh`).

Steps, in order, each timed; the first failure stops the run:

1. universe check (any FAIL stops; configs/tickers.yaml is never edited here)
2. fetch prices, edgar, macro, fed, news (incremental; skipped by --skip-fetch)
3. features score-news; features build; features build-xs (incremental)
4. dataset build; dataset leak-check
5. train modules --all; train combine; train final --no-promote (skipped by --no-train)
6. report eval --model <new model>
7. promotion: models/latest.json moves to the new model only when 4-6 succeeded
8. predict score; predict TICKERS --no-fetch (with --predict)

Each step runs as its own ``python -m stockforecast ...`` process; tests inject a
fake runner. A lock file (data/refresh.lock) prevents concurrent runs; every run
writes logs/refresh_<UTC ts>.log and .json.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stockforecast.settings import PROJECT_ROOT

Echo = Callable[[str], None]
# A runner executes one CLI command (argv after `python -m stockforecast`), sends
# every output line to the echo callable, and returns the exit code.
Runner = Callable[[list[str], Echo], int]

LOCK_NAME = "refresh.lock"
LOG_DIR = PROJECT_ROOT / "logs"


# --------------------------------------------------------------------------- lock


class LockHeld(RuntimeError):
    """Another refresh is running."""


def pid_running(pid: int) -> bool:
    """True when a process with this pid exists (signal 0 probes without signalling)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {"pid": -1, "started_at": None, "unreadable": True}
    return payload if isinstance(payload, dict) else {"pid": -1, "started_at": None}


class RefreshLock:
    """data/refresh.lock holding {"pid", "started_at"}; a lock whose pid is gone is stale."""

    def __init__(self, path: Path, pid_alive: Callable[[int], bool] = pid_running) -> None:
        self.path = Path(path)
        self.pid_alive = pid_alive
        self.held = False

    def status(self) -> tuple[str, dict[str, Any] | None]:
        """('free' | 'held' | 'stale', lock contents)."""
        payload = read_lock(self.path)
        if payload is None:
            return "free", None
        pid = int(payload.get("pid") or -1)
        return ("held" if self.pid_alive(pid) else "stale"), payload

    def acquire(self, echo: Echo, now: datetime) -> None:
        state, payload = self.status()
        if state == "held":
            raise LockHeld(
                f"another refresh is running (pid {payload.get('pid')}, started "
                f"{payload.get('started_at')}); lock file {self.path}"
            )
        if state == "stale":
            echo(
                f"Stale lock removed: {self.path} (pid {payload.get('pid')} is not running, "
                f"started {payload.get('started_at')})"
            )
            self.path.unlink(missing_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise LockHeld(f"lock file {self.path} appeared while starting") from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "started_at": now.isoformat()}, stream)
        self.held = True

    def release(self) -> None:
        if self.held:
            payload = read_lock(self.path)
            if payload is not None and int(payload.get("pid") or -1) == os.getpid():
                self.path.unlink(missing_ok=True)
            self.held = False


# --------------------------------------------------------------------------- steps


@dataclass(frozen=True)
class RefreshOptions:
    dry_run: bool = False
    skip_fetch: bool = False
    no_train: bool = False
    predict: tuple[str, ...] = ()


@dataclass
class StepRecord:
    group: int
    name: str
    argv: list[str]
    status: str = "pending"  # ok | failed | skipped | planned
    exit_code: int | None = None
    seconds: float = 0.0
    note: str = ""


@dataclass
class RefreshResult:
    exit_code: int = 0
    steps: list[StepRecord] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    previous_model: str | None = None
    new_model: str | None = None
    promoted_model: str | None = None
    promotion_note: str = ""
    stopped_at: str | None = None
    stop_reason: str = ""
    summary: list[str] = field(default_factory=list)

    def to_json(self, started_at: datetime, finished_at: datetime) -> dict[str, Any]:
        return {
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "seconds": round((finished_at - started_at).total_seconds(), 1),
            "exit_code": self.exit_code,
            "status": "success" if self.exit_code == 0 else "failed",
            "stopped_at": self.stopped_at,
            "stop_reason": self.stop_reason,
            "steps": [
                {
                    "group": step.group,
                    "name": step.name,
                    "command": " ".join(step.argv),
                    "status": step.status,
                    "exit_code": step.exit_code,
                    "seconds": round(step.seconds, 1),
                    "note": step.note,
                }
                for step in self.steps
            ],
            "counts": self.counts,
            "previous_model": self.previous_model,
            "new_model": self.new_model,
            "promoted_model": self.promoted_model,
            "promotion_note": self.promotion_note,
            "summary": self.summary,
        }


FETCH_STEPS = ("prices", "edgar", "macro", "fed", "news")


def planned_steps(options: RefreshOptions) -> list[tuple[int, str, list[str]]]:
    """(group, name, argv) of every step in order; step 6's model id is filled in later."""
    steps: list[tuple[int, str, list[str]]] = [(1, "universe check", ["universe", "check"])]
    steps += [(2, f"fetch {name}", ["fetch", name]) for name in FETCH_STEPS]
    steps += [
        (3, "features score-news", ["features", "score-news"]),
        (3, "features build", ["features", "build"]),
        (3, "features build-xs", ["features", "build-xs"]),
        (4, "dataset build", ["dataset", "build"]),
        (4, "dataset leak-check", ["dataset", "leak-check"]),
        (5, "train modules", ["train", "modules", "--all"]),
        (5, "train combine", ["train", "combine"]),
        (5, "train final", ["train", "final", "--no-promote"]),
        (6, "report eval", ["report", "eval", "--model", "<new model>"]),
        (7, "promotion", []),
        (8, "predict score", ["predict", "score"]),
    ]
    if options.predict:
        steps.append((8, "predict", ["predict", *options.predict, "--no-fetch"]))
    return steps


def subprocess_runner(argv: list[str], echo: Echo) -> int:
    """Run ``python -m stockforecast <argv>`` in the project root, streaming its output."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    process = subprocess.Popen(
        [sys.executable, "-m", "stockforecast", *argv],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert process.stdout is not None
    for line in process.stdout:
        echo(line.rstrip("\n"))
    return process.wait()


# --------------------------------------------------------------------------- parsing

_NUMBER_PATTERNS = (
    re.compile(r"rows written[:=] ?(\d+)"),
    re.compile(r"facts written=(\d+)"),
    re.compile(r"filings written=(\d+)"),
    re.compile(r"articles written=(\d+)"),
    re.compile(r"items scored: (\d+)"),
)


def _sum_written(lines: list[str]) -> int:
    total = 0
    for line in lines:
        for pattern in _NUMBER_PATTERNS:
            total += sum(int(value) for value in pattern.findall(line))
    return total


def parse_incremental(line: str) -> dict[str, Any]:
    """Parse an 'Incremental...: skipped=A recomputed=B (r=n, ...) new=C' line."""
    result: dict[str, Any] = {}
    for key in ("skipped", "recomputed", "new"):
        match = re.search(rf"\b{key}=(\d+)", line)
        if match:
            result[key] = int(match.group(1))
    reasons = re.search(r"\(([^)]*)\)", line)
    if reasons and reasons.group(1) != "none":
        pairs = [item.split("=") for item in reasons.group(1).split(", ") if "=" in item]
        result["reasons"] = {name.strip(): int(value) for name, value in pairs}
    return result


def universe_failures(lines: list[str]) -> list[str]:
    """Ticker lines of a universe check whose status column is FAIL."""
    return [line.strip() for line in lines if re.match(r"^\S+\s+\S.*?\s+FAIL\s+", line)]


def step_counts(name: str, lines: list[str]) -> dict[str, Any]:
    if name.startswith("fetch ") or name == "features score-news":
        return {"written": _sum_written(lines)}
    if name in ("features build", "features build-xs"):
        prefix = "Incremental (xs" if name.endswith("-xs") else "Incremental:"
        for line in lines:
            if line.startswith(prefix):
                return parse_incremental(line)
        return {}
    if name == "dataset build":
        for line in lines:
            match = re.match(r"Rows: (\d+) = (\d+) tickers x (\d+) grid weeks", line)
            if match:
                return {
                    "rows": int(match.group(1)),
                    "tickers": int(match.group(2)),
                    "grid_weeks": int(match.group(3)),
                }
    if name == "dataset leak-check":
        for line in lines:
            match = re.match(r"Violations: (\d+)", line)
            if match:
                return {"violations": int(match.group(1))}
    return {}


# --------------------------------------------------------------------------- run


def _clock() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RefreshContext:
    """What a refresh needs from the outside; tests replace every part."""

    runner: Runner = subprocess_runner
    echo: Echo = print
    models_dir: Path = PROJECT_ROOT / "models"
    data_dir: Path = PROJECT_ROOT / "data"
    clock: Callable[[], datetime] = _clock
    timer: Callable[[], float] = time.monotonic
    summarize: Callable[[RefreshResult], list[str]] | None = None


def _run_step(
    context: RefreshContext, result: RefreshResult, group: int, name: str, argv: list[str]
) -> tuple[bool, list[str]]:
    echo = context.echo
    record = StepRecord(group=group, name=name, argv=argv)
    result.steps.append(record)
    echo("=" * 70)
    echo(f"[{group}] {name}: python -m stockforecast {' '.join(argv)}   "
         f"[{context.clock():%Y-%m-%d %H:%M:%S} UTC]")
    echo("-" * 70)
    lines: list[str] = []

    def capture(line: str) -> None:
        lines.append(line)
        echo(line)

    started = context.timer()
    try:
        code = context.runner(argv, capture)
    except Exception as error:  # noqa: BLE001 - reported as the step's failure
        capture(f"ERROR: {type(error).__name__}: {error}")
        code = 1
    record.seconds = context.timer() - started
    record.exit_code = code
    record.status = "ok" if code == 0 else "failed"
    counts = step_counts(name, lines)
    if counts:
        result.counts[name] = counts
    echo(f"[{group}] {name}: exit code {code}, {record.seconds:.1f}s")
    return code == 0, lines


def _skip(result: RefreshResult, group: int, name: str, argv: list[str], note: str) -> None:
    result.steps.append(StepRecord(group, name, argv, status="skipped", note=note))


def run_refresh(options: RefreshOptions, context: RefreshContext) -> RefreshResult:
    """Run the refresh steps (no lock or log handling: see ``refresh_command``)."""
    from stockforecast.models.registry import (
        ModelRegistryError,
        latest_model_id,
        model_ids,
        set_latest,
    )

    result = RefreshResult()
    echo = context.echo
    result.previous_model = latest_model_id(context.models_dir)

    def stop(name: str, reason: str) -> RefreshResult:
        result.exit_code = 1
        result.stopped_at = name
        result.stop_reason = reason
        result.promotion_note = (
            f"models/latest.json stays on {result.previous_model or 'none'}: refresh stopped "
            f"at '{name}' ({reason})"
        )
        return result

    for group, name, argv in planned_steps(options):
        if group == 2 and options.skip_fetch:
            _skip(result, group, name, argv, "--skip-fetch")
            continue
        if group in (5, 6, 7) and options.no_train:
            _skip(result, group, name, argv, "--no-train")
            if group == 7:
                result.promotion_note = (
                    f"--no-train: no new model; models/latest.json stays on "
                    f"{result.previous_model or 'none'}"
                )
            continue
        if group == 7:
            started = context.timer()
            try:
                result.promoted_model = set_latest(context.models_dir, result.new_model)
            except ModelRegistryError as error:
                result.steps.append(StepRecord(7, name, [], "failed", 1, 0.0, str(error)))
                return stop(name, str(error))
            result.promotion_note = (
                f"models/latest.json: {result.previous_model or 'none'} -> {result.promoted_model}"
                " (dataset build, leak-check, training and evaluation succeeded)"
            )
            result.steps.append(
                StepRecord(7, name, [], "ok", 0, context.timer() - started, result.promotion_note)
            )
            echo(f"[7] promotion: {result.promotion_note}")
            continue
        if group == 5 and name == "train final":
            before = set(model_ids(context.models_dir))
        if group == 6:
            argv = ["report", "eval", "--model", str(result.new_model)]
        ok, lines = _run_step(context, result, group, name, argv)
        if not ok:
            if name == "universe check":
                failures = universe_failures(lines)
                reason = (
                    f"{len(failures)} ticker(s) FAIL the universe check: "
                    + "; ".join(failures)
                    + ". Edit configs/tickers.yaml (remove or fix them; "
                    "configs/tickers_checked.yaml holds the passing copy) and rerun."
                    if failures
                    else "universe check failed (see its output above)"
                )
            elif name == "dataset leak-check":
                violations = result.counts.get(name, {}).get("violations")
                reason = f"leak-check found {violations} violation(s)" if violations else (
                    "leak-check failed"
                )
            else:
                reason = f"`python -m stockforecast {' '.join(argv)}` exited non-zero"
            return stop(name, reason)
        if group == 5 and name == "train final":
            created = sorted(set(model_ids(context.models_dir)) - before)
            if len(created) != 1:
                return stop(name, f"expected one new model folder, found {created or 'none'}")
            result.new_model = created[0]
            result.counts["new_model"] = result.new_model
    return result


def plan_refresh(options: RefreshOptions, context: RefreshContext, lock: RefreshLock) -> int:
    """--dry-run: print the steps and what each would fetch or rebuild; change nothing."""
    from stockforecast.models.registry import latest_model_id

    echo = context.echo
    state, payload = lock.status()
    echo(f"DRY RUN: nothing is fetched, written, trained or promoted. Lock file: {lock.path} "
         f"({state}{'' if payload is None else ', pid ' + str(payload.get('pid'))})")
    latest = latest_model_id(context.models_dir)
    code = 0
    for group, name, argv in planned_steps(options):
        prefix = f"[{group}] {name}"
        if group == 2 and options.skip_fetch:
            echo(f"{prefix}: skipped (--skip-fetch)")
            continue
        if group in (5, 6, 7) and options.no_train:
            echo(f"{prefix}: skipped (--no-train)")
            continue
        if group == 1:
            echo(f"{prefix}: WOULD run `universe check` (network; any FAIL stops the refresh)")
        elif group == 2 or name in ("features build", "features build-xs"):
            dry = [*argv, "--dry-run"] if group == 2 else [*argv, "--plan"]
            echo("=" * 70)
            echo(f"{prefix}: python -m stockforecast {' '.join(dry)}")
            code_step = context.runner(dry, echo)
            if code_step != 0:
                echo(f"{prefix}: dry-run listing exited {code_step}")
                code = code_step
            if name == "features build-xs":
                echo("  (plus every as_of whose base rows the features build above recomputes)")
        elif name == "features score-news":
            echo(f"{prefix}: WOULD score headlines that have no FinBERT score yet")
        elif name == "dataset build":
            echo(f"{prefix}: WOULD rebuild the derived dataset in full (`dataset build`)")
        elif name == "dataset leak-check":
            echo(f"{prefix}: WOULD run `dataset leak-check` (any violation stops the refresh)")
        elif group == 5:
            echo(f"{prefix}: WOULD run `{' '.join(argv)}`")
        elif group == 6:
            echo(f"{prefix}: WOULD run `report eval --model <the new model>`")
        elif group == 7:
            echo(f"{prefix}: WOULD move models/latest.json from {latest or 'none'} to the new "
                 "model if steps 4-6 succeed")
        else:
            echo(f"{prefix}: WOULD run `{' '.join(argv)}`")
    return code


# --------------------------------------------------------------------------- summary


def _model_info(models_dir: Path, model: str | None) -> dict[str, Any] | None:
    if not model:
        return None
    folder = Path(models_dir) / model
    info_path = folder / "info.json"
    if not info_path.is_file():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    weights_path = folder / "weights.json"
    if weights_path.is_file():
        info["_weights"] = json.loads(weights_path.read_text(encoding="utf-8"))
    return info


def _r2(summary: dict[str, Any], target: str) -> str:
    item = (summary.get("skill") or {}).get(target)
    if not item or item.get("r2_vs_zero") is None:
        return "NA"
    low, high = item.get("r2_ci_low"), item.get("r2_ci_high")
    ci = "" if low is None or high is None else f" [{low:+.3f}, {high:+.3f}]"
    return f"{item['r2_vs_zero']:+.3f}{ci}"


def model_columns(info: dict[str, Any] | None) -> dict[str, str]:
    """The comparison rows of one model, from info.json (eval_summary) and weights.json."""
    if info is None:
        return {}
    summary = info.get("eval_summary") or {}
    ic = summary.get("ic") or {}
    coverage = (summary.get("coverage") or {}).get("0.9") or {}
    weights = info.get("_weights") or {}
    level = summary.get("ci_level")
    w_zero = ", ".join(
        f"{part} {weights[part]['w_zero']:.3f}"
        for part in ("excess", "spy")
        if part in weights and weights[part].get("w_zero") is not None
    )
    ic_text = "NA (not in this model's eval summary)"
    if ic.get("mean") is not None:
        ci = (
            f" [{ic['ci_low']:+.3f}, {ic['ci_high']:+.3f}]"
            if ic.get("ci_low") is not None and ic.get("ci_high") is not None
            else ""
        )
        ic_text = f"{ic['mean']:+.3f}{ci} ({ic.get('dates')} dates)"
    return {
        "label_until": str(info.get("label_until") or "NA")[:16],
        "rows (dataset / label OK)": (
            f"{(info.get('rows') or {}).get('dataset', 'NA')} / "
            f"{(info.get('rows') or {}).get('label_ok', 'NA')}"
        ),
        "eval": (
            f"{summary.get('eval_id', 'none')}: {summary.get('scored_rows', 'NA')} rows, "
            f"{summary.get('scored_dates', 'NA')} dates"
            if summary
            else "no evaluation attached"
        ),
        f"y_total R2 vs zero ({level:.0%} CI)" if level else "y_total R2 vs zero": _r2(
            summary, "y_total"
        ),
        f"y_excess R2 vs zero ({level:.0%} CI)" if level else "y_excess R2 vs zero": _r2(
            summary, "y_excess"
        ),
        "IC mean (y_excess)": ic_text,
        "90% interval coverage": (
            f"{coverage['coverage']:.1%} (n {coverage.get('n')})"
            if coverage.get("coverage") is not None
            else "NA"
        ),
        "w_zero": w_zero or "NA",
    }


def comparison_lines(previous: dict[str, Any] | None, new: dict[str, Any] | None,
                     previous_id: str | None, new_id: str | None) -> list[str]:
    left, right = model_columns(previous), model_columns(new)
    if not left and not right:
        return ["Models: none to compare."]
    labels = list(dict.fromkeys([*left, *right]))
    width = max(len(label) for label in labels)
    head_left = f"previous {previous_id or 'none'}"
    head_right = f"new {new_id}" if new_id else "new: none (no model trained this run)"
    column = max([len(head_left)] + [len(value) for value in left.values()]) + 2
    lines = [f"  {'':<{width}}  {head_left:<{column}}{head_right}"]
    for label in labels:
        lines.append(
            f"  {label:<{width}}  {left.get(label, '-'):<{column}}{right.get(label, '-')}"
        )
    return lines


def summary_lines(result: RefreshResult, models_dir: Path, data_dir: Path) -> list[str]:
    """New labeled weeks, rows added, model comparison, prediction-log totals."""
    import pandas as pd

    from stockforecast.train.dataset import DatasetError, load_latest

    lines: list[str] = []
    previous = _model_info(models_dir, result.previous_model)
    new = _model_info(models_dir, result.new_model)
    reference = previous
    try:
        loaded = load_latest(data_dir)
    except DatasetError as error:
        loaded = None
        lines.append(f"Dataset: {error}")
    if loaded is not None:
        frame = loaded.frame
        ok = frame.loc[frame["label_status"] == "OK"]
        until = (reference or {}).get("label_until")
        if until:
            times = pd.to_datetime(ok["label_available_time"], utc=True)
            cut = pd.Timestamp(until)
            cut = cut.tz_convert("UTC") if cut.tzinfo else cut.tz_localize("UTC")
            fresh = ok.loc[times > cut]
            days = sorted(set(fresh["grid_date"]))
            span = f" ({days[0]}..{days[-1]})" if days else ""
            lines.append(
                f"New labeled weeks since {result.previous_model} (label_until {until[:16]}): "
                f"{len(days)}{span}; {len(fresh)} newly labeled rows"
            )
        else:
            lines.append("New labeled weeks: no previous model to compare with.")
        base_rows = (reference or {}).get("rows") or {}
        delta = (
            f" ({len(frame) - base_rows['dataset']:+d} vs the previous model's dataset)"
            if "dataset" in base_rows else ""
        )
        delta_ok = (
            f" ({len(ok) - base_rows['label_ok']:+d})" if "label_ok" in base_rows else ""
        )
        lines.append(
            f"Dataset rows: {len(frame)}{delta}; label OK: {len(ok)}{delta_ok}; grid "
            f"{loaded.manifest['grid']['first']}..{loaded.manifest['grid']['last']} "
            f"({loaded.manifest['grid']['weeks']} weeks)"
        )
    for name in ("features build", "features build-xs"):
        counts = result.counts.get(name)
        if counts:
            reasons = ", ".join(
                f"{k}={v}" for k, v in sorted((counts.get("reasons") or {}).items())
            )
            lines.append(
                f"{name}: new {counts.get('new', 0)}, recomputed {counts.get('recomputed', 0)}"
                f"{' (' + reasons + ')' if reasons else ''}, skipped {counts.get('skipped', 0)}"
            )
    fetched = {k: v["written"] for k, v in result.counts.items()
               if k.startswith("fetch ") and isinstance(v, dict) and "written" in v}
    if fetched:
        lines.append(
            "Fetched rows written: " + ", ".join(f"{k[6:]} {v}" for k, v in fetched.items())
        )
    lines.append("Model comparison (from info.json eval_summary and weights.json):")
    lines += comparison_lines(previous, new, result.previous_model, result.new_model)
    lines += prediction_log_lines(data_dir, models_dir)
    return lines


def prediction_log_lines(data_dir: Path, models_dir: Path) -> list[str]:
    from stockforecast.infer.predict import score_log
    from stockforecast.store import Store
    from stockforecast.train.dataset import DatasetError, price_context

    if not (Path(data_dir) / "store.duckdb").is_file():
        return ["Prediction log: no store."]
    with Store(data_dir, read_only=True) as store:
        if not store._has_table("prediction_log"):  # noqa: SLF001
            return ["Prediction log: empty."]
        log = store.read_prediction_log()
        if log.empty:
            return ["Prediction log: empty."]
        try:
            context = price_context(store)
        except DatasetError as error:
            return [f"Prediction log: {len(log)} rows; cannot score ({error})."]
        scored = score_log(store, log, context)
    totals = scored.totals
    line = (
        f"Prediction log: {len(log)} prediction(s) ({log['ticker'].nunique()} tickers, "
        f"{log['model_id'].nunique()} models); scored {totals['count']}, pending "
        f"{totals['pending']}, unscorable {len(scored.unscorable)}"
    )
    if totals.get("count"):
        line += (
            f"; MAE {totals['mae_pct']:.2f}% vs no-change {totals['no_change_mae_pct']:.2f}%"
        )
    lines = [line]
    if not scored.pending.empty:
        upcoming = sorted(set(scored.pending["scorable_from"]))
        lines.append(
            "Next scorable dates: " + ", ".join(upcoming[:5])
            + (f" (+{len(upcoming) - 5} more)" if len(upcoming) > 5 else "")
        )
    else:
        lines.append("Next scorable dates: none pending.")
    return lines


def write_logs(log_dir: Path, stamp: str, text: list[str], record: dict[str, Any]) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    base = log_dir / f"refresh_{stamp}"
    base.with_suffix(".log").write_text("\n".join(text) + "\n", encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str) + "\n",
                                         encoding="utf-8")
    return base


def refresh_command(
    options: RefreshOptions, context: RefreshContext, log_dir: Path = LOG_DIR
) -> int:
    """Lock, run (or plan), summarize and log one refresh; return the exit code."""
    lock = RefreshLock(Path(context.data_dir) / LOCK_NAME)
    if options.dry_run:
        return plan_refresh(options, context, lock)
    started_at = context.clock().replace(microsecond=0)
    stamp = f"{started_at:%Y%m%dT%H%M%SZ}"
    lines: list[str] = []
    outer = context.echo

    def echo(line: str) -> None:
        lines.append(line)
        outer(line)

    context = RefreshContext(**{**context.__dict__, "echo": echo})
    echo(f"Refresh started {started_at.isoformat()} (pid {os.getpid()}); log "
         f"{log_dir / ('refresh_' + stamp)}.log/.json")
    try:
        lock.acquire(echo, started_at)
    except LockHeld as error:
        echo(f"ERROR: {error}")
        result = RefreshResult(exit_code=2, stopped_at="lock", stop_reason=str(error))
        write_logs(log_dir, stamp, lines, result.to_json(started_at, context.clock()))
        return 2
    try:
        result = run_refresh(options, context)
        if context.summarize is not None:
            try:
                result.summary = context.summarize(result)
            except Exception as error:  # noqa: BLE001 - the summary must not hide the result
                result.summary = [f"(summary failed: {type(error).__name__}: {error})"]
        echo("=" * 70)
        echo("SUMMARY")
        for step in result.steps:
            echo(f"  [{step.group}] {step.name:<22} {step.status:<8} {step.seconds:7.1f}s"
                 + (f"  {step.note}" if step.note else ""))
        for line in result.summary:
            echo(line)
        echo(f"Promotion: {result.promotion_note}")
        if result.exit_code == 0:
            echo("Refresh finished: every step succeeded (exit code 0).")
        else:
            echo(f"Refresh STOPPED at '{result.stopped_at}': {result.stop_reason}")
    finally:
        lock.release()
    write_logs(log_dir, stamp, lines, result.to_json(started_at, context.clock()))
    outer(f"Logs: {log_dir / ('refresh_' + stamp)}.log and .json")
    return result.exit_code


__all__ = [
    "LOCK_NAME",
    "LockHeld",
    "RefreshContext",
    "RefreshLock",
    "RefreshOptions",
    "RefreshResult",
    "StepRecord",
    "parse_incremental",
    "pid_running",
    "plan_refresh",
    "planned_steps",
    "refresh_command",
    "run_refresh",
    "step_counts",
    "subprocess_runner",
    "universe_failures",
]
