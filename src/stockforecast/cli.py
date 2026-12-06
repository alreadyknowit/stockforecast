"""Command line interface for stockforecast."""

from datetime import date
from pathlib import Path

import typer

from stockforecast import __version__
from stockforecast.calendar_utils import gradeable_until, weekly_grid
from stockforecast.settings import load_settings
from stockforecast.store import Store

app = typer.Typer(help="Tools for the stockforecast project.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect project configuration.", no_args_is_help=True)
store_app = typer.Typer(help="Initialize and inspect the local DuckDB store.", no_args_is_help=True)
report_app = typer.Typer(help="Print stored-data reports.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(store_app, name="store")
app.add_typer(report_app, name="report")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@config_app.command("show")
def config_show() -> None:
    """Print resolved settings and tickers, with secrets masked."""
    resolved = load_settings()
    typer.echo("Settings:")
    for key, value in resolved.public_settings().items():
        typer.echo(f"  {key}: {value}")
    typer.echo("Tickers:")
    for ticker in resolved.tickers:
        typer.echo(
            f"  {ticker.ticker}: sector={ticker.sector}, sector_etf={ticker.sector_etf}"
        )


@app.command()
def window(
    today: date | None = typer.Option(default=None, help="Reference date in YYYY-MM-DD format."),
) -> None:
    """Print the configured warmup and forecast window dates."""
    resolved = load_settings()
    reference_date = today or date.today()
    grid = weekly_grid(
        reference_date,
        warmup_weeks=resolved.settings.warmup_weeks,
        window_weeks=resolved.settings.window_weeks,
    )
    first_window_index = resolved.settings.warmup_weeks
    rows = [
        ("First grid date", grid[0].date if grid else None),
        (
            "Last warmup date",
            grid[first_window_index - 1].date if first_window_index and grid else None,
        ),
        (
            "First window date",
            grid[first_window_index].date if first_window_index < len(grid) else None,
        ),
        ("Last grid date", grid[-1].date if grid else None),
        ("Total weeks", len(grid)),
        (
            "Gradeable until",
            gradeable_until(reference_date, resolved.settings.horizon_weeks),
        ),
    ]
    label_width = max(len(label) for label, _ in rows)
    for label, value in rows:
        typer.echo(f"{label:<{label_width}}  {value if value is not None else 'N/A'}")


@store_app.command("init")
def store_init() -> None:
    """Create the configured DuckDB file and schema."""
    data_dir = load_settings().settings.data_dir
    with Store(data_dir) as store:
        typer.echo(f"Initialized store: {store.db_path}")


@store_app.command("info")
def store_info() -> None:
    """Print the store file path, size, and table counts."""
    data_dir = load_settings().settings.data_dir
    with Store(data_dir) as store:
        typer.echo(f"Store file: {store.db_path}")
        typer.echo(f"Size: {store.db_path.stat().st_size} bytes")
        for table, count in store.table_counts().items():
            typer.echo(f"{table}: {count}")
        typer.echo(f"Distinct (scope, dataset, key): {store.distinct_observation_keys()}")


@report_app.command("coverage")
def report_coverage(
    scope: str | None = typer.Option(None, "--scope", help="Filter by scope."),
    dataset: str | None = typer.Option(None, "--dataset", help="Filter by dataset."),
    key: str | None = typer.Option(None, "--key", help="Filter by key."),
    status: str | None = typer.Option(None, "--status", help="Filter by OK, MISSING, or ERROR."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Also write the report to this CSV."),
) -> None:
    """Print merged coverage-ledger ranges."""
    normalized_status = status.upper() if status is not None else None
    if normalized_status is not None and normalized_status not in {"OK", "MISSING", "ERROR"}:
        raise typer.BadParameter("status must be OK, MISSING, or ERROR", param_hint="--status")

    data_dir = load_settings().settings.data_dir
    with Store(data_dir) as store:
        report = store.coverage_report(
            scope=scope,
            dataset=dataset,
            key=key,
            status=normalized_status,
        )
        if csv_path is not None:
            report.to_csv(csv_path, index=False)
        if report.empty:
            typer.echo("No coverage records yet.")
            return
        typer.echo(report.to_string(index=False))
