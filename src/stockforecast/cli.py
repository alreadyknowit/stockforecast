"""Command line interface for stockforecast."""

from datetime import date

import typer

from stockforecast import __version__
from stockforecast.calendar_utils import gradeable_until, weekly_grid
from stockforecast.settings import load_settings

app = typer.Typer(help="Tools for the stockforecast project.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect project configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")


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
