"""Command line interface for stockforecast."""

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import typer

from stockforecast import __version__
from stockforecast.calendar_utils import (
    gradeable_until,
    grid_trading_date,
    last_complete_friday,
    trading_days,
    weekly_grid,
)
from stockforecast.ingest.prices import fetch_prices
from stockforecast.settings import load_settings
from stockforecast.store import Store

app = typer.Typer(help="Tools for the stockforecast project.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect project configuration.", no_args_is_help=True)
store_app = typer.Typer(help="Initialize and inspect the local DuckDB store.", no_args_is_help=True)
report_app = typer.Typer(help="Print stored-data reports.", no_args_is_help=True)
fetch_app = typer.Typer(help="Fetch data from configured sources.", no_args_is_help=True)
prices_app = typer.Typer(help="Inspect stored daily prices.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(store_app, name="store")
app.add_typer(report_app, name="report")
app.add_typer(fetch_app, name="fetch")
app.add_typer(prices_app, name="prices")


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


def _price_symbols(config: object, ticker_filter: list[str] | None) -> list[tuple[str, str]]:
    configured_tickers = config.tickers
    wanted = {symbol.upper() for symbol in ticker_filter} if ticker_filter else None
    known = {ticker.ticker.upper() for ticker in configured_tickers}
    unknown = sorted(wanted - known) if wanted is not None else []
    if unknown:
        raise typer.BadParameter(f"not found in configs/tickers.yaml: {', '.join(unknown)}")
    selected = [
        ticker for ticker in configured_tickers
        if wanted is None or ticker.ticker.upper() in wanted
    ]
    result = [("ticker", ticker.ticker.upper()) for ticker in selected]
    result.extend(sorted({("sector", ticker.sector_etf.upper()) for ticker in selected}))
    result.extend(("global", benchmark.upper()) for benchmark in config.settings.benchmarks)
    return list(dict.fromkeys(result))


def _price_range(today: date, weeks_back: int, buffer_days: int) -> tuple[date, date]:
    if weeks_back <= 0:
        raise typer.BadParameter("--weeks-back must be greater than zero")
    first_friday = last_complete_friday(today) - timedelta(weeks=weeks_back - 1)
    start = first_friday - timedelta(days=buffer_days)
    end = today
    now = datetime.now(timezone.utc)
    close_time = datetime.combine(today, time(hour=21), tzinfo=timezone.utc)
    if today.weekday() < 5 and now < close_time:
        end -= timedelta(days=1)
    return start, end


def _print_fetch_summaries(summaries: list[object]) -> None:
    fetched_anything = False
    for summary in summaries:
        identity = f"{summary.scope}/{summary.key}"
        if summary.nothing_to_fetch:
            typer.echo(f"{identity}: nothing to fetch")
            continue
        fetched_anything = True
        ranges = ", ".join(summary.ranges_fetched) if summary.ranges_fetched else "none"
        typer.echo(f"{identity}: ranges fetched: {ranges}; rows written: {summary.rows_written}")
        for reason in summary.missing:
            typer.echo(f"  MISSING: {reason}")
        for reason in summary.errors:
            typer.echo(f"  ERROR: {reason}")
    if not fetched_anything:
        typer.echo("There is nothing to fetch.")


@fetch_app.command("prices")
def fetch_prices_command(
    tickers: str | None = typer.Option(
        None, "--tickers", help="Comma-separated configured stocks."
    ),
    weeks_back: int | None = typer.Option(None, "--weeks-back", min=1),
    retry_missing: bool = typer.Option(False, "--retry-missing"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Fetch uncovered daily prices for stocks, sector ETFs, and benchmarks."""
    config = load_settings()
    grid_length = weeks_back or (config.settings.warmup_weeks + config.settings.window_weeks)
    if grid_length <= 0:
        raise typer.BadParameter("configured weekly grid must contain at least one week")
    selected_tickers = (
        [value.strip().upper() for value in tickers.split(",") if value.strip()]
        if tickers is not None
        else None
    )
    symbols = _price_symbols(config, selected_tickers)
    start, end = _price_range(date.today(), grid_length, config.settings.price_buffer_days)
    if end < start:
        typer.echo(f"No closed price dates in range {start} through today.")
        return

    if dry_run:
        db_path = Path(config.settings.data_dir) / "store.duckdb"
        store = Store(config.settings.data_dir, read_only=True) if db_path.is_file() else None
        try:
            for scope, symbol in symbols:
                ranges = (
                    store.missing_ranges(
                        scope,
                        "price_daily",
                        symbol,
                        start,
                        end,
                        retry_missing=retry_missing,
                    )
                    if store is not None
                    else [(start, end)]
                )
                if not ranges:
                    typer.echo(f"{scope}/{symbol}: no ranges would be fetched")
                else:
                    formatted = ", ".join(f"{left} through {right}" for left, right in ranges)
                    typer.echo(f"{scope}/{symbol}: WOULD fetch {formatted}")
        finally:
            if store is not None:
                store.close()
        return

    with Store(config.settings.data_dir) as store:
        summaries = fetch_prices(
            store,
            symbols,
            start,
            end,
            tiingo_api_key=(
                config.secrets["TIINGO_API_KEY"].get_secret_value()
                if config.secrets["TIINGO_API_KEY"]
                else None
            ),
            retry_missing=retry_missing,
            symbol_delay_seconds=config.settings.price_symbol_delay_seconds,
        )
    _print_fetch_summaries(summaries)


@prices_app.command("weekly")
def prices_weekly(
    ticker: str,
    today: date | None = typer.Option(None, "--today", help="Reference date in YYYY-MM-DD format."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the weekly view to CSV."),
) -> None:
    """Print weekly price rows mapped to real SPY trading dates."""
    config = load_settings()
    reference_date = today or date.today()
    grid = weekly_grid(
        reference_date,
        warmup_weeks=config.settings.warmup_weeks,
        window_weeks=config.settings.window_weeks,
    )
    if not grid:
        typer.echo("The configured weekly grid is empty.")
        return
    first_monday = grid[0].date - timedelta(days=4)
    last_friday = grid[-1].date
    store_path = Path(config.settings.data_dir) / "store.duckdb"
    if not store_path.is_file():
        raise typer.BadParameter(
            "price data is not stored yet; run `stockforecast fetch prices` first"
        )
    with Store(config.settings.data_dir, read_only=True) as store:
        dates = trading_days(store, first_monday, last_friday)
        ticker_prices = store.query_observations(
            scope="ticker",
            dataset="price_daily",
            key=ticker.upper(),
            field="close",
            event_from=first_monday,
            event_to=last_friday,
        )

    closes: dict[date, float] = {}
    for row in ticker_prices.itertuples(index=False):
        event_day = pd.Timestamp(row.event_time).date()
        closes[event_day] = float(row.value_num)

    rows: list[dict[str, object]] = []
    for week in grid:
        trading_day = grid_trading_date(week.date, dates)
        week_start = week.date - timedelta(days=4)
        days_in_week = [day for day in dates if week_start <= day <= week.date]
        available_closes = [closes[day] for day in days_in_week if day in closes]
        rows.append(
            {
                "grid_friday": week.date,
                "trading_date": trading_day,
                "close": closes.get(trading_day, "MISSING"),
                "weekly_average_close": (
                    sum(available_closes) / len(available_closes)
                    if available_closes
                    else "MISSING"
                ),
                "trading_days": len(days_in_week),
            }
        )
    result = pd.DataFrame(rows)
    if csv_path is not None:
        result.to_csv(csv_path, index=False)
    typer.echo(result.to_string(index=False))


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
