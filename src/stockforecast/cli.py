"""Command line interface for stockforecast."""

import json
import math
import shutil
import tempfile
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import typer

from stockforecast import __version__
from stockforecast.asof import AsOfPanel, latest_available_time, news_items_to_score
from stockforecast.asof.report import (
    availability_none_summary,
    availability_report,
    availability_show,
    default_availability_grid,
    parse_as_of,
)
from stockforecast.calendar_utils import (
    gradeable_until,
    grid_as_of,
    grid_lengths,
    grid_trading_date,
    last_complete_friday,
    project_grid,
)
from stockforecast.features.build import (
    BUILD_MODULES,
    XS_BASE_MODULES,
    build_cross_section,
    build_feature_values,
)
from stockforecast.features.events import parse_filings
from stockforecast.features.fundamental import compute_fundamentals
from stockforecast.features.incremental import (
    feature_config_hash,
    feature_config_mtime,
    plan_cross_section,
    plan_feature_build,
)
from stockforecast.features.macro import fred_series_titles
from stockforecast.features.registry import feature_registry, load_feature_config
from stockforecast.features.sentiment import FinbertScorer, score_news
from stockforecast.features.service import (
    FeatureService,
)
from stockforecast.features.technical import price_frame
from stockforecast.features.types import (
    ALL_MODULES,
    GLOBAL_MODULES,
    GLOBAL_TICKER,
    TICKER_MODULES,
    XS_MODULE,
    FeatureValue,
)
from stockforecast.features.valuation import market_cap_details
from stockforecast.ingest.edgar import (
    FACT_DATASET,
    FILING_DATASET,
    EdgarClient,
    fact_overview,
    fact_timeline,
    fetch_edgar,
    filing_overview,
    load_concepts,
    read_ticker_cache,
)
from stockforecast.ingest.fred import (
    FRED_DATASET,
    FredClient,
    fetch_macro,
    fred_today,
    load_macro_series,
    macro_list,
    macro_range,
    macro_timeline,
)
from stockforecast.ingest.news import (
    FinnhubClient,
    beyond_history_limit,
    fetch_news,
    history_limit_reason,
    mark_truncated_news_days,
    missing_news_windows,
    month_starts,
    monthly_article_counts,
    news_wanted_range,
    one_day_window_counts,
    stored_articles,
)
from stockforecast.ingest.prices import YahooPriceClient, fetch_prices
from stockforecast.ingest.spf import (
    SPF_DATASET,
    SPFClient,
    SPFRequestError,
    fed_summary_lines,
    fetch_spf,
    read_workbook_layout,
    write_layout_markdown,
)
from stockforecast.progress import ProgressPrinter
from stockforecast.settings import PROJECT_ROOT, load_settings
from stockforecast.store import Store
from stockforecast.train.dataset import (
    DatasetError,
    build_dataset,
    feature_columns,
    leak_check,
    load_latest,
    write_dataset,
)
from stockforecast.train.model_config import load_model_config
from stockforecast.universe import (
    check_universe,
    checked_file_text,
    load_universe,
    sector_totals,
)

app = typer.Typer(help="Tools for the stockforecast project.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect project configuration.", no_args_is_help=True)
store_app = typer.Typer(help="Initialize and inspect the local DuckDB store.", no_args_is_help=True)
report_app = typer.Typer(help="Print stored-data reports.", no_args_is_help=True)
fetch_app = typer.Typer(help="Fetch data from configured sources.", no_args_is_help=True)
prices_app = typer.Typer(help="Inspect stored daily prices.", no_args_is_help=True)
edgar_app = typer.Typer(help="Inspect stored SEC EDGAR data.", no_args_is_help=True)
macro_app = typer.Typer(help="Inspect stored FRED macroeconomic data.", no_args_is_help=True)
spf_app = typer.Typer(help="Inspect Philadelphia Fed SPF data.", no_args_is_help=True)
fed_app = typer.Typer(help="Debug stored SPF and SEP forecasts.", no_args_is_help=True)
news_app = typer.Typer(help="Inspect stored company news.", no_args_is_help=True)
features_app = typer.Typer(help="Build and inspect point-in-time features.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(store_app, name="store")
app.add_typer(report_app, name="report")
app.add_typer(fetch_app, name="fetch")
app.add_typer(prices_app, name="prices")
app.add_typer(edgar_app, name="edgar")
app.add_typer(macro_app, name="macro")
app.add_typer(spf_app, name="spf")
app.add_typer(fed_app, name="fed")
app.add_typer(news_app, name="news")
app.add_typer(features_app, name="features")
universe_app = typer.Typer(help="Check a ticker universe file.", no_args_is_help=True)
app.add_typer(universe_app, name="universe")
asof_app = typer.Typer(help="Inspect information visible at a point in time.", no_args_is_help=True)
app.add_typer(asof_app, name="asof")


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
        typer.echo(f"  {ticker.ticker}: sector={ticker.sector}, sector_etf={ticker.sector_etf}")


@app.command()
def window(
    today: date | None = typer.Option(default=None, help="Reference date in YYYY-MM-DD format."),
) -> None:
    """Print the configured warmup and forecast window dates."""
    resolved = load_settings()
    reference_date = today or date.today()
    grid = project_grid(resolved.settings, reference_date)
    first_window_index = grid_lengths(resolved.settings, reference_date)[0]
    rows = [
        ("Grid mode", resolved.settings.grid_mode),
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
        ticker for ticker in configured_tickers if wanted is None or ticker.ticker.upper() in wanted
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
    grid_length = weeks_back or sum(grid_lengths(config.settings, date.today()))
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
            progress=ProgressPrinter(len(symbols), "rows written", typer.echo),
        )
    _print_fetch_summaries(summaries)


def _require_fred_key(config: object) -> str:
    secret = config.secrets.get("FRED_API_KEY")
    api_key = secret.get_secret_value().strip() if secret else ""
    if not api_key:
        raise typer.BadParameter(
            "FRED_API_KEY is missing; set it in .env before running FRED commands"
        )
    return api_key


def _selected_macro_series(configured: list[object], series_filter: str | None) -> list[object]:
    if series_filter is None:
        return configured
    selected_ids = [value.strip().upper() for value in series_filter.split(",") if value.strip()]
    if not selected_ids:
        raise typer.BadParameter("--series must contain at least one series id")
    by_id = {item.id: item for item in configured}
    unknown = sorted(set(selected_ids) - set(by_id))
    if unknown:
        raise typer.BadParameter(f"not found in configs/macro_series.yaml: {', '.join(unknown)}")
    wanted = set(selected_ids)
    return [item for item in configured if item.id in wanted]


@fetch_app.command("macro")
def fetch_macro_command(
    series_filter: str | None = typer.Option(
        None, "--series", help="Comma-separated configured FRED series ids."
    ),
    retry_missing: bool = typer.Option(False, "--retry-missing"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Fetch uncovered FRED observations and ALFRED real-time vintages."""
    config = load_settings()
    api_key = _require_fred_key(config)
    configured = load_macro_series()
    selected = _selected_macro_series(configured, series_filter)
    today = fred_today()  # FRED's date (America/Chicago), never the local date
    start, end = macro_range(
        today,
        *grid_lengths(config.settings, today),
        config.settings.macro_history_days_before_grid,
    )
    data_dir = Path(config.settings.data_dir)
    if dry_run:
        db_path = data_dir / "store.duckdb"
        store = Store(data_dir, read_only=True) if db_path.is_file() else None
        try:
            for series in selected:
                ranges = (
                    store.missing_ranges(
                        "global",
                        FRED_DATASET,
                        series.id,
                        start,
                        end,
                        retry_missing=retry_missing,
                    )
                    if store is not None
                    else [(start, end)]
                )
                typer.echo(f"{series.id}: WOULD GET series metadata from FRED")
                if not ranges:
                    typer.echo(f"{series.id}: no observation ranges would be fetched")
                    continue
                for range_start, range_end in ranges:
                    endpoint_dates = (
                        f"observation_start={range_start}&observation_end={range_end}"
                        if series.mode == "daily"
                        else f"realtime_start={range_start}&realtime_end={range_end}"
                    )
                    typer.echo(f"{series.id}: WOULD GET observations ({endpoint_dates}, offset=0)")
        finally:
            if store is not None:
                store.close()
        typer.echo("Dry run complete; no network requests or writes made.")
        return

    client = FredClient(
        api_key,
        max_requests_per_second=config.settings.fred_max_requests_per_second,
    )
    with Store(data_dir) as store:
        summaries = fetch_macro(
            store,
            selected,
            start,
            end,
            client,
            retry_missing=retry_missing,
        )
    for summary in summaries:
        identity = f"global/{summary.series_id}"
        if summary.nothing_to_fetch:
            typer.echo(
                f"{identity}: no observation requests; metadata rows written="
                f"{summary.meta_rows_written}"
            )
        else:
            ranges = ", ".join(summary.ranges_fetched)
            typer.echo(
                f"{identity}: ranges fetched: {ranges}; rows written={summary.rows_written}; "
                f"metadata rows written={summary.meta_rows_written}; "
                f"dropped '.'={summary.dropped_missing_values}"
            )
        for reason in summary.missing:
            typer.echo(f"  MISSING: {reason}")
        for reason in summary.errors:
            typer.echo(f"  ERROR: {reason}")


@macro_app.command("list")
def macro_list_command() -> None:
    """List configured series, stored rows, event dates, and coverage status."""
    config = load_settings()
    _require_fred_key(config)
    series_list = load_macro_series()
    db_path = Path(config.settings.data_dir) / "store.duckdb"
    if not db_path.is_file():
        result = pd.DataFrame(
            [
                {
                    "id": series.id,
                    "name": series.name,
                    "mode": series.mode,
                    "rows_stored": 0,
                    "first_event_time": None,
                    "last_event_time": None,
                    "coverage": "no coverage",
                }
                for series in series_list
            ]
        )
    else:
        with Store(config.settings.data_dir, read_only=True) as store:
            result = macro_list(store, series_list)
    typer.echo(result.to_string(index=False))


@macro_app.command("show")
def macro_show(
    series_id: str,
    as_of: date | None = typer.Option(
        None,
        "--as-of",
        help="Keep only the latest vintage available through this date (debugging view only).",
    ),
    last: int | None = typer.Option(None, "--last", min=1, help="Show the last N timeline rows."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the result to CSV."),
) -> None:
    """Show stored values; --as-of is only a debugging view, not the future as-of layer."""
    config = load_settings()
    _require_fred_key(config)
    known = {item.id for item in load_macro_series()}
    normalized_id = series_id.upper()
    if normalized_id not in known:
        raise typer.BadParameter(
            f"not found in configs/macro_series.yaml: {normalized_id}", param_hint="SERIES"
        )
    db_path = Path(config.settings.data_dir) / "store.duckdb"
    if not db_path.is_file():
        result = pd.DataFrame(columns=["event_time", "value", "available_time", "clipped"])
    else:
        with Store(config.settings.data_dir, read_only=True) as store:
            result = macro_timeline(store, normalized_id, as_of=as_of, last=last)
    if csv_path is not None:
        result.to_csv(csv_path, index=False)
    if result.empty:
        typer.echo(f"No stored observations for {normalized_id}.")
    else:
        typer.echo(result.to_string(index=False))


def _require_spf_email(config: object) -> str:
    secret = config.secrets.get("SEC_USER_AGENT_EMAIL")
    email = secret.get_secret_value().strip() if secret else ""
    if not email:
        raise typer.BadParameter(
            "SEC_USER_AGENT_EMAIL is missing; set it in .env before running SPF commands"
        )
    return email


@fetch_app.command("fed")
def fetch_fed_command(
    retry_missing: bool = typer.Option(False, "--retry-missing"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Fetch release-matched SPF forecasts and report SEP fetch guidance."""
    config = load_settings()
    email = _require_spf_email(config)
    today = date.today()
    start, end = macro_range(
        today,
        *grid_lengths(config.settings, today),
        config.settings.macro_history_days_before_grid,
    )
    data_dir = Path(config.settings.data_dir)
    if dry_run:
        store_path = data_dir / "store.duckdb"
        store = Store(data_dir, read_only=True) if store_path.is_file() else None
        try:
            if store is None:
                typer.echo(f"SPF: WOULD check release dates for {start} through {end}")
            else:
                keys = store.connection.execute(
                    "SELECT key FROM coverage WHERE scope = 'global' AND dataset = ? "
                    "UNION SELECT key FROM observations WHERE scope = 'global' AND dataset = ?",
                    [SPF_DATASET, SPF_DATASET],
                ).fetchall()
                known_keys = sorted({str(row[0]) for row in keys})
                if not known_keys:
                    typer.echo(f"SPF: WOULD check release dates for {start} through {end}")
                for key in known_keys:
                    ranges = store.missing_ranges(
                        "global", SPF_DATASET, key, start, end, retry_missing=retry_missing
                    )
                    if not ranges:
                        typer.echo(f"SPF {key}: no ranges would be fetched")
                    else:
                        formatted = ", ".join(f"{left} through {right}" for left, right in ranges)
                        typer.echo(f"SPF {key}: WOULD check release dates for {formatted}")
            typer.echo("Dry run complete; no network requests or writes made.")
        finally:
            if store is not None:
                store.close()
    else:
        client = SPFClient(email)
        with Store(data_dir) as store:
            summary = fetch_spf(
                store,
                start,
                end,
                client,
                data_dir / "cache",
                retry_missing=retry_missing,
            )
        if summary.nothing_to_fetch:
            typer.echo("SPF: nothing to fetch; all requested ranges have coverage.")
        else:
            typer.echo(
                f"SPF: release dates checked for {start} through {end}; "
                f"releases due={', '.join(summary.releases_due) or 'none'}; "
                f"workbook downloaded={'yes' if summary.downloaded_workbook else 'no'}; "
                f"cached workbook used={'yes' if summary.used_cached_workbook else 'no'}; "
                f"keys processed={summary.keys_processed}; rows written={summary.rows_written}"
            )
        if summary.skipped_sheets:
            typer.echo(
                f"  Skipped sheets without YEAR/QUARTER: {', '.join(summary.skipped_sheets)}"
            )
        for reason in summary.missing:
            typer.echo(f"  MISSING: {reason}")
        for reason in summary.errors:
            typer.echo(f"  ERROR: {reason}")
        if summary.footnotes:
            typer.echo("Release schedule footnotes:")
            typer.echo(summary.footnotes)
    typer.echo(
        "For SEP vintages, run: python -m stockforecast fetch macro "
        "--series FEDTARMD,FEDTARMDLR,FEDTARCTM,FEDTARCTMLR"
    )


@spf_app.command("inspect")
def spf_inspect() -> None:
    """Download and print the live meanLevel.xlsx worksheet layout."""
    config = load_settings()
    email = _require_spf_email(config)
    data_dir = Path(config.settings.data_dir)
    client = SPFClient(email)
    try:
        workbook_path = client.get_mean_level_workbook(data_dir / "cache")
        sheets = read_workbook_layout(workbook_path)
    except SPFRequestError as error:
        raise typer.BadParameter(str(error)) from error
    layout_path = PROJECT_ROOT / "docs" / "spf_layout.md"
    write_layout_markdown(sheets, layout_path)
    for sheet in sheets:
        headers = ", ".join(sheet.headers) if sheet.headers else "(none)"
        typer.echo(f"Sheet: {sheet.name}")
        typer.echo(f"  Headers: {headers}")
        typer.echo(f"  Rows: {len(sheet.rows)}")
        typer.echo(
            f"  First (YEAR, QUARTER): {sheet.first_survey or 'N/A'}; "
            f"last: {sheet.last_survey or 'N/A'}"
        )
    typer.echo(f"Workbook cached at: {workbook_path}")
    typer.echo(f"Layout written to: {layout_path}")


@fed_app.command("summary")
def fed_summary(
    as_of: date | None = typer.Option(None, "--as-of", help="Known information cutoff date."),
) -> None:
    """Show the latest stored SPF and SEP vintages known by a date."""
    reference_day = as_of or date.today()
    data_dir = Path(load_settings().settings.data_dir)
    store_path = data_dir / "store.duckdb"
    if not store_path.is_file():
        missing_lines = (
            f"As of: {reference_day.isoformat()}",
            "SPF:",
            "  NONE KNOWN",
            "SEP:",
            "  NONE KNOWN",
        )
        for line in missing_lines:
            typer.echo(line)
        return
    with Store(data_dir, read_only=True) as store:
        for line in fed_summary_lines(store, reference_day):
            typer.echo(line)


def _require_edgar_email(config: object) -> str:
    secret = config.secrets.get("SEC_USER_AGENT_EMAIL")
    email = secret.get_secret_value().strip() if secret else ""
    if not email:
        raise typer.BadParameter(
            "SEC_USER_AGENT_EMAIL is missing; set it in .env before running EDGAR commands"
        )
    return email


def _edgar_tickers(tickers: str | None, configured: list[object]) -> list[str]:
    if tickers is None:
        return [item.ticker.upper() for item in configured]
    selected = [value.strip().upper() for value in tickers.split(",") if value.strip()]
    if not selected:
        raise typer.BadParameter("--tickers must contain at least one ticker")
    return list(dict.fromkeys(selected))


def _edgar_range(config: object) -> tuple[date, date]:
    today = date.today()
    grid = project_grid(config.settings, today)
    first_grid_date = grid[0].date if grid else last_complete_friday(today)
    start = first_grid_date - timedelta(days=config.settings.edgar_history_days_before_grid)
    return start, today


def _print_edgar_summaries(summaries: list[object]) -> None:
    for summary in summaries:
        if summary.nothing_to_fetch:
            typer.echo(f"ticker/{summary.ticker}: nothing to fetch")
            continue
        typer.echo(
            f"ticker/{summary.ticker}: facts written={summary.facts_written}, "
            f"configured tags found={summary.distinct_tags}/{summary.configured_tag_count}, "
            f"filings written={summary.filings_written}, key conflicts={summary.key_conflicts}"
        )
        if len(summary.ciks) > 1:
            typer.echo(f"  CIKs read: {', '.join(summary.ciks)}")
        if summary.filings_by_form:
            counts = ", ".join(
                f"{form}={count}" for form, count in sorted(summary.filings_by_form.items())
            )
            typer.echo(f"  filings by form: {counts}")
        for reason in summary.missing:
            typer.echo(f"  MISSING: {reason}")
        for reason in summary.errors:
            typer.echo(f"  ERROR: {reason}")


def _require_finnhub_key(config: object) -> str:
    secret = config.secrets.get("FINNHUB_API_KEY")
    api_key = secret.get_secret_value().strip() if secret else ""
    if not api_key:
        raise typer.BadParameter(
            "FINNHUB_API_KEY is missing; set it in .env before running news commands"
        )
    return api_key


def _news_tickers(tickers: str | None, configured: list[object]) -> list[str]:
    if tickers is None:
        return list(dict.fromkeys(item.ticker.upper() for item in configured))
    selected = [value.strip().upper() for value in tickers.split(",") if value.strip()]
    if not selected:
        raise typer.BadParameter("--tickers must contain at least one ticker")
    known = {item.ticker.upper() for item in configured}
    unknown = sorted(set(selected) - known)
    if unknown:
        raise typer.BadParameter(f"not found in configs/tickers.yaml: {', '.join(unknown)}")
    return list(dict.fromkeys(selected))


def _news_range(config: object) -> tuple[date, date]:
    today = date.today()
    return news_wanted_range(
        today,
        *grid_lengths(config.settings, today),
        config.settings.news_lookback_days_before_grid,
    )


def _print_news_summaries(summaries: list[object]) -> None:
    for summary in summaries:
        earliest = summary.earliest_article_date or "N/A"
        latest = summary.latest_article_date or "N/A"
        typer.echo(
            f"ticker/{summary.ticker}: windows fetched={summary.windows_fetched}, "
            f"articles written={summary.articles_written}, "
            f"windows MISSING={summary.windows_missing}, "
            f"windows ERROR={summary.windows_error}, "
            f"windows TRUNCATED={summary.windows_truncated}, "
            f"earliest={earliest}, latest={latest}, skipped items={summary.skipped_items}, "
            f"key conflicts={summary.key_conflicts}"
        )
        if summary.nothing_to_fetch:
            typer.echo("  nothing to fetch")
        for warning in summary.warnings:
            typer.echo(f"  WARNING: {warning}")
        for reason in summary.errors:
            typer.echo(f"  ERROR: {reason}")


@fetch_app.command("news")
def fetch_news_command(
    tickers: str | None = typer.Option(
        None, "--tickers", help="Comma-separated configured stocks."
    ),
    retry_missing: bool = typer.Option(False, "--retry-missing"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Fetch uncovered Finnhub company-news windows for configured stocks."""
    config = load_settings()
    api_key = _require_finnhub_key(config)
    selected = _news_tickers(tickers, config.tickers)
    start, end = _news_range(config)
    data_dir = Path(config.settings.data_dir)
    window_days = config.settings.news_window_days

    if dry_run:
        store_path = data_dir / "store.duckdb"
        store = Store(data_dir, read_only=True) if store_path.is_file() else None
        try:
            for ticker in selected:
                windows = missing_news_windows(
                    store,
                    ticker,
                    start,
                    end,
                    window_days,
                    retry_missing,
                )
                if not windows:
                    typer.echo(f"ticker/{ticker}: no windows would be requested")
                    continue
                for window_start, window_end in windows:
                    if beyond_history_limit(
                        window_end, date.today(), config.settings.news_max_history_days
                    ):
                        typer.echo(
                            f"ticker/{ticker}: WOULD record MISSING {window_start} to "
                            f"{window_end}: "
                            f"{history_limit_reason(config.settings.news_max_history_days)}"
                        )
                        continue
                    typer.echo(
                        f"ticker/{ticker}: WOULD GET company-news "
                        f"from={window_start} to={window_end}"
                    )
        finally:
            if store is not None:
                store.close()
        typer.echo("Dry run complete; no network requests or writes made.")
        return

    client = FinnhubClient(
        api_key,
        max_requests_per_minute=config.settings.finnhub_max_requests_per_minute,
    )
    with Store(data_dir) as store:
        summaries = fetch_news(
            store,
            selected,
            start,
            end,
            client,
            window_days=window_days,
            retry_missing=retry_missing,
            max_history_days=config.settings.news_max_history_days,
            progress=ProgressPrinter(len(selected), "articles written", typer.echo),
            per_request_cap=config.settings.news_per_request_cap,
        )
    _print_news_summaries(summaries)


@news_app.command("summary")
def news_summary_command(
    tickers: str | None = typer.Option(
        None, "--tickers", help="Comma-separated configured stocks."
    ),
) -> None:
    """Show monthly article counts across each ticker's wanted news range."""
    config = load_settings()
    _require_finnhub_key(config)
    selected = _news_tickers(tickers, config.tickers)
    start, end = _news_range(config)
    store_path = Path(config.settings.data_dir) / "store.duckdb"
    store = Store(config.settings.data_dir, read_only=True) if store_path.is_file() else None
    try:
        for ticker in selected:
            counts = (
                monthly_article_counts(store, ticker, start, end)
                if store is not None
                else [(month.strftime("%Y-%m"), 0) for month in month_starts(start, end)]
            )
            typer.echo(f"ticker/{ticker}: wanted range {start} through {end}")
            typer.echo("month  articles")
            for month, count in counts:
                typer.echo(f"{month}  {count}")
            articles = stored_articles(store, ticker, start, end) if store is not None else []
            article_dates = [article["available_time"].date() for article in articles]
            first_article = min(article_dates).isoformat() if article_dates else "N/A"
            last_article = max(article_dates).isoformat() if article_dates else "N/A"
            typer.echo(f"first article: {first_article}, last article: {last_article}")
    finally:
        if store is not None:
            store.close()


@news_app.command("show")
def news_show_command(
    ticker: str,
    from_date: date | None = typer.Option(None, "--from", help="First event date, inclusive."),
    to_date: date | None = typer.Option(None, "--to", help="Last event date, inclusive."),
    limit: int = typer.Option(100, "--limit", min=1),
) -> None:
    """List stored news headlines for one configured stock."""
    config = load_settings()
    _require_finnhub_key(config)
    selected = _news_tickers(ticker, config.tickers)[0]
    if from_date is not None and to_date is not None and from_date > to_date:
        raise typer.BadParameter("--from must be on or before --to")
    store_path = Path(config.settings.data_dir) / "store.duckdb"
    if not store_path.is_file():
        typer.echo(f"No stored Finnhub news for {selected}.")
        return
    with Store(config.settings.data_dir, read_only=True) as store:
        articles = stored_articles(store, selected, from_date, to_date)[:limit]
    if not articles:
        typer.echo(f"No stored Finnhub news for {selected} with the requested filters.")
        return
    rows = [
        {
            "date/time": article["available_time"].strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source": article["source"],
            "headline": article["headline"],
            "url": article["url"],
        }
        for article in articles
    ]
    typer.echo(pd.DataFrame(rows).to_string(index=False))


@fetch_app.command("edgar")
def fetch_edgar_command(
    tickers: str | None = typer.Option(None, "--tickers", help="Comma-separated stock tickers."),
    retry_missing: bool = typer.Option(False, "--retry-missing"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Fetch SEC filing lists and configured XBRL company facts."""
    config = load_settings()
    email = _require_edgar_email(config)
    selected = _edgar_tickers(tickers, config.tickers)
    start, end = _edgar_range(config)
    data_dir = Path(config.settings.data_dir)
    concepts = load_concepts()

    if dry_run:
        cache = read_ticker_cache(data_dir)
        if cache is None:
            typer.echo(
                "company_tickers: WOULD GET https://www.sec.gov/files/company_tickers.json "
                "(cache missing or older than 7 days)"
            )
        store_path = data_dir / "store.duckdb"
        store = Store(data_dir, read_only=True) if store_path.is_file() else None
        try:
            for ticker in selected:
                ranges_by_dataset = {}
                for dataset in (FILING_DATASET, FACT_DATASET):
                    ranges_by_dataset[dataset] = (
                        store.missing_ranges(
                            "ticker",
                            dataset,
                            ticker,
                            start,
                            end,
                            retry_missing=retry_missing,
                        )
                        if store is not None
                        else [(start, end)]
                    )
                if not any(ranges_by_dataset.values()):
                    typer.echo(f"ticker/{ticker}: no ranges would be fetched")
                    continue
                listed = next(
                    (item.ciks for item in config.tickers if item.ticker.upper() == ticker), []
                )
                if listed:
                    typer.echo(f"ticker/{ticker} CIKs {', '.join(listed)}: WOULD GET submissions")
                    if ranges_by_dataset[FACT_DATASET]:
                        typer.echo(
                            f"  WOULD GET companyfacts for {ranges_by_dataset[FACT_DATASET]}"
                        )
                    continue
                if cache is not None and ticker not in cache:
                    typer.echo(
                        f"ticker/{ticker}: MISSING ticker not found in SEC company list "
                        "(would record; no issuer requests)"
                    )
                    continue
                range_text = ", ".join(
                    f"{left} through {right}"
                    for ranges in ranges_by_dataset.values()
                    for left, right in ranges
                )
                if cache is None:
                    typer.echo(
                        f"ticker/{ticker}: after ticker mapping, WOULD GET submissions and "
                        f"companyfacts for {range_text}"
                    )
                else:
                    cik = cache[ticker]
                    typer.echo(f"ticker/{ticker} CIK {cik}: WOULD GET submissions")
                    if ranges_by_dataset[FACT_DATASET]:
                        typer.echo(
                            f"  WOULD GET companyfacts for {ranges_by_dataset[FACT_DATASET]}"
                        )
        finally:
            if store is not None:
                store.close()
        typer.echo("Dry run complete; no network requests or writes made.")
        return

    client = EdgarClient(
        email,
        max_requests_per_second=config.settings.edgar_max_requests_per_second,
    )
    with Store(data_dir) as store:
        summaries = fetch_edgar(
            store,
            selected,
            start,
            end,
            data_dir,
            concepts,
            client,
            retry_missing=retry_missing,
            progress=ProgressPrinter(len(selected), "facts+filings written", typer.echo),
            cik_lists={item.ticker.upper(): item.ciks for item in config.tickers if item.ciks},
        )
    _print_edgar_summaries(summaries)


@edgar_app.command("show")
def edgar_show(
    ticker: str,
    concept: str | None = typer.Option(None, "--concept", help="Configured taxonomy:tag."),
    duration: str | None = typer.Option(None, "--duration"),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the result to CSV."),
) -> None:
    """Show stored configured XBRL facts for one ticker."""
    config = load_settings()
    _require_edgar_email(config)
    if duration and duration not in {"P3M", "P6M", "P9M", "P12M", "instant"}:
        raise typer.BadParameter("duration must be P3M, P6M, P9M, P12M, or instant")
    store_path = Path(config.settings.data_dir) / "store.duckdb"
    if not store_path.is_file():
        typer.echo(f"No stored EDGAR data for {ticker.upper()}.")
        return
    with Store(config.settings.data_dir, read_only=True) as store:
        result = (
            fact_timeline(store, ticker, concept, duration)
            if concept
            else fact_overview(store, ticker)
        )
    if csv_path is not None:
        result.to_csv(csv_path, index=False)
    if result.empty:
        typer.echo(f"No stored facts for {ticker.upper()}{f' ({concept})' if concept else ''}.")
    else:
        typer.echo(result.to_string(index=False))


@edgar_app.command("filings")
def edgar_filings(
    ticker: str,
    form: str | None = typer.Option(None, "--form", help="Filter by SEC form, e.g. 8-K."),
    items: str | None = typer.Option(None, "--items", help="Filter by 8-K item, e.g. 2.02."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the result to CSV."),
) -> None:
    """Show stored SEC filing-list rows for one ticker."""
    config = load_settings()
    _require_edgar_email(config)
    store_path = Path(config.settings.data_dir) / "store.duckdb"
    if not store_path.is_file():
        typer.echo(f"No stored EDGAR filings for {ticker.upper()}.")
        return
    with Store(config.settings.data_dir, read_only=True) as store:
        result = filing_overview(store, ticker, form.upper() if form else None, items)
    if csv_path is not None:
        result.to_csv(csv_path, index=False)
    if result.empty:
        typer.echo(f"No stored filings for {ticker.upper()} with the requested filters.")
    else:
        typer.echo(result.to_string(index=False))


@prices_app.command("weekly")
def prices_weekly(
    ticker: str,
    today: date | None = typer.Option(None, "--today", help="Reference date in YYYY-MM-DD format."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the weekly view to CSV."),
) -> None:
    """Print weekly price rows mapped to real SPY trading dates."""
    config = load_settings()
    reference_date = today or date.today()
    grid = project_grid(config.settings, reference_date)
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
        uncovered = store.missing_ranges(
            "global", "price_daily", "SPY", first_monday, last_friday, retry_missing=True
        )
        spy_closes = store.query_observations(
            scope="global",
            dataset="price_daily",
            key="SPY",
            field="close",
            event_from=first_monday,
            event_to=last_friday,
        )
        dates = sorted({pd.Timestamp(value).date() for value in spy_closes["event_time"]})
        ticker_prices = store.query_observations(
            scope="ticker",
            dataset="price_daily",
            key=ticker.upper(),
            event_from=first_monday,
            event_to=last_friday,
        )

    closes: dict[date, float] = {}
    adj_closes: dict[date, float] = {}
    for row in ticker_prices.itertuples(index=False):
        if row.field not in {"close", "adj_close"} or pd.isna(row.value_num):
            continue
        event_day = pd.Timestamp(row.event_time).date()
        (closes if row.field == "close" else adj_closes)[event_day] = float(row.value_num)

    rows: list[dict[str, object]] = []
    for week in grid:
        week_start = week.date - timedelta(days=4)
        if any(start <= week.date and end >= week_start for start, end in uncovered):
            # The SPY calendar is unknown here: report it instead of guessing days.
            rows.append(
                {
                    "grid_friday": week.date,
                    "trading_date": "MISSING (SPY not covered)",
                    "close": "MISSING",
                    "weekly_average_close": "MISSING",
                    "adj_close": "MISSING",
                    "weekly_average_adj_close": "MISSING",
                    "trading_days": "MISSING",
                }
            )
            continue
        trading_day = grid_trading_date(week.date, dates)
        days_in_week = [day for day in dates if week_start <= day <= week.date]
        available_closes = [closes[day] for day in days_in_week if day in closes]
        available_adj = [adj_closes[day] for day in days_in_week if day in adj_closes]
        rows.append(
            {
                "grid_friday": week.date,
                "trading_date": trading_day,
                "close": closes.get(trading_day, "MISSING"),
                "weekly_average_close": (
                    sum(available_closes) / len(available_closes) if available_closes else "MISSING"
                ),
                "adj_close": adj_closes.get(trading_day, "MISSING"),
                "weekly_average_adj_close": (
                    sum(available_adj) / len(available_adj) if available_adj else "MISSING"
                ),
                "trading_days": len(days_in_week),
            }
        )
    result = pd.DataFrame(rows)
    if csv_path is not None:
        result.to_csv(csv_path, index=False)
    if uncovered:
        ranges = ", ".join(f"{start}..{end}" for start, end in uncovered)
        typer.echo(f"NOTE: SPY price_daily not covered for {ranges}; those weeks show MISSING.")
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


@store_app.command("purge-coverage")
def store_purge_coverage(
    dataset: str = typer.Option(..., "--dataset", help="Coverage dataset to purge."),
    status: str | None = typer.Option(None, "--status", help="Limit to one coverage status."),
    reason_prefix: str | None = typer.Option(
        None, "--reason-prefix", help="Limit to reasons beginning with this text."
    ),
    yes: bool = typer.Option(False, "--yes", help="Confirm deletion of matching coverage rows."),
) -> None:
    """Delete matching coverage rows only; observations are never removed."""
    if not yes:
        raise typer.BadParameter("pass --yes to delete matching coverage rows")
    data_dir = load_settings().settings.data_dir
    try:
        with Store(data_dir) as store:
            deleted = store.purge_coverage(
                dataset,
                status=status,
                reason_prefix=reason_prefix,
            )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    row_label = "row" if deleted == 1 else "rows"
    typer.echo(f"Deleted {deleted} coverage {row_label} for dataset {dataset}.")


@store_app.command("mark-news-truncated")
def store_mark_news_truncated(
    cap: int | None = typer.Option(
        None, "--cap", help="Per-request item cap (default: settings news_per_request_cap)."
    ),
    yes: bool = typer.Option(False, "--yes", help="Write the ledger rows (default: dry run)."),
) -> None:
    """One-off: add TRUNCATED ledger rows for one-day news windows that hit the cap.

    Only coverage rows are added; observations are untouched.
    """
    config = load_settings()
    limit = cap if cap is not None else config.settings.news_per_request_cap
    with Store(config.settings.data_dir) as store:
        counts = one_day_window_counts(store)
        result = mark_truncated_news_days(store, limit, apply=yes)
    typer.echo(
        f"One-day OK news windows: {len(counts)}; maximum stored count "
        f"{result.max_count} (seen {result.max_frequency} times)"
    )
    if not counts.empty:
        top = counts["row_count"].value_counts().sort_index(ascending=False).head(8)
        typer.echo(
            "Largest counts (count: days): "
            + ", ".join(f"{int(k)}: {int(v)}" for k, v in top.items())
        )
    if result.max_count is not None and result.max_count != limit:
        typer.echo(f"WARNING: maximum stored count {result.max_count} differs from cap {limit}")
    typer.echo(f"Days with count >= cap {limit}: {result.candidates}")
    for key, day, count in result.days:
        typer.echo(f"  {key} {day}: {count}")
    verb = "Added" if yes else "Would add"
    typer.echo(
        f"{verb} {result.added} TRUNCATED ledger rows ({result.already} already TRUNCATED)."
        + ("" if yes else " Pass --yes to write.")
    )


@store_app.command("purge-observations")
def store_purge_observations(
    dataset: str = typer.Option(..., "--dataset"),
    scope: str | None = typer.Option(None, "--scope"),
    key: str | None = typer.Option(None, "--key"),
    also_coverage: bool = typer.Option(False, "--also-coverage"),
    yes: bool = typer.Option(False, "--yes"),
) -> None:
    """Delete observations for an explicit schema-fix migration."""
    if not yes:
        raise typer.BadParameter("pass --yes to delete matching observations")
    with Store(load_settings().settings.data_dir) as store:
        counts = store.purge_observations(dataset, scope, key, also_coverage)
    typer.echo(
        f"Deleted {counts['observations']} observations and {counts['coverage']} coverage rows "
        f"for dataset {dataset}."
    )


@report_app.command("coverage")
def report_coverage(
    scope: str | None = typer.Option(None, "--scope", help="Filter by scope."),
    dataset: str | None = typer.Option(None, "--dataset", help="Filter by dataset."),
    key: str | None = typer.Option(None, "--key", help="Filter by key."),
    status: str | None = typer.Option(
        None, "--status", help="Filter by OK, MISSING, ERROR, or TRUNCATED."
    ),
    csv_path: Path | None = typer.Option(None, "--csv", help="Also write the report to this CSV."),
) -> None:
    """Print merged coverage-ledger ranges."""
    normalized_status = status.upper() if status is not None else None
    if normalized_status is not None and normalized_status not in {
        "OK", "MISSING", "ERROR", "TRUNCATED"
    }:
        raise typer.BadParameter(
            "status must be OK, MISSING, ERROR, or TRUNCATED", param_hint="--status"
        )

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
            total = store.connection.execute("SELECT COUNT(*) FROM coverage").fetchone()[0]
            typer.echo(
                "No coverage records yet."
                if total == 0
                else "No coverage records match these filters."
            )
            return
        typer.echo(report.to_string(index=False))


@asof_app.command("show")
def asof_show_command(
    ticker: str,
    as_of: str = typer.Option(..., "--as-of", help="UTC date or timestamp cutoff."),
    dataset: str | None = typer.Option(None, "--dataset", help="Limit to one dataset."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Limit displayed identities."),
) -> None:
    """Show visible observations and ledger status for a ticker and its global data."""
    try:
        cutoff = parse_as_of(as_of)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--as-of") from error
    config = load_settings()
    data_dir = Path(config.settings.data_dir)
    if not (data_dir / "store.duckdb").is_file():
        typer.echo(f"No stored data found at {data_dir / 'store.duckdb'}.")
        return
    ticker_config = next(
        (item for item in config.tickers if item.ticker.upper() == ticker.upper()), None
    )
    sector_key = ticker_config.sector_etf if ticker_config else None
    with Store(data_dir, read_only=True) as store:
        result = availability_show(
            store,
            ticker.upper(),
            cutoff,
            sector_key=sector_key,
            dataset=dataset,
            limit=limit,
        )
    if result.empty:
        typer.echo(f"No applicable datasets for {ticker.upper()} as of {cutoff.isoformat()}.")
    else:
        typer.echo(f"As of: {cutoff.isoformat()}")
        typer.echo(result.to_string(index=False))


@report_app.command("availability")
def report_availability(
    ticker: str,
    step_weeks: int = typer.Option(4, "--step-weeks", min=1),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write rows to CSV."),
) -> None:
    """Report point-in-time availability over the configured weekly grid."""
    config = load_settings()
    data_dir = Path(config.settings.data_dir)
    if not (data_dir / "store.duckdb").is_file():
        raise typer.BadParameter(f"no stored data found at {data_dir / 'store.duckdb'}")
    ticker_config = next(
        (item for item in config.tickers if item.ticker.upper() == ticker.upper()), None
    )
    sector_key = ticker_config.sector_etf if ticker_config else None
    grid = default_availability_grid(
        date.today(),
        *grid_lengths(config.settings, date.today()),
        step_weeks,
    )
    with Store(data_dir, read_only=True) as store:
        report = availability_report(
            store,
            ticker.upper(),
            grid,
            sector_key=sector_key,
            configured_macro_series=load_macro_series(),
        )
    if csv_path is not None:
        report.to_csv(csv_path, index=False)
        typer.echo(f"CSV written: {csv_path}")
    if report.empty:
        typer.echo("The configured weekly grid is empty.")
        return
    typer.echo(report.to_string(index=False))
    typer.echo("NONE grid dates by family:")
    for family, count in availability_none_summary(report).items():
        typer.echo(f"  {family}: {count}")


# Leak-check poison: every red-flag, material, leadership, and earnings item at once.
LEAK_CHECK_FILING_ITEMS = ["1.01", "1.03", "2.02", "3.01", "4.01", "4.02", "5.02"]
LEAK_CHECK_HEADLINE = "POISONED FUTURE HEADLINE plunges on fraud probe"


def _feature_modules(value: str | None, allowed: set[str] | frozenset[str]) -> set[str]:
    if value is None or not value.strip():
        return set(allowed)
    selected = {item.strip().lower() for item in value.split(",") if item.strip()}
    unknown = sorted(selected - set(allowed))
    if unknown or not selected:
        raise typer.BadParameter(
            f"modules must be a comma-separated selection of {','.join(sorted(allowed))}"
        )
    return selected


def _check_module_filter(module: str | None) -> str | None:
    if module is None:
        return None
    if module.lower() not in ALL_MODULES:
        raise typer.BadParameter(f"module must be one of {', '.join(sorted(ALL_MODULES))}")
    return module.lower()


def _configured_feature_tickers(config: object, tickers: str | None) -> list[object]:
    configured = config.tickers
    wanted = (
        {item.strip().upper() for item in tickers.split(",") if item.strip()}
        if tickers
        else None
    )
    known = {item.ticker.upper() for item in configured}
    unknown = sorted(wanted - known) if wanted is not None else []
    if unknown:
        raise typer.BadParameter(f"not found in configs/tickers.yaml: {', '.join(unknown)}")
    return [item for item in configured if wanted is None or item.ticker.upper() in wanted]


def _store_dir_or_fail(resolved: object) -> Path:
    data_dir = Path(resolved.settings.data_dir)
    if not (data_dir / "store.duckdb").is_file():
        raise typer.BadParameter(f"no stored data found at {data_dir / 'store.duckdb'}")
    return data_dir


@features_app.command("list")
def features_list(
    module: str | None = typer.Option(None, "--module", help="Filter by module."),
) -> None:
    """Print the configured feature registry (FRED titles come from stored fred_meta)."""
    module = _check_module_filter(module)
    config = load_feature_config()
    registry = feature_registry(config)
    selected = [spec for spec in registry.values() if module is None or spec.module == module]
    titles: dict[str, str | None] = {}
    wanted_series = sorted({series for spec in selected for series in spec.series})
    data_dir = Path(load_settings().settings.data_dir)
    if wanted_series and (data_dir / "store.duckdb").is_file():
        with Store(data_dir, read_only=True) as store:
            titles = fred_series_titles(store, wanted_series)
    typer.echo("name | module | min_history | inputs | xs | sector_rel | description")
    for spec in selected:
        description = spec.description
        if spec.series:
            labels = [
                f"{series}: {titles.get(series) or 'title not stored'}" for series in spec.series
            ]
            description += f" [FRED {'; '.join(labels)}]"
        typer.echo(
            f"{spec.name} | {spec.module} | {spec.min_history} | "
            f"{','.join(spec.inputs)} | {spec.xs} | {spec.sector_rel} | {description}"
        )
    typer.echo(f"Total: {len(selected)} feature(s)")


def _count_rows(
    label: str,
    rows: list[dict[str, object]],
    ok_counts: Counter[str],
    missing_counts: Counter[str],
    reasons: dict[str, Counter[str]],
) -> None:
    for row in rows:
        if row["status"] == "OK":
            ok_counts[label] += 1
        else:
            missing_counts[label] += 1
            reasons.setdefault(label, Counter())[
                str(row["reason"] or "unspecified missing reason")
            ] += 1


def _print_counts(
    labels: list[str],
    ok_counts: Counter[str],
    missing_counts: Counter[str],
    reasons: dict[str, Counter[str]],
) -> None:
    for label in labels:
        typer.echo(f"{label}: OK={ok_counts[label]} MISSING={missing_counts[label]}")
        if reasons.get(label):
            typer.echo("  top missing reasons:")
            for reason, count in reasons[label].most_common(5):
                typer.echo(f"    {count}: {reason}")


@features_app.command("build")
def features_build(
    tickers: str | None = typer.Option(
        None, "--tickers", help="Comma-separated configured tickers."
    ),
    modules: str | None = typer.Option(
        None, "--modules", help=f"Comma-separated feature modules ({','.join(BUILD_MODULES)})."
    ),
    as_of: str | None = typer.Option(
        None, "--as-of", help="One YYYY-MM-DD or UTC timestamp cutoff."
    ),
    phase: str = typer.Option(
        "all",
        "--phase",
        help="Grid weeks to build: all (warmup + window, default) or window.",
    ),
    full: bool = typer.Option(False, "--full", help="Recompute every row (no skipping)."),
    plan_only: bool = typer.Option(
        False, "--plan", help="Only print what an incremental build would compute."
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Build and persist feature values on the configured weekly grid (incremental).

    By default the full grid (warmup + window weeks) is built, as the modeling
    dataset needs; ``--phase window`` builds only the forecast window.

    Stored (ticker, as_of) rows are skipped unless affected: a selected module is
    missing (new), configs/features.yaml changed since computed_at (config), or an
    input observation of the ticker, its sector ETF or a global dataset arrived
    after computed_at with available_time <= as_of (late_data; FinBERT scores:
    sentiment). ``--full`` recomputes everything.

    Global modules (macro, fed, market) are computed once per as_of and stored
    under ticker '*'; per-ticker modules are computed for each selected ticker.
    """
    resolved = load_settings()
    selected_modules = _feature_modules(modules, set(BUILD_MODULES))
    global_modules = selected_modules & GLOBAL_MODULES
    ticker_modules = selected_modules & TICKER_MODULES
    selected_tickers = _configured_feature_tickers(resolved, tickers) if ticker_modules else []
    if ticker_modules and not selected_tickers:
        raise typer.BadParameter("no configured tickers selected")
    if as_of is not None:
        try:
            cutoff = parse_as_of(as_of)
        except ValueError as error:
            raise typer.BadParameter(str(error), param_hint="--as-of") from error
        grid = [(cutoff.date(), cutoff)]
    else:
        if phase not in {"all", "window"}:
            raise typer.BadParameter("--phase must be all or window", param_hint="--phase")
        weeks = project_grid(resolved.settings, date.today())
        if phase == "window":
            weeks = [item for item in weeks if item.phase == "window"]
        grid = [(item.date, grid_as_of(item.date)) for item in weeks]
    data_dir = Path(resolved.settings.data_dir)
    read_only = dry_run or plan_only
    if read_only and not (data_dir / "store.duckdb").is_file():
        raise typer.BadParameter(f"no stored data found at {data_dir / 'store.duckdb'}")
    config_hash = feature_config_hash()

    ok_counts: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = {}

    def count(label: str, rows: list[dict[str, object]]) -> None:
        _count_rows(label, rows, ok_counts, missing_counts, reasons)

    open_store = Store(data_dir, read_only=True) if read_only else Store(data_dir)
    with open_store as store:
        plan = plan_feature_build(
            store,
            selected_tickers,
            grid,
            selected_modules,
            config_hash,
            feature_config_mtime(),
            full=full,
            news_revision=str(load_feature_config()["news"]["model_revision"]),
        )
        typer.echo(
            f"Grid dates: {len(grid)}; tickers: {len(selected_tickers)}; "
            f"(label, as_of) rows to compute: {plan.rows_to_compute}"
        )
        typer.echo(plan.summary_line())
        if plan_only:
            for label, counts in sorted(plan.by_label.items()):
                busy = {k: v for k, v in counts.items() if k != "skipped"}
                if busy:
                    typer.echo(
                        f"  {label}: " + ", ".join(f"{k}={v}" for k, v in sorted(busy.items()))
                    )
            typer.echo("Plan only: nothing was computed or written.")
            return
        run_id = "dry-run" if dry_run else store.begin_run("features build")
        service = FeatureService(store)
        if global_modules and not service.spf_mapping.usable and "fed" in global_modules:
            typer.echo(f"NOTE: {service.spf_mapping.skip_reason}")
        labels_total = len(plan.work)
        progress = ProgressPrinter(max(labels_total, 1), "rows", typer.echo)

        def label_done(label: str) -> None:
            progress(label, ok_counts[label] + missing_counts[label])

        row_count = build_feature_values(
            store,
            service,
            selected_tickers,
            grid,
            selected_modules,
            run_id,
            write=not dry_run,
            on_rows=count,
            plan=plan.work,
            config_hash=config_hash,
            on_label=label_done,
        )
        if not dry_run:
            adopted = sum(
                store.stamp_feature_config_hash(
                    [(ticker, as_of) for as_of in as_ofs], selected_modules, config_hash
                )
                for ticker, as_ofs in plan.adopt.items()
            )
            if adopted:
                typer.echo(
                    f"Stamped the current features.yaml hash on {adopted} hash-less stored "
                    "rows computed after the config's last change."
                )
            store.end_run(run_id, f"feature_rows={row_count}; {plan.summary_line()}")

    typer.echo(
        f"Modules: {','.join(sorted(selected_modules))}; rows computed: {row_count}"
    )
    labels = [
        label
        for label in (["GLOBAL"] if global_modules else [])
        + [item.ticker.upper() for item in selected_tickers]
        if label in plan.work
    ]
    _print_counts(labels, ok_counts, missing_counts, reasons)
    if dry_run:
        typer.echo("Dry run: no derived rows were written.")
    else:
        typer.echo(f"Feature values written to {data_dir / 'store.duckdb'}")


@features_app.command("build-xs")
def features_build_xs(
    modules: str | None = typer.Option(
        None,
        "--modules",
        help="Base modules whose xs-flagged features are ranked (technical,fundamental,valuation).",
    ),
    full: bool = typer.Option(False, "--full", help="Recompute every as_of (no skipping)."),
    plan_only: bool = typer.Option(
        False, "--plan", help="Only print which as_of dates would be computed."
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Build cross-sectional ranks and sector differences from stored same-date values.

    Incremental: an as_of is recomputed only when it has no xs rows yet (new), a
    configured ticker's base row for it was computed after its xs rows
    (base_recomputed), configs/features.yaml changed (config), or a ticker with xs
    rows left the universe (universe). ``--full`` recomputes every as_of.
    """
    resolved = load_settings()
    base_modules = _feature_modules(modules, set(XS_BASE_MODULES))
    data_dir = _store_dir_or_fail(resolved)
    configured = resolved.tickers
    sectors = {item.ticker.upper(): item.sector for item in configured}
    ok_counts: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = {}

    def count(label: str, rows: list[dict[str, object]]) -> None:
        _count_rows(label, rows, ok_counts, missing_counts, reasons)

    config_hash = feature_config_hash()
    read_only = dry_run or plan_only
    open_store = Store(data_dir, read_only=True) if read_only else Store(data_dir)
    with open_store as store:
        service = FeatureService(store)
        xs_modules = {
            store_module
            for store_module in base_modules
            if any(
                spec.module == XS_MODULE and spec.base_feature
                and service.registry[spec.base_feature].module == store_module
                for spec in service.registry.values()
            )
        }
        plan = plan_cross_section(
            store, list(sectors), xs_modules, config_hash, feature_config_mtime(), full=full
        )
        typer.echo(plan.summary_line())
        if plan_only:
            if plan.as_ofs:
                shown = ", ".join(f"{item:%Y-%m-%d}" for item in plan.as_ofs[-8:])
                more = "" if len(plan.as_ofs) <= 8 else f" (last 8 of {len(plan.as_ofs)})"
                typer.echo(f"  as_of dates to compute: {shown}{more}")
            typer.echo("Plan only: nothing was computed or written.")
            return
        if not plan.as_ofs:
            if not plan.adopt:
                typer.echo("Nothing to rebuild: every stored as_of has current xs rows.")
        run_id = "dry-run" if dry_run else store.begin_run("features build-xs")
        result = build_cross_section(
            store, service, sectors, base_modules, run_id, write=not dry_run, on_rows=count,
            as_ofs=[item.replace(tzinfo=timezone.utc) for item in plan.as_ofs],
            config_hash=config_hash,
        )
        if not dry_run and plan.adopt:
            store.stamp_feature_config_hash(
                [(ticker, as_of) for as_of in plan.adopt for ticker in sectors],
                {XS_MODULE},
                config_hash,
            )
        if result is None:
            if not dry_run:
                store.end_run(run_id, f"xs_rows=0; {plan.summary_line()}")
            if plan.as_ofs or not plan.skipped:
                typer.echo("No stored base feature values; run `features build` first.")
            return
        if not dry_run:
            store.end_run(run_id, f"xs_rows={result.row_count}; {plan.summary_line()}")
    universe = result.universe
    typer.echo(
        f"As-of dates: {result.as_of_dates}; tickers: {result.tickers}; "
        f"base modules: {','.join(sorted(base_modules))}; xs rows: {result.row_count}"
    )
    typer.echo(
        f"min_universe={service.settings['xs']['min_universe']} "
        f"min_sector_size={service.settings['xs']['min_sector_size']}"
    )
    if universe:
        typer.echo("Rank universe size (tickers with a valid value) per feature, min..max:")
        for name in sorted(universe):
            typer.echo(f"  {name}: {min(universe[name])}..{max(universe[name])}")
    labels = sorted(ok_counts.keys() | missing_counts.keys())
    _print_counts(labels, ok_counts, missing_counts, reasons)
    if dry_run:
        typer.echo("Dry run: no derived rows were written.")
    else:
        typer.echo(f"Cross-sectional values written to {data_dir / 'store.duckdb'}")


def _feature_matrix(values: pd.DataFrame) -> pd.DataFrame:
    matrix = values.pivot(index="as_of", columns="feature", values="value").sort_index()
    return matrix


@features_app.command("show")
def features_show(
    ticker: str,
    feature_date: str | None = typer.Option(None, "--date", help="Grid date YYYY-MM-DD."),
    last: int | None = typer.Option(None, "--last", min=1, help="Show the latest N grid dates."),
    module: str | None = typer.Option(None, "--module"),
    with_global: bool = typer.Option(
        False, "--with-global", help="Append the global (ticker '*') columns by as_of."
    ),
    csv_path: Path | None = typer.Option(None, "--csv", help="Write the matrix to CSV."),
) -> None:
    """Print stored features for one ticker (or GLOBAL) as a feature-by-date table."""
    module = _check_module_filter(module)
    symbol = GLOBAL_TICKER if ticker.upper() in {"GLOBAL", GLOBAL_TICKER} else ticker.upper()
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    with Store(data_dir, read_only=True) as store:
        values = store.read_feature_values(ticker=symbol, module=module)
        global_values = (
            store.read_feature_values(ticker=GLOBAL_TICKER)
            if with_global and symbol != GLOBAL_TICKER
            else pd.DataFrame()
        )
    label = "GLOBAL" if symbol == GLOBAL_TICKER else symbol
    if values.empty:
        typer.echo(f"No feature values stored for {label}.")
        return
    if feature_date is not None:
        try:
            wanted = date.fromisoformat(feature_date)
        except ValueError as error:
            raise typer.BadParameter("--date must be YYYY-MM-DD", param_hint="--date") from error
        values = values.loc[pd.to_datetime(values["grid_date"]).dt.date == wanted]
    else:
        dates = sorted({pd.Timestamp(value).date() for value in values["grid_date"]})
        dates = dates[-last:] if last is not None else dates[-1:]
        values = values.loc[pd.to_datetime(values["grid_date"]).dt.date.isin(dates)]
    if values.empty:
        typer.echo("No feature values match the requested dates.")
        return
    matrix = _feature_matrix(values)
    if with_global and symbol != GLOBAL_TICKER:
        if global_values.empty:
            typer.echo("NOTE: no global (ticker '*') feature values stored.")
        else:
            global_matrix = _feature_matrix(
                global_values.loc[global_values["as_of"].isin(matrix.index)]
            )
            matrix = matrix.join(global_matrix, how="left")
    grid_dates = values.drop_duplicates("as_of").set_index("as_of")["grid_date"]
    matrix.index = [pd.Timestamp(grid_dates[item]).date() for item in matrix.index]
    matrix.index.name = "grid_date"
    if csv_path is not None:
        matrix.to_csv(csv_path, na_rep="NA")
        typer.echo(f"CSV written: {csv_path}")
    typer.echo(f"Ticker: {label}; features: {matrix.shape[1]}; dates: {matrix.shape[0]}")
    with pd.option_context("display.max_rows", None, "display.width", 200):
        typer.echo(matrix.T.to_string(na_rep="NA"))


@features_app.command("coverage")
def features_coverage(
    tickers: str | None = typer.Option(None, "--tickers"),
    module: str | None = typer.Option(None, "--module"),
) -> None:
    """Summarize stored OK and MISSING feature rows (global rows included)."""
    module = _check_module_filter(module)
    resolved = load_settings()
    selected = _configured_feature_tickers(resolved, tickers)
    data_dir = _store_dir_or_fail(resolved)
    frames = []
    with Store(data_dir, read_only=True) as store:
        for symbol in [GLOBAL_TICKER, *(item.ticker for item in selected)]:
            frames.append(store.read_feature_values(ticker=symbol, module=module))
    frames = [frame for frame in frames if not frame.empty]
    values = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if values.empty:
        typer.echo("No stored feature values match these filters.")
        return
    typer.echo("feature | module | OK | MISSING | first_date_OK | common_missing_reason")
    for (feature_module, feature), group in values.groupby(["module", "feature"], sort=True):
        ok = group.loc[group["status"] == "OK"]
        missing = group.loc[group["status"] == "MISSING"]
        first_ok = (
            str(pd.to_datetime(ok["grid_date"]).dt.date.min()) if not ok.empty else "NA"
        )
        common_reason = (
            Counter(str(value) for value in missing["reason"].dropna()).most_common(1)[0][0]
            if not missing.empty and not missing["reason"].dropna().empty else "NA"
        )
        typer.echo(
            f"{feature} | {feature_module} | {len(ok)} | {len(missing)} | {first_ok} | "
            f"{common_reason}"
        )


def _ticker_config_or_fail(resolved: object, ticker: str) -> object:
    ticker_config = next(
        (item for item in resolved.tickers if item.ticker.upper() == ticker.upper()), None
    )
    if ticker_config is None:
        raise typer.BadParameter(f"{ticker.upper()} is not in configs/tickers.yaml")
    return ticker_config


def _all_values(
    service: FeatureService, ticker_config: object, tickers: list[object], cutoff: datetime
) -> dict[str, FeatureValue]:
    """Every registered feature for one ticker: its own, the global ones, and xs."""
    symbol = ticker_config.ticker.upper()
    base, xs = service.compute_cross_section(cutoff, tickers)
    return {**base[symbol], **service.compute_global(cutoff).values, **xs[symbol]}


@features_app.command("explain")
def features_explain(
    ticker: str,
    feature_date: str = typer.Option(..., "--date", help="As-of date or timestamp."),
    feature: str = typer.Option(..., "--feature"),
) -> None:
    """Show a feature and its calculation inputs for one ticker and cutoff."""
    import pprint

    config = load_feature_config()
    registry = feature_registry(config)
    if feature not in registry:
        raise typer.BadParameter(f"unknown feature: {feature}", param_hint="--feature")
    try:
        cutoff = parse_as_of(feature_date)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--date") from error
    resolved = load_settings()
    ticker_config = _ticker_config_or_fail(resolved, ticker)
    data_dir = _store_dir_or_fail(resolved)
    spec = registry[feature]
    with Store(data_dir, read_only=True) as store:
        service = FeatureService(store)
        if spec.is_global:
            value = service.compute_global(cutoff).values[feature]
        elif spec.module == XS_MODULE:
            _, xs = service.compute_cross_section(cutoff, list(resolved.tickers))
            value = xs[ticker_config.ticker.upper()][feature]
        else:
            value = service.compute(
                ticker_config.ticker.upper(),
                cutoff,
                ticker_config.sector,
                sector_etf=ticker_config.sector_etf,
                aliases=getattr(ticker_config, "aliases", None),
            ).values[feature]
    typer.echo(f"Ticker: {'* (global feature)' if spec.is_global else ticker.upper()}")
    typer.echo(f"As of: {cutoff.isoformat()}")
    typer.echo(f"Feature: {feature} ({spec.module})")
    typer.echo(f"Description: {spec.description}")
    typer.echo(f"Status: {value.status}")
    typer.echo(f"Value: {value.value if value.value is not None else 'NA'}")
    if value.reason:
        typer.echo(f"Reason: {value.reason}")
    if value.details:
        typer.echo("Intermediate values:")
        typer.echo(pprint.pformat(value.details, width=100, sort_dicts=False))


@features_app.command("leak-check")
def features_leak_check(
    ticker: str,
    feature_date: str = typer.Option(..., "--date", help="As-of date or timestamp."),
) -> None:
    """Poison future rows in a temporary store copy and compare every feature.

    Covers the ticker's own features, the global features, and the
    cross-sectional features (recomputed over all configured tickers).
    """
    resolved = load_settings()
    ticker_config = _ticker_config_or_fail(resolved, ticker)
    try:
        cutoff = parse_as_of(feature_date)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--date") from error
    data_dir = _store_dir_or_fail(resolved)
    database = data_dir / "store.duckdb"
    tickers = list(resolved.tickers)
    with Store(data_dir, read_only=True) as store:
        original = _all_values(FeatureService(store), ticker_config, tickers, cutoff)
    with tempfile.TemporaryDirectory(prefix="stockforecast-leak-check-") as temporary:
        copy_dir = Path(temporary)
        shutil.copy2(database, copy_dir / "store.duckdb")
        wal = database.with_name(database.name + ".wal")
        if wal.is_file():
            shutil.copy2(wal, copy_dir / wal.name)
        with Store(copy_dir) as poisoned_store:
            poison = poisoned_store.poison_observations_after(cutoff)
            events_news_poison = poisoned_store.poison_events_and_news_after(
                cutoff, items=LEAK_CHECK_FILING_ITEMS, headline=LEAK_CHECK_HEADLINE
            )
        with Store(copy_dir, read_only=True) as store:
            poisoned = _all_values(FeatureService(store), ticker_config, tickers, cutoff)
    differences = []
    for name in sorted(original):
        left, right = original[name], poisoned[name]
        same = left.status == right.status and left.reason == right.reason
        if left.value is None or right.value is None:
            same = same and left.value is None and right.value is None
        else:
            same = same and math.isclose(
                left.value, right.value, rel_tol=1e-12, abs_tol=1e-12
            )
        if not same:
            differences.append(name)
    registry = feature_registry(load_feature_config())
    by_module = Counter(registry[name].module for name in original)
    typer.echo(f"Temporary copy: {copy_dir} (deleted)")
    typer.echo(f"Future observation rows poisoned: {poison['poisoned_rows']}")
    typer.echo(
        f"Future splits poisoned: {poison['future_splits']} "
        f"(older price rows rescaled to match: {poison['rescaled_price_rows']})"
    )
    typer.echo(
        "Future filings rewritten with items "
        f"{','.join(LEAK_CHECK_FILING_ITEMS)}: {events_news_poison['future_filings_rewritten']}; "
        f"future headlines rewritten: {events_news_poison['future_headlines_rewritten']}; "
        f"synthetic future filings/headlines added: "
        f"{events_news_poison['synthetic_future_rows']}; "
        f"future news_sentiment scores flipped: "
        f"{events_news_poison['future_sentiment_rows_changed']}"
    )
    typer.echo(
        f"Features compared: {len(original)} ("
        + ", ".join(f"{module}={count}" for module, count in sorted(by_module.items()))
        + f"; xs universe: {len(tickers)} configured tickers)"
    )
    typer.echo(f"Differences: {differences}")


@features_app.command("check-splits")
def features_check_splits(ticker: str) -> None:
    """Show reconstructed price and market cap around every stored split."""
    symbol = ticker.upper()
    resolved = load_settings()
    data_dir = Path(resolved.settings.data_dir)
    if not (data_dir / "store.duckdb").is_file():
        raise typer.BadParameter(f"no stored data found at {data_dir / 'store.duckdb'}")
    flag_threshold = 0.25
    with Store(data_dir, read_only=True) as store:
        service = FeatureService(store)
        now = datetime.now(timezone.utc)
        price_panel = next(
            (
                panel
                for panel in (
                    service._panel(scope, "price_daily", symbol)
                    for scope in ("ticker", "sector", "global")
                )
                if not panel.at(now).empty
            ),
            None,
        )
        if price_panel is None:
            typer.echo(f"{symbol}: no stored price history.")
            return
        all_visible = price_panel.at(now)
        splits = all_visible.loc[all_visible["field"].eq("split_ratio")].sort_values(
            "event_time"
        )
        if splits.empty:
            typer.echo(f"{symbol}: no split records in stored price history.")
            return
        trading_dates = sorted(
            {
                pd.Timestamp(value).date()
                for value in all_visible.loc[all_visible["field"].eq("close"), "event_time"]
            }
        )
        fact_panel = service._panel("ticker", "edgar_fact", symbol)
        filing_panel = service._panel("ticker", "edgar_filing", symbol)

        def cap_at(day: date) -> dict[str, object]:
            cutoff = grid_as_of_any(day)
            visible_prices = price_panel.at(cutoff)
            _, context = compute_fundamentals(
                day,
                fact_panel.at(cutoff),
                filing_panel.at(cutoff),
                service.mapping,
                service.settings["fundamental"],
            )
            return market_cap_details(
                symbol,
                day,
                cutoff,
                price_frame(visible_prices, day),
                price_panel.split_rescaling_rows(day),
                visible_prices,
                context.balances.get("shares_outstanding"),
            )

        typer.echo(
            "split_date | ratio | day_before | day_after | close_before | close_after | "
            "price_actual_before | price_actual_after | shares_before | shares_after | "
            "mcap_before | mcap_after | mcap_change | result"
        )
        for split in splits.itertuples(index=False):
            split_day = pd.Timestamp(split.event_time).date()
            before_dates = [day for day in trading_dates if day < split_day]
            after_dates = [day for day in trading_dates if day >= split_day]
            if not before_dates or not after_dates:
                typer.echo(
                    f"{split_day} | {split.value_num:g} | NA | NA | NA | NA | NA | NA | NA | "
                    "NA | NA | NA | NA | MISSING: no trading date on one side of the split"
                )
                continue
            before_day, after_day = before_dates[-1], after_dates[0]
            before, after = cap_at(before_day), cap_at(after_day)

            def number(details: dict[str, object], key: str) -> str:
                value = details.get(key)
                return "NA" if value is None else f"{float(value):,.4f}"

            before_cap, after_cap = before.get("value"), after.get("value")
            if before_cap is None or after_cap is None or float(before_cap) == 0:
                change = "NA"
                result = "MISSING: " + str(
                    before.get("reason") or after.get("reason") or "market cap unavailable"
                )
            else:
                relative = float(after_cap) / float(before_cap) - 1.0
                change = f"{relative:+.2%}"
                result = "FLAG" if abs(relative) > flag_threshold else "OK"
            typer.echo(
                f"{split_day} | {split.value_num:g} | {before_day} | {after_day} | "
                f"{number(before, 'close')} | {number(after, 'close')} | "
                f"{number(before, 'price_actual')} | {number(after, 'price_actual')} | "
                f"{number(before, 'shares_actual')} | {number(after, 'shares_actual')} | "
                f"{number(before, 'value')} | {number(after, 'value')} | {change} | {result}"
            )


@features_app.command("events-show")
def features_events_show(
    ticker: str,
    since: str | None = typer.Option(
        None, "--since", help="Only filings available on or after this date (YYYY-MM-DD)."
    ),
) -> None:
    """List stored 8-K / 8-K/A filings with items and groups, plus Form 4 counts per quarter."""
    symbol = ticker.upper()
    try:
        since_day = date.fromisoformat(since) if since else None
    except ValueError as error:
        raise typer.BadParameter("--since must be YYYY-MM-DD", param_hint="--since") from error
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    config = load_feature_config()["events"]
    now = datetime.now(timezone.utc)
    with Store(data_dir, read_only=True) as store:
        rows = AsOfPanel(store, "ticker", "edgar_filing", symbol).at(now)
    filings = [
        item for item in parse_filings(rows, config)
        if since_day is None or item.available_time.date() >= since_day
    ]
    form_8k, form_4 = str(config["form_8k"]), str(config["form_4"])
    ignored = {str(item) for item in config["ignored_items"]}
    eight_k = [item for item in filings if item.form in {form_8k, f"{form_8k}/A"}]
    suffix = f" since {since_day}" if since_day else ""
    typer.echo(f"{symbol}: {len(eight_k)} 8-K/8-K/A filing(s){suffix}")
    typer.echo("available_time (UTC) | form | accession | items | groups | counts")
    for item in eight_k:
        groups = ",".join(item.groups) or "-"
        if item.amended:
            counts = "no (amendment)"
        elif not item.items_known:
            counts = "yes (items unreadable)"
        elif item.groups:
            counts = "yes"
        elif set(item.items) <= ignored:
            counts = "total only (ignored items)"
        else:
            counts = "total only"
        typer.echo(
            f"{item.available_time.strftime('%Y-%m-%d %H:%M:%S')} | {item.form} | "
            f"{item.accession} | {','.join(item.items) or '-'} | {groups} | {counts}"
        )
    quarters: Counter[str] = Counter()
    amended: Counter[str] = Counter()
    for item in filings:
        if item.form not in {form_4, f"{form_4}/A"}:
            continue
        stamp = item.available_time
        label = f"{stamp.year}Q{(stamp.month - 1) // 3 + 1}"
        (amended if item.amended else quarters)[label] += 1
    typer.echo("Form 4 filings per quarter (by available_time; amendments excluded): " + (
        ", ".join(
            f"{label}={quarters[label]}" + (f" (+{amended[label]} 4/A)" if amended[label] else "")
            for label in sorted(quarters.keys() | amended.keys())
        ) or "none"
    ))


def _news_scorer(model_id: str, revision: str, batch_size: int, max_length: int) -> object:
    """Build the real FinBERT scorer (tests replace this function with a fake)."""
    return FinbertScorer(model_id, revision, batch_size=batch_size, max_length=max_length)


@features_app.command("score-news")
def features_score_news(
    tickers: str | None = typer.Option(None, "--tickers", help="Comma-separated tickers."),
    batch_size: int | None = typer.Option(None, "--batch-size", min=1),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Score at most N items."),
) -> None:
    """Score unscored visible headlines with the pinned FinBERT revision (derived table)."""
    resolved = load_settings()
    selected = _configured_feature_tickers(resolved, tickers)
    data_dir = _store_dir_or_fail(resolved)
    settings = load_feature_config()
    config = settings["news"]
    size = int(batch_size or config["batch_size"])
    scorer = None
    progress = ProgressPrinter(len(selected), "items scored", typer.echo)
    with Store(data_dir) as store:
        for item in selected:
            symbol = item.ticker.upper()
            pending = news_items_to_score(
                store, symbol, str(config["model_revision"]), datetime.now(timezone.utc)
            )
            if not pending.empty and scorer is None:
                scorer = _news_scorer(
                    str(config["model_id"]), str(config["model_revision"]), size,
                    int(config["max_length"]),
                )
            summary = score_news(
                store,
                symbol,
                scorer if scorer is not None else _NoPendingScorer(config),
                settings,
                limit=limit,
            )
            progress(symbol, summary.items_scored)
            typer.echo(f"{symbol}: items scored: {summary.items_scored}")
            typer.echo(f"  seconds taken: {summary.seconds:.1f}")
            typer.echo(f"  model: {summary.model_id} revision {summary.model_revision}")
            typer.echo(
                "  label distribution (this run): "
                + (", ".join(f"{k}={v}" for k, v in sorted(summary.labels.items())) or "none")
            )
            typer.echo(
                "  label distribution (all stored for this revision): "
                + (
                    ", ".join(f"{k}={v}" for k, v in sorted(summary.stored_labels.items()))
                    or "none"
                )
            )
            source = "scored now" if summary.samples_from_this_run else "already stored"
            typer.echo(f"  {len(summary.samples)} sampled headlines ({source}):")
            for sample in summary.samples:
                typer.echo(
                    f"    pos={sample['p_positive']:.3f} neg={sample['p_negative']:.3f} "
                    f"neu={sample['p_neutral']:.3f} [{sample['label']}] {sample['headline']}"
                )


class _NoPendingScorer:
    """Stands in when nothing needs scoring, so the model is never downloaded or loaded."""

    def __init__(self, config: dict[str, object]) -> None:
        self.model_id = str(config["model_id"])
        self.model_revision = str(config["model_revision"])

    def score(self, texts: list[str]) -> list[tuple[float, float, float]]:
        raise RuntimeError("no headlines were expected to need scoring")


def grid_as_of_any(day: date) -> datetime:
    """Return the 21:00 UTC cutoff for any trading date (grid_as_of needs a Friday)."""
    return datetime.combine(day, time(hour=21), tzinfo=timezone.utc)


# --------------------------------------------------------------------------- dataset

dataset_app = typer.Typer(
    help="Build and inspect the modeling dataset (targets + features).", no_args_is_help=True
)
app.add_typer(dataset_app, name="dataset")


def _dataset_registry() -> dict[str, object]:
    return feature_registry(load_feature_config())


@dataset_app.command("build")
def dataset_build() -> None:
    """Build targets and the wide feature matrix from stored prices and feature_values."""
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    model_config = load_model_config()
    registry = _dataset_registry()
    try:
        with Store(data_dir, read_only=True) as store:
            build = build_dataset(
                store,
                resolved.tickers,
                resolved.settings,
                model_config,
                registry,
                date.today(),
                PROJECT_ROOT / "configs",
            )
    except DatasetError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    paths = write_dataset(build, data_dir)
    manifest = build.manifest
    typer.echo(f"Dataset written: {paths['dataset']}")
    typer.echo(f"Feature status: {paths['feature_status']}")
    typer.echo(f"Manifest:       {paths['manifest']}")
    typer.echo(f"Latest pointer: {paths['dataset'].parent / 'latest.json'}")
    grid = manifest["grid"]
    typer.echo(
        f"Rows: {manifest['rows']['total']} = {len(manifest['tickers'])} tickers x "
        f"{grid['weeks']} grid weeks ({grid['first']}..{grid['last']}); "
        f"feature columns: {len(manifest['features'])}"
    )
    typer.echo(f"Rows by phase/label_status: {manifest['rows']['by_phase_and_label_status']}")


def _print_manifest(manifest: dict[str, object]) -> None:
    grid = manifest["grid"]
    rows = manifest["rows"]
    typer.echo(f"Built at:        {manifest['built_at']}")
    typer.echo(f"Dataset file:    {manifest['dataset_file']}")
    typer.echo(
        "Tickers:         "
        + ", ".join(
            f"{item['ticker']} ({item['sector']}, {item['sector_etf']})"
            for item in manifest["tickers"]
        )
    )
    typer.echo(
        f"Grid:            {grid['first']}..{grid['last']} ({grid['weeks']} weeks: "
        f"warmup {grid['warmup_weeks']}, window {grid['window_weeks']} from {grid['window_first']})"
    )
    typer.echo(f"Horizon:         {manifest['horizon_weeks']} weeks")
    typer.echo(f"Prices as of:    {manifest['price_as_of']}")
    typer.echo(f"Rows:            {rows['total']}")
    typer.echo(f"  by phase:            {rows['by_phase']}")
    typer.echo(f"  by label_status:     {rows['by_label_status']}")
    typer.echo(f"  by phase/status:     {rows['by_phase_and_label_status']}")
    typer.echo(f"  sector label_status: {rows['by_sector_label_status']}")
    typer.echo(
        f"Tier thresholds: {manifest['tier_thresholds']} "
        f"(computed over {manifest['tiers_computed_over']})"
    )
    typer.echo(f"Tier counts:     {manifest['tier_counts_window']}")
    typer.echo("Module groups:")
    for group, modules in manifest["module_groups"].items():
        count = sum(1 for info in manifest["features"].values() if info["group"] == group)
        typer.echo(f"  {group}: {','.join(modules)} ({count} features incl. xs)")
    typer.echo("Config hashes (sha256):")
    for name, digest in manifest["config_hashes"].items():
        typer.echo(f"  {name}: {digest[:16]}...")


@dataset_app.command("summary")
def dataset_summary() -> None:
    """Print the latest dataset manifest, label status per ticker, and most-missing features."""
    resolved = load_settings()
    try:
        loaded = load_latest(Path(resolved.settings.data_dir))
    except DatasetError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    _print_manifest(loaded.manifest)
    typer.echo("")
    typer.echo("label_status per ticker:")
    table = pd.crosstab(loaded.frame["ticker"], loaded.frame["label_status"])
    typer.echo(table.to_string())
    reasons = loaded.frame.loc[loaded.frame["label_status"] == "MISSING"]
    if not reasons.empty:
        typer.echo("Most common MISSING label reasons:")
        for (ticker, reason), count in (
            reasons.groupby(["ticker", "label_reason"]).size().sort_values(ascending=False)
        ).head(5).items():
            typer.echo(f"  {ticker} x{count}: {reason}")
    typer.echo("")
    typer.echo("10 most-missing features over window rows:")
    features = loaded.manifest["features"]
    ranked = sorted(
        features.items(),
        key=lambda item: (-(item[1]["missing_share_window"] or 0.0), item[0]),
    )[:10]
    for name, info in ranked:
        share = info["missing_share_window"]
        typer.echo(
            f"  {name:<40} {info['module']:<14} missing={share:.3f} tier={info['tier_window']}"
        )


def _format_number(value: object, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NULL"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


@dataset_app.command("show")
def dataset_show(
    ticker: str,
    show_date: str = typer.Option(..., "--date", help="Grid Friday YYYY-MM-DD."),
) -> None:
    """Print one dataset row: base, every target day, targets, and features by module."""
    try:
        wanted = date.fromisoformat(show_date)
    except ValueError as error:
        raise typer.BadParameter("--date must be YYYY-MM-DD", param_hint="--date") from error
    resolved = load_settings()
    try:
        loaded = load_latest(Path(resolved.settings.data_dir))
    except DatasetError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    frame = loaded.frame
    match = frame.loc[(frame["ticker"] == ticker.upper()) & (frame["grid_date"] == wanted)]
    if match.empty:
        typer.echo(f"No dataset row for {ticker.upper()} on {wanted} (grid dates are Fridays).")
        raise typer.Exit(1)
    row = match.iloc[0]
    typer.echo(f"Ticker {row['ticker']} ({row['sector']}, sector ETF {row['sector_etf']})")
    typer.echo(f"grid_date:            {row['grid_date']} ({row['phase']})")
    typer.echo(f"as_of:                {row['as_of']}")
    typer.echo(f"base_day:             {row['base_day']}")
    typer.echo(f"base TR index:        {_format_number(row['base_tr_index'])}")
    typer.echo(f"base close (raw):     {_format_number(row['base_close'])}")
    typer.echo(f"target week:          {row['target_week_start']}..{row['target_week_end']}")
    days = row["target_days"] or []
    values = row["target_tr_index"] or []
    if days:
        typer.echo("target days (total-return index):")
        for day, value in zip(days, values, strict=True):
            typer.echo(f"  {day}  {_format_number(value)}")
    else:
        typer.echo("target days:          none")
    typer.echo(f"avg TR index:         {_format_number(row['avg_tr_index'])}")
    for name in ("y_total", "y_spy", "y_sector", "y_excess", "y_sector_excess"):
        typer.echo(f"{name + ':':<22}{_format_number(row[name])}")
    typer.echo(f"label_available_time: {row['label_available_time']}")
    typer.echo(f"label_status:         {row['label_status']}")
    label_reason = row["label_reason"] if isinstance(row["label_reason"], str) else None
    sector_reason = (
        row["sector_label_reason"] if isinstance(row["sector_label_reason"], str) else None
    )
    if label_reason:
        typer.echo(f"label_reason:         {label_reason}")
    typer.echo(f"sector_label_status:  {row['sector_label_status']}")
    if sector_reason and sector_reason != label_reason:
        typer.echo(f"sector_label_reason:  {sector_reason}")
    typer.echo(f"integrity_score:      {_format_number(row['integrity_score'], 3)}")
    features = loaded.manifest["features"]
    status = loaded.status
    status = status.loc[
        status["ticker"].isin([row["ticker"], GLOBAL_TICKER])
        & (status["grid_date"] == row["grid_date"])
    ].set_index("feature")
    by_module: dict[str, list[str]] = {}
    for name, info in features.items():
        by_module.setdefault(info["module"], []).append(name)
    for module, names in by_module.items():
        group = (
            "each follows its base feature's group"
            if module == XS_MODULE
            else f"group {features[names[0]]['group']}"
        )
        typer.echo(f"[{module}] ({group})")
        for name in names:
            value = row[name]
            note = ""
            if pd.isna(value) and name in status.index:
                note = f"  MISSING: {status.loc[name, 'reason']}"
            typer.echo(f"  {name:<44} {_format_number(value)}{note}")


@dataset_app.command("leak-check")
def dataset_leak_check() -> None:
    """Assert label timing, target-day ordering, feature as_of, and PENDING rules."""
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    try:
        loaded = load_latest(data_dir)
    except DatasetError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    with Store(data_dir, read_only=True) as store:
        latest = latest_available_time(store, "global", "price_daily", "SPY", "close")
    ticker_features, global_features = feature_columns(_dataset_registry())
    result = leak_check(
        loaded.frame,
        loaded.status,
        int(loaded.manifest["horizon_weeks"]),
        latest,
        ticker_features,
        global_features,
    )
    typer.echo(f"Dataset: {loaded.paths['dataset'].name}")
    typer.echo(f"Latest stored SPY price available at: {latest}")
    for name, count in result["counts"].items():
        typer.echo(f"  {name}: {count}")
    violations = result["violations"]
    typer.echo(f"Violations: {len(violations)}")
    for line in violations[:20]:
        typer.echo(f"  {line}")
    if violations:
        raise typer.Exit(1)


# --------------------------------------------------------------------------- train

train_app = typer.Typer(
    help="Walk-forward training of module predictors and baselines.", no_args_is_help=True
)
app.add_typer(train_app, name="train")


def _load_dataset_or_fail(data_dir: Path) -> object:
    try:
        return load_latest(data_dir)
    except DatasetError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error


def _manifest_groups(manifest: dict[str, object]) -> dict[str, str]:
    return {name: str(info["group"]) for name, info in manifest["features"].items()}


def _ts(value: object) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "NA"
    return f"{pd.Timestamp(value):%Y-%m-%d %H:%M} UTC"


def _print_explanation(explanation: object, horizon_weeks: int) -> None:
    fold = explanation.fold
    train = fold.train
    typer.echo(f"Module:              {explanation.module} (target {explanation.target})")
    typer.echo(f"Requested date:      {explanation.requested_date}")
    typer.echo(
        f"Fold retrain date:   {explanation.retrain_date}"
        + ("" if explanation.is_retrain_date else " (model in use for the requested date)")
    )
    typer.echo(f"Schedule:            {explanation.schedule_note}")
    typer.echo(f"Training cutoff:     label_available_time <= {_ts(train.cutoff)}")
    typer.echo(f"Training grid dates: {train.first_date}..{train.last_date}")
    typer.echo(f"train_label_until:   {_ts(train.label_until)}")
    typer.echo(
        f"Rows:                {train.n_rows} rows over {train.n_dates} distinct grid dates"
        + (f" (labels need {horizon_weeks} weeks after grid_date)" if horizon_weeks else "")
    )
    if explanation.rows_by_ticker:
        typer.echo(
            "Rows by ticker:      "
            + ", ".join(f"{k}={v}" for k, v in explanation.rows_by_ticker.items())
        )
    typer.echo(f"Status:              {fold.status}" + (f" ({fold.reason})" if fold.reason else ""))
    typer.echo(
        f"Feature tiers on the training rows ({len(fold.used)} used, "
        f"{len(fold.excluded)} experimental excluded):"
    )
    for name, info in fold.tiers.items():
        share = info["missing_share"]
        shown = "NA" if share is None else f"{share:.3f}"
        mark = "used" if name in fold.used else "EXCLUDED"
        typer.echo(f"  {name:<44} {info['tier']:<12} missing={shown:<6} {mark}")
    if explanation.importances:
        typer.echo(
            f"Top {len(explanation.importances)} permutation importances on the training rows "
            "(increase in MSE when shuffled, mean +- std):"
        )
        for name, mean, std in explanation.importances:
            typer.echo(f"  {name:<44} {mean:+.6f} +- {std:.6f}")
    else:
        typer.echo("Permutation importances: none (no model trained in this fold)")


@train_app.command("modules")
def train_modules(
    module: str | None = typer.Option(None, "--module", help="One module group or baseline."),
    all_modules: bool = typer.Option(False, "--all", help="Every module group and baseline."),
    explain: str | None = typer.Option(
        None, "--explain-fold", help="Print one module's fold for --date instead of training."
    ),
    explain_date: str | None = typer.Option(None, "--date", help="Grid Friday YYYY-MM-DD."),
) -> None:
    """Fill module_predictions with walk-forward predictions, or explain one fold."""
    from stockforecast.train.walk_forward import (
        WalkForwardError,
        available_modules,
        explain_fold,
        run_walk_forward,
    )

    chosen = sum(1 for item in (module, explain) if item) + (1 if all_modules else 0)
    if chosen != 1:
        raise typer.BadParameter("give exactly one of --module NAME, --all, --explain-fold NAME")
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    model_config = load_model_config()
    loaded = _load_dataset_or_fail(data_dir)
    groups = _manifest_groups(loaded.manifest)
    build_id = loaded.paths["dataset"].stem

    if explain:
        if not explain_date:
            raise typer.BadParameter("--explain-fold needs --date", param_hint="--date")
        try:
            day = date.fromisoformat(explain_date)
        except ValueError as error:
            raise typer.BadParameter("--date must be YYYY-MM-DD", param_hint="--date") from error
        try:
            explanation = explain_fold(loaded.frame, groups, model_config, explain, day)
        except WalkForwardError as error:
            typer.echo(f"ERROR: {error}", err=True)
            raise typer.Exit(1) from error
        typer.echo(f"Dataset: {loaded.paths['dataset'].name}")
        _print_explanation(explanation, int(loaded.manifest["horizon_weeks"]))
        return

    modules = available_modules(model_config) if all_modules else [str(module)]
    try:
        result = run_walk_forward(loaded.frame, groups, model_config, modules, build_id)
    except WalkForwardError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    with Store(data_dir) as store:
        written = store.replace_module_predictions(modules, result.predictions)

    walk = model_config.walk_forward
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = data_dir / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"modules_{stamp}.log"
    log_lines = [
        f"dataset {build_id}; retrain every {walk.retrain_every_weeks} grid weeks; "
        f"min_train_dates {walk.min_train_dates}, min_train_rows {walk.min_train_rows}"
    ]
    typer.echo(f"Dataset: {loaded.paths['dataset'].name}")
    typer.echo(log_lines[0])
    predictions = result.predictions
    for (name, target), group in predictions.groupby(["module", "target_name"], sort=False):
        folds = [f for f in result.folds if f.module == name and f.target == target]
        counts = group["status"].value_counts().to_dict()
        typer.echo("")
        typer.echo(
            f"[{name} -> {target}] predictions OK={counts.get('OK', 0)} "
            f"SKIPPED={counts.get('SKIPPED', 0)}; folds trained: "
            f"{sum(1 for f in folds if f.status == 'OK')}/{len(folds)}"
        )
        log_lines.append(f"[{name} -> {target}]")
        for fold in folds:
            line = (
                f"  fold {fold.retrain_date}: rows={fold.train.n_rows} "
                f"dates={fold.train.n_dates} label_until={_ts(fold.train.label_until)} "
                + (
                    ""
                    if name in BASELINE_NAMES
                    else f"used={len(fold.used)} excluded={len(fold.excluded)} "
                )
                + fold.status
                + (f" ({fold.reason})" if fold.reason else "")
            )
            typer.echo(line)
            log_lines.append(line)
            if name not in BASELINE_NAMES:
                log_lines.append(f"    used: {','.join(fold.used) or '-'}")
                log_lines.append(f"    excluded (experimental): {','.join(fold.excluded) or '-'}")
        skipped = group.loc[group["status"] == "SKIPPED", "reason"]
        for reason, count in Counter(_reason_kind(r) for r in skipped).most_common(3):
            typer.echo(f"  SKIPPED x{count}: {reason}")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    typer.echo("")
    typer.echo(f"module_predictions rows written: {written} (modules: {', '.join(modules)})")
    typer.echo(f"Fold log with the excluded (experimental) features per fold: {log_path}")


BASELINE_NAMES = ("baseline_zero", "baseline_ticker_mean", "baseline_market_mean")


def _reason_kind(reason: str) -> str:
    """Group SKIPPED reasons that only differ by their date/counts."""
    if reason.startswith("not enough training data"):
        return "not enough training data (below min_train_dates / min_train_rows)"
    if reason.startswith("ticker has"):
        return "ticker has fewer training labels than walk_forward.min_ticker_labels"
    return reason


EVAL_PHASE_HELP = (
    "window (default: the last window_weeks weeks of the window), all-window, warmup or all."
)


def _evaluation_frame(frame: pd.DataFrame, phase: str, resolved: object) -> (
    tuple[pd.DataFrame, str, str]
):
    from stockforecast.evaluate.module_report import EVAL_PHASES, evaluation_frame

    if phase not in EVAL_PHASES:
        raise typer.BadParameter(f"--phase must be one of {', '.join(EVAL_PHASES)}")
    return evaluation_frame(frame, phase, resolved.settings.window_weeks)


@report_app.command("modules")
def report_modules(
    phase: str = typer.Option("window", "--phase", help=EVAL_PHASE_HELP),
) -> None:
    """Out-of-sample error per module and baseline (label-OK rows of the chosen phase)."""
    from stockforecast.evaluate.module_report import build_module_report, format_table

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    loaded = _load_dataset_or_fail(data_dir)
    frame, phase, note = _evaluation_frame(loaded.frame, phase, resolved)
    typer.echo(f"Evaluation phase {note}")
    with Store(data_dir, read_only=True) as store:
        predictions = store.read_module_predictions()
    if predictions.empty:
        typer.echo(
            "No module_predictions stored; run `python -m stockforecast train modules --all`."
        )
        raise typer.Exit(1)
    min_universe = int(load_feature_config()["xs"]["min_universe"])
    horizon = int(loaded.manifest["horizon_weeks"])
    report = build_module_report(
        predictions,
        frame,
        phase,
        horizon,
        min_universe,
        expected_build_id=loaded.paths["dataset"].stem,
    )
    for line in report.warnings:
        typer.echo(line)
    typer.echo(
        f"Phase: {phase}; {len(report.phase_dates)} grid dates"
        + (
            f" ({report.phase_dates[0]}..{report.phase_dates[-1]})"
            if report.phase_dates
            else ""
        )
        + "; scored rows: prediction status OK and label_status OK."
    )
    typer.echo(
        f"Non-overlapping dates for IC t-stat and hit rate: every {horizon}th grid date of the "
        f"phase ({len(report.non_overlap_dates)}: "
        + ", ".join(str(day) for day in report.non_overlap_dates)
        + ")"
    )
    typer.echo(
        f"IC = Spearman(prediction, realized) per grid date, averaged; needs >= "
        f"{min_universe} tickers (xs.min_universe) that date. R2_vs_zero = 1 - SSE/SSE(zero)."
    )
    for table in report.tables:
        typer.echo("")
        typer.echo(f"== {table.title} ==")
        typer.echo(format_table(table.rows))
        for note in dict.fromkeys(table.notes):
            typer.echo(f"  NA: {note}")


# --------------------------------------------------------------------------- combine


def _read_derived(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with Store(data_dir, read_only=True) as store:
        return (
            store.read_module_predictions(),
            store.read_combine_weights(),
            store.read_combined_predictions(),
        )


def _build_warning(frame: pd.DataFrame, build_id: str, rerun: str) -> str | None:
    builds = sorted({str(value) for value in frame["dataset_build_id"].dropna()})
    if builds and builds != [build_id]:
        return f"WARNING: rows come from dataset build(s) {builds}, latest is {build_id}; {rerun}"
    return None


@train_app.command("combine")
def train_combine() -> None:
    """Fit the lagged combination weights and fill combine_weights / combined_predictions."""
    from stockforecast.train.combine import CombineError, run_combine

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    model_config = load_model_config()
    loaded = _load_dataset_or_fail(data_dir)
    build_id = loaded.paths["dataset"].stem
    predictions, _, _ = _read_derived(data_dir)
    if predictions.empty:
        typer.echo(
            "No module_predictions stored; run `python -m stockforecast train modules --all`."
        )
        raise typer.Exit(1)
    warning = _build_warning(predictions, build_id, "rerun `train modules --all` first.")
    if warning:
        typer.echo(warning)
    try:
        result = run_combine(loaded.frame, predictions, model_config, build_id)
    except CombineError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    with Store(data_dir) as store:
        n_weights, n_rows = store.replace_combined(result.weights, result.predictions)

    cfg = model_config.combine
    schedule = result.schedule
    typer.echo(f"Dataset: {loaded.paths['dataset'].name}")
    typer.echo(
        f"Weights: >= 0, sum <= 1 per part, w_zero = 1 - sum; objective MSE + lambda "
        f"{cfg.penalty:g} x ||w - w_prior||^2 (prior_total {cfg.prior_total:g}); "
        f"min_module_coverage {cfg.min_module_coverage:g}, min_weight_dates "
        f"{cfg.min_weight_dates}, refit every {cfg.retrain_every_weeks} grid weeks."
    )
    if cfg.disabled_modules:
        typer.echo(
            f"Disabled modules (weight 0 in every fit, still trained and reported): "
            f"{', '.join(cfg.disabled_modules)}"
        )
    typer.echo(
        f"Fits: {len(schedule)} dates ({schedule[0]}..{schedule[-1]}); lag rule: a fit at T "
        "uses labels with label_available_time <= grid_as_of(T) only."
    )
    weights = result.weights
    sums = weights.groupby(["fit_grid_date", "part"])["weight"].sum()
    typer.echo(
        f"Constraint check over {len(sums)} fits: min weight {weights['weight'].min():.6f}, "
        f"max sum of weights {sums.max():.6f}"
    )
    for part in ("excess", "spy"):
        fits = [fit for fit in result.fits if fit.part == part]
        counts = Counter(fit.status for fit in fits)
        first_ok = next((fit.fit_date for fit in fits if fit.status == "OK"), None)
        typer.echo(
            f"  {part}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            + f"; first OK fit: {first_ok or 'none'}"
        )
        last = fits[-1]
        shown = ", ".join(
            f"{module} {last.weights[module]:.3f}"
            + (
                " (disabled)"
                if module in last.disabled
                else ("" if last.eligible[module] else " (-)")
            )
            for module in last.modules
        )
        typer.echo(
            f"    latest fit {last.fit_date} [{last.status}] {last.n_rows} rows / "
            f"{last.n_dates} label dates: {shown}; w_zero {last.w_zero:.3f}"
        )
    status_counts = result.predictions["status"].value_counts().sort_index()
    typer.echo(
        "combined_predictions rows: "
        + ", ".join(f"{k}={int(v)}" for k, v in status_counts.items())
        + " ('(-)' = module not eligible in that fit; '(disabled)' = "
        "combine.disabled_modules, weight 0, not fit)"
    )
    skipped = result.predictions.loc[result.predictions["status"] == "SKIPPED", "reason"]
    for reason, count in Counter(skipped).most_common(3):
        typer.echo(f"  SKIPPED x{count}: {reason}")
    latest = result.predictions.loc[
        result.predictions["grid_date"] == result.predictions["grid_date"].max()
    ]
    typer.echo(f"Latest grid date {latest['grid_date'].iloc[0]}:")
    for row in latest.itertuples(index=False):
        if row.status == "SKIPPED":
            typer.echo(f"  {row.ticker:<5} SKIPPED ({row.reason})")
            continue
        price = "NA" if pd.isna(row.price_hat) else f"{row.price_hat:.2f}"
        base = "NA" if pd.isna(row.base_close) else f"{row.base_close:.2f}"
        typer.echo(
            f"  {row.ticker:<5} y_total_hat {row.y_total_hat:+.4f} (spy {row.y_spy_hat:+.4f}, "
            f"excess {row.y_excess_hat:+.4f}) base_close {base} price_hat {price} "
            f"coverage {row.weight_coverage:.2f} integrity {row.integrity_score:.2f} [{row.status}]"
        )
    typer.echo(f"combine_weights rows written: {n_weights}; combined_predictions rows: {n_rows}")


@report_app.command("combined")
def report_combined(
    phase: str = typer.Option("window", "--phase", help=EVAL_PHASE_HELP),
) -> None:
    """Combined forecast next to every module and baseline, plus the weight history."""
    from stockforecast.evaluate.combined_report import (
        build_combined_report,
        render_combined_report,
    )

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    loaded = _load_dataset_or_fail(data_dir)
    frame, phase, note = _evaluation_frame(loaded.frame, phase, resolved)
    typer.echo(f"Evaluation phase {note}")
    model_config = load_model_config()
    predictions, weights, combined = _read_derived(data_dir)
    if combined.empty or weights.empty:
        typer.echo("No combined predictions stored; run `python -m stockforecast train combine`.")
        raise typer.Exit(1)
    build_id = loaded.paths["dataset"].stem
    warning = _build_warning(combined, build_id, "rerun `train combine`.")
    if warning:
        typer.echo(warning)
    report = build_combined_report(
        predictions,
        combined,
        weights,
        frame,
        phase,
        int(loaded.manifest["horizon_weeks"]),
        int(load_feature_config()["xs"]["min_universe"]),
        model_config.walk_forward.stock_target,
        model_config.walk_forward.regime_target,
        expected_build_id=build_id,
        disabled=model_config.combine.disabled_modules,
    )
    for line in render_combined_report(report, phase):
        typer.echo(line)


# --------------------------------------------------------------------------- final model


@train_app.command("final")
def train_final_command(
    no_promote: bool = typer.Option(
        False, "--no-promote", help="Save the model but leave models/latest.json unchanged."
    ),
) -> None:
    """Train every predictor on all labeled rows and save a dated model folder."""
    from stockforecast.evaluate.combined_report import (
        build_combined_report,
        render_combined_report,
        residual_quantiles,
    )
    from stockforecast.models.registry import (
        MODELS_DIR,
        git_state,
        load_model,
        model_id,
        render_card,
        save_model,
        versions,
        weights_payload,
    )
    from stockforecast.settings import DEFAULT_CONFIG_DIR
    from stockforecast.train.combine import PART_EXCESS, CombineError, latest_fits
    from stockforecast.train.dataset import config_hashes
    from stockforecast.train.final import (
        FinalModel,
        features_payload,
        train_final,
        training_payload,
    )

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    model_config = load_model_config()
    loaded = _load_dataset_or_fail(data_dir)
    build_id = loaded.paths["dataset"].stem
    groups = _manifest_groups(loaded.manifest)
    with Store(data_dir, read_only=True) as store:
        cutoff = latest_available_time(store, "global", "price_daily", "SPY", "close")
    if cutoff is None:
        typer.echo("ERROR: no stored SPY prices; run `python -m stockforecast fetch prices`.")
        raise typer.Exit(1)
    predictions, weights, combined = _read_derived(data_dir)
    try:
        fits = latest_fits(weights, model_config.combine.disabled_modules)
    except CombineError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    warning = _build_warning(weights, build_id, "rerun `train combine`.")
    if warning:
        typer.echo(warning)

    predictors = train_final(loaded.frame, groups, model_config, cutoff)
    model = FinalModel(predictors=predictors, fits=fits)
    report = build_combined_report(
        predictions,
        combined,
        weights,
        loaded.frame,
        "window",
        int(loaded.manifest["horizon_weeks"]),
        int(load_feature_config()["xs"]["min_universe"]),
        model_config.walk_forward.stock_target,
        model_config.walk_forward.regime_target,
        expected_build_id=build_id,
        disabled=model_config.combine.disabled_modules,
    )
    report_lines = render_combined_report(report, "window")
    residuals = residual_quantiles(combined, loaded.frame, "window")
    created_at = datetime.now(timezone.utc).replace(microsecond=0)
    frame = loaded.frame
    info = {
        "created_at": created_at.isoformat(),
        "dataset_build_id": build_id,
        "dataset_built_at": loaded.manifest.get("built_at"),
        "dataset_price_as_of": loaded.manifest.get("price_as_of"),
        "config_hashes": config_hashes(DEFAULT_CONFIG_DIR),
        "dataset_config_hashes": loaded.manifest.get("config_hashes"),
        "git": git_state(),
        "versions": versions(),
        "label_until": cutoff.isoformat(),
        "training_rule": "label_status OK and label_available_time <= label_until",
        "rows": {
            "dataset": int(len(frame)),
            "label_ok": int((frame["label_status"] == "OK").sum()),
        },
        "training": training_payload(predictors),
        # The integrity score's core features (dataset tiers): predict reuses them.
        "integrity_core_features": [
            name for name, item in loaded.manifest["features"].items()
            if item.get("tier_window") == "core"
        ],
        "combine_disabled_modules": list(model_config.combine.disabled_modules),
        "weights": {
            "fit_grid_date": fits[PART_EXCESS].fit_date.isoformat(),
            "status": {part: fit.status for part, fit in fits.items()},
            "source": "latest fit in combine_weights",
        },
    }
    features = features_payload(predictors)
    name = model_id(created_at)
    card = render_card(name, info, weights_payload(fits), features, residuals, report_lines)
    path = save_model(
        MODELS_DIR, created_at, model, features, info, residuals, card, promote=not no_promote
    )

    last_rows = frame.loc[frame["grid_date"] >= fits[PART_EXCESS].fit_date]
    before = model.predict(last_rows, build_id)
    after = load_model(path).predict(last_rows, build_id)
    pd.testing.assert_frame_equal(before, after, check_exact=True)

    typer.echo(f"Dataset: {loaded.paths['dataset'].name}")
    typer.echo(f"Training cutoff (latest stored SPY price time): {_ts(cutoff)}")
    for module, item in info["training"].items():
        p = predictors[module]
        detail = (
            f"used={len(p.features_used)} excluded={len(p.features_excluded)}"
            if module in model_config.module_groups
            else ""
        )
        typer.echo(
            f"  {module:<22} -> {item['target']:<8} {item['status']:<7} rows={item['rows']:<4} "
            f"dates={item['grid_dates']:<4} {item['first_grid_date']}..{item['last_grid_date']} "
            f"{detail}" + (f" ({p.reason})" if p.reason else "")
        )
    for part, fit in fits.items():
        typer.echo(
            f"  weights {part}: fit {fit.fit_date} [{fit.status}] "
            + ", ".join(f"{m} {w:.3f}" for m, w in fit.weights.items())
            + f"; w_zero {fit.w_zero:.3f}"
        )
    typer.echo(
        f"Residuals (window, n={residuals['count']}): "
        + ", ".join(
            f"q{q}={'NA' if v is None else f'{v:+.4f}'}" for q, v in residuals["quantiles"].items()
        )
    )
    typer.echo(
        f"Reload check: {len(after)} rows of the last fold (grid_date >= "
        f"{fits[PART_EXCESS].fit_date}) re-predicted from disk, identical."
    )
    typer.echo(f"Saved {path}")
    typer.echo("  " + ", ".join(sorted(item.name for item in path.iterdir())))
    stems = sorted(item.stem for item in (path / "predictors").iterdir())
    typer.echo(f"  predictors: {', '.join(stems)}")
    if no_promote:
        typer.echo(f"models/latest.json unchanged (--no-promote); new model {path.name}")
    else:
        typer.echo(f"models/latest.json -> {path.name}")


models_app = typer.Typer(help="List and show saved final models.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list() -> None:
    """Print every saved model folder (newest last; * marks models/latest.json)."""
    from stockforecast.models.registry import MODELS_DIR, list_models

    rows = list_models(MODELS_DIR)
    if not rows:
        typer.echo(f"No model folders under {MODELS_DIR}; run `train final` first.")
        return
    typer.echo(f"Models under {MODELS_DIR}:")
    for row in rows:
        files = row["missing_files"]
        missing = f" MISSING FILES: {', '.join(files)}" if files else ""
        typer.echo(
            f"{'*' if row['latest'] else ' '} {row['model_id']}  created {row['created_at']}  "
            f"dataset {row['dataset_build_id']}  label_until {row['label_until']}  weights fit "
            f"{row['weights_fit_grid_date']} {row['weights_status']}{missing}"
        )


def _unscored_log_models() -> dict[str, str]:
    """Model ids referenced by prediction_log rows that are not scored yet."""
    from stockforecast.infer.predict import score_log
    from stockforecast.train.dataset import price_context

    resolved = load_settings()
    data_dir = Path(resolved.settings.data_dir)
    if not (data_dir / "store.duckdb").is_file():
        return {}
    with Store(data_dir, read_only=True) as store:
        if not store._has_table("prediction_log"):  # noqa: SLF001
            return {}
        log = store.read_prediction_log()
        if log.empty:
            return {}
        try:
            context = price_context(store)
        except DatasetError:
            # Without a price calendar nothing can be scored: protect every logged model.
            return {
                str(model): "referenced by prediction_log (prices unreadable)"
                for model in log["model_id"].unique()
            }
        result = score_log(store, log, context)
    counts = Counter()
    for frame in (result.pending, result.unscorable):
        if not frame.empty:
            counts.update(str(model) for model in frame["model_id"])
    return {
        model: f"referenced by {count} unscored prediction_log row(s)"
        for model, count in counts.items()
    }


@models_app.command("prune")
def models_prune(
    keep: int = typer.Option(..., "--keep", min=0, help="Keep the newest N model folders."),
    yes: bool = typer.Option(False, "--yes", help="Really delete (default: only list)."),
) -> None:
    """Delete model folders beyond the newest N (never latest.json's model, never a model
    referenced by prediction_log rows that are not scored yet). Lists only without --yes."""
    from stockforecast.models.registry import (
        MODELS_DIR,
        ModelRegistryError,
        delete_models,
        latest_model_id,
        prune_plan,
    )

    protected = _unscored_log_models()
    latest = latest_model_id(MODELS_DIR)
    if latest:
        protected[latest] = "models/latest.json"
    try:
        delete, kept = prune_plan(MODELS_DIR, keep, protected)
    except ModelRegistryError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Model folders under {MODELS_DIR}: {len(delete) + len(kept)}; keep newest {keep}")
    for name, reason in kept.items():
        typer.echo(f"  keep    {name}  ({reason})")
    for name in delete:
        typer.echo(f"  {'delete' if yes else 'WOULD delete'}  {name}")
    if not delete:
        typer.echo("Nothing to delete.")
        return
    if not yes:
        typer.echo(f"Dry listing only: rerun with --yes to delete {len(delete)} folder(s).")
        return
    deleted = delete_models(MODELS_DIR, delete, protected)
    typer.echo(f"Deleted {len(deleted)} model folder(s).")


# --------------------------------------------------------------------------- evaluation


def _realized_raw_prices(data_dir: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Realized target-week average raw close per scored row (stored prices, as-of layer).

    Every target day must have a stored close; otherwise the value is NULL with a reason.
    """
    records: list[dict[str, object]] = []
    with Store(data_dir, read_only=True) as store:
        cutoff = latest_available_time(store, "global", "price_daily", "SPY", "close")
        for ticker, group in rows.groupby("ticker", sort=True):
            closes: dict[date, float] = {}
            if cutoff is not None:
                visible = AsOfPanel(store, "ticker", "price_daily", str(ticker)).at(cutoff)
                for item in visible.loc[visible["field"].eq("close")].itertuples(index=False):
                    if item.value_num is not None and not pd.isna(item.value_num):
                        closes[pd.Timestamp(item.event_time).date()] = float(item.value_num)
            for row in group.itertuples(index=False):
                raw_days = row.target_days if row.target_days is not None else []
                days = [pd.Timestamp(day).date() for day in raw_days]
                missing = [day for day in days if day not in closes]
                value = None
                reason = None
                if not days:
                    reason = "no target days"
                elif missing:
                    reason = f"no stored close on {missing[0]}"
                else:
                    value = sum(closes[day] for day in days) / len(days)
                records.append(
                    {
                        "ticker": ticker,
                        "grid_date": row.grid_date,
                        "realized_avg_raw_close": value,
                        "raw_reason": reason,
                    }
                )
    frame = pd.DataFrame.from_records(
        records, columns=["ticker", "grid_date", "realized_avg_raw_close", "raw_reason"]
    )
    frame["realized_avg_raw_close"] = frame["realized_avg_raw_close"].astype("float64")
    return frame


@report_app.command("eval")
def report_eval(
    model: str | None = typer.Option(
        None, "--model", help="Model id or 'latest': also copy report.md there as eval.md."
    ),
    phase: str = typer.Option(
        "window", "--phase", help="window (default: the last window_weeks weeks) or all-window."
    ),
) -> None:
    """Out-of-sample evaluation: baselines, cross-sectional skill, ablation, calibration."""
    from stockforecast.evaluate.eval_report import (
        build_eval_report,
        render_markdown,
        render_terminal,
        scored_rows,
        write_tables,
    )
    from stockforecast.models.registry import (
        EVAL_FILE,
        MODELS_DIR,
        ModelRegistryError,
        attach_eval,
        resolve,
    )
    from stockforecast.train.combine import CombineError

    model_path = None
    if model is not None:
        try:
            model_path = resolve(MODELS_DIR, model)
        except ModelRegistryError as error:
            typer.echo(f"ERROR: {error}", err=True)
            raise typer.Exit(1) from error
    if phase not in ("window", "all-window"):
        raise typer.BadParameter("--phase must be window or all-window")
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    loaded = _load_dataset_or_fail(data_dir)
    eval_frame, _, phase_note = _evaluation_frame(loaded.frame, phase, resolved)
    model_config = load_model_config()
    predictions, _, combined = _read_derived(data_dir)
    if combined.empty or predictions.empty:
        typer.echo(
            "No combined or module predictions stored; run `train modules --all` and "
            "`train combine` first."
        )
        raise typer.Exit(1)
    build_id = loaded.paths["dataset"].stem
    raw_prices = _realized_raw_prices(data_dir, scored_rows(combined, eval_frame))
    typer.echo(f"Evaluation phase {phase_note}")
    try:
        report = build_eval_report(
            eval_frame,
            predictions,
            combined,
            model_config,
            int(loaded.manifest["horizon_weeks"]),
            int(load_feature_config()["xs"]["min_universe"]),
            build_id,
            raw_prices=raw_prices,
        )
    except CombineError as error:
        typer.echo(f"ERROR (ablation refit): {error}", err=True)
        raise typer.Exit(1) from error
    created_at = datetime.now(timezone.utc).replace(microsecond=0)
    eval_id = f"eval_{created_at:%Y%m%dT%H%M%SZ}"
    folder = PROJECT_ROOT / "reports" / eval_id
    folder.mkdir(parents=True, exist_ok=False)
    title = f"Evaluation report {eval_id}"
    markdown = render_markdown(report, title)
    header = [
        f"- Created at: {created_at.isoformat()}",
        f"- Dataset: {loaded.paths['dataset'].name}",
        f"- Evaluation phase: {phase_note}",
        f"- Model: {model_path.name if model_path else 'none (store tables only)'}",
        "",
    ]
    markdown = markdown.replace("\n## Verdict", "\n" + "\n".join(header) + "\n## Verdict", 1)
    (folder / "report.md").write_text(markdown, encoding="utf-8")
    written = write_tables(report, folder)
    for line in render_terminal(report):
        typer.echo(line)
    typer.echo("")
    typer.echo(f"Wrote {folder}")
    typer.echo("  report.md, " + ", ".join(written))
    if report.banner:
        typer.echo("  (CSV files start with a '# UNIVERSE TOO SMALL' comment line; read them "
                   "with pandas.read_csv(path, comment='#'))")
    if model_path is not None:
        attach_eval(
            model_path,
            eval_id,
            markdown,
            report.interval_rule,
            {"eval_id": eval_id, "created_at": created_at.isoformat(), **report.summary,
             "verdict": report.verdict},
        )
        typer.echo(
            f"Copied report.md to {model_path / EVAL_FILE}; info.json: eval_id {eval_id} and "
            f"the interval rule ({report.interval_rule['method']}, k "
            f"{report.interval_rule['k']:g}). Predictors and weights unchanged."
        )


@report_app.command("visual")
def report_visual(
    model: str = typer.Option("latest", "--model", help="Model id or 'latest'."),
    tickers: str = typer.Option(
        "AAPL,NVDA,XOM", "--tickers", help="Comma-separated tickers for section 5."
    ),
) -> None:
    """Visual report: PNG figures and a self-contained index.html (read-only)."""
    from stockforecast.evaluate.visual.inputs import load_inputs
    from stockforecast.evaluate.visual.report import render_figures, write_report
    from stockforecast.models import registry as model_registry

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    wanted = [item.strip().upper() for item in tickers.split(",") if item.strip()]
    try:
        inputs = load_inputs(
            data_dir,
            model_registry.MODELS_DIR,
            REPORTS_DIR,
            model,
            wanted,
            _dataset_registry(),
            load_model_config(),
            int(resolved.settings.window_weeks),
            int(load_feature_config()["xs"]["min_universe"]),
        )
    except (DatasetError, model_registry.ModelRegistryError) as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    missing = [t for t in wanted if t not in set(inputs.dataset["ticker"])]
    shown = [t for t in wanted if t not in missing]
    if missing:
        typer.echo(f"Not in the dataset (no ticker view): {', '.join(missing)}")
    typer.echo(
        f"Model: {inputs.model_path.name if inputs.model_path else 'none'}; dataset "
        f"{inputs.build_id}; evaluation {inputs.eval_dir.name if inputs.eval_dir else 'none'}"
    )
    typer.echo("Drawing figures:")
    results = render_figures(inputs, shown, typer.echo)
    created_at = datetime.now(timezone.utc).replace(microsecond=0)
    folder = REPORTS_DIR / f"visual_{created_at:%Y%m%dT%H%M%SZ}"
    header = [
        f"Model: {inputs.model_path.name if inputs.model_path else 'yok'}",
        f"Veri seti: {inputs.build_id}",
        f"Değerlendirme raporu: {inputs.eval_dir.name if inputs.eval_dir else 'yok'}",
        f"Hisseler: {', '.join(shown) or 'yok'}"
        + (f" (veri setinde olmayan: {', '.join(missing)})" if missing else ""),
    ]
    written = write_report(results, folder, header, created_at)
    notes = [r for r in results if r.png is None]
    typer.echo("")
    typer.echo(f"Wrote {folder}")
    typer.echo(f"  index.html and {len(written)} PNG files")
    for result in notes:
        typer.echo(f"  not drawn: {result.key}: {result.note}")


@models_app.command("show")
def models_show(
    identifier: str = typer.Argument(..., metavar="ID", help="Model folder name or 'latest'."),
) -> None:
    """Print a model's folder and its model card."""
    from stockforecast.models.registry import MODELS_DIR, ModelRegistryError, resolve

    try:
        path = resolve(MODELS_DIR, identifier)
    except ModelRegistryError as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Folder: {path}")
    typer.echo("Files: " + ", ".join(sorted(item.name for item in path.iterdir())))
    info_path = path / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    if info.get("eval_id"):
        rule = info.get("intervals", {})
        typer.echo(
            f"Evaluation: {info['eval_id']} (eval.md); intervals: {rule.get('method')}, "
            f"k {rule.get('k')}, min_residuals {rule.get('min_residuals')}"
        )
    else:
        typer.echo("Evaluation: none (run `report eval --model <id>`)")
    typer.echo("")
    typer.echo((path / "model_card.md").read_text(encoding="utf-8"))


@universe_app.command("check")
def universe_check(
    tickers_file: Path = typer.Option(
        PROJECT_ROOT / "configs" / "tickers.yaml", "--tickers-file", help="Tickers YAML to check."
    ),
    write: Path = typer.Option(
        PROJECT_ROOT / "configs" / "tickers_checked.yaml",
        "--write",
        help="Where to write the PASS/WARN copy.",
    ),
) -> None:
    """Check every ticker (SEC filer type, share classes, price history, sector); no store
    writes. Writes a copy with PASS/WARN entries only; exit code 1 if any FAIL."""
    config = load_settings()
    email = _require_edgar_email(config)
    entries = load_universe(tickers_file)
    today = date.today()
    grid = project_grid(config.settings, today)
    first_grid_date = grid[0].date if grid else last_complete_friday(today)
    min_sector_size = int(load_feature_config()["xs"]["min_sector_size"])
    typer.echo(
        f"Checking {len(entries)} tickers from {tickers_file} (first grid week "
        f"{first_grid_date}, stale after {7} days, xs.min_sector_size={min_sector_size})"
    )
    results = check_universe(
        entries,
        edgar_client=EdgarClient(
            email, max_requests_per_second=config.settings.edgar_max_requests_per_second
        ),
        price_client=YahooPriceClient(),
        data_dir=Path(config.settings.data_dir),
        today=today,
        first_grid_date=first_grid_date,
        price_buffer_days=config.settings.price_buffer_days,
        min_sector_size=min_sector_size,
        progress=ProgressPrinter(len(entries), "fail reasons", typer.echo),
        symbol_delay_seconds=config.settings.price_symbol_delay_seconds,
    )
    typer.echo("")
    width = max([len(check.ticker) for check in results] + [6])
    sector_width = max([len(check.sector) for check in results] + [6])
    typer.echo(f"{'ticker':<{width}}  {'sector':<{sector_width}}  status  reason")
    for check in results:
        typer.echo(
            f"{check.ticker:<{width}}  {check.sector:<{sector_width}}  "
            f"{check.status:<6}  {check.reason}"
        )
    typer.echo("")
    typer.echo("Per sector:")
    typer.echo(f"{'sector':<{sector_width}}  PASS  WARN  FAIL")
    for row in sector_totals(results):
        flag = ""
        if row["PASS"] + row["WARN"] < min_sector_size:
            flag = f"  <- fewer than {min_sector_size} passing"
        typer.echo(
            f"{row['sector']:<{sector_width}}  {row['PASS']:>4}  {row['WARN']:>4}  "
            f"{row['FAIL']:>4}{flag}"
        )
    status_counts = Counter(check.status for check in results)
    typer.echo(
        "Per status: "
        + ", ".join(f"{name}={status_counts.get(name, 0)}" for name in ("PASS", "WARN", "FAIL"))
        + f" (total {len(results)})"
    )
    text = checked_file_text(
        tickers_file.read_text(encoding="utf-8"), results, today, tickers_file.name
    )
    write.parent.mkdir(parents=True, exist_ok=True)
    write.write_text(text, encoding="utf-8")
    kept = len(results) - status_counts.get("FAIL", 0)
    typer.echo(f"Wrote {write} ({kept} tickers kept).")
    if status_counts.get("FAIL", 0):
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- predict

PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _predict_fetch(resolved: object, specs: list[object]) -> None:
    """Run the incremental fetchers for the requested tickers, macro and fed; score news.

    A missing key or a failing source is reported and skipped; the freshness section of
    each forecast then shows what is stored.
    """
    from stockforecast.features.sentiment import score_news as score_news_items

    settings = resolved.settings
    data_dir = Path(settings.data_dir)
    tickers = [spec.ticker for spec in specs]
    typer.echo(f"== fetch (incremental) for {', '.join(tickers)}, macro and fed ==")
    symbols = [("ticker", ticker) for ticker in tickers]
    symbols += sorted({("sector", spec.config.sector_etf.upper()) for spec in specs})
    symbols += [("global", benchmark.upper()) for benchmark in settings.benchmarks]
    symbols = list(dict.fromkeys(symbols))

    def secret(name: str) -> str | None:
        value = resolved.secrets.get(name)
        text = value.get_secret_value().strip() if value else ""
        return text or None

    def step(label: str, action: object) -> None:
        typer.echo(f"-- {label} --")
        try:
            action()
        except Exception as error:  # noqa: BLE001 - reported, the forecast states freshness
            typer.echo(f"  ERROR ({label}): {type(error).__name__}: {error}")

    with Store(data_dir) as store:

        def prices() -> None:
            start, end = _price_range(
                date.today(), sum(grid_lengths(settings, date.today())),
                settings.price_buffer_days,
            )
            if end < start:
                typer.echo("  no closed price dates in range")
                return
            _print_fetch_summaries(
                fetch_prices(
                    store, symbols, start, end, tiingo_api_key=secret("TIINGO_API_KEY"),
                    symbol_delay_seconds=settings.price_symbol_delay_seconds,
                )
            )

        def edgar() -> None:
            email = secret("SEC_USER_AGENT_EMAIL")
            if email is None:
                typer.echo("  skipped: SEC_USER_AGENT_EMAIL is not set")
                return
            start, end = _edgar_range(resolved)
            client = EdgarClient(
                email, max_requests_per_second=settings.edgar_max_requests_per_second
            )
            _print_edgar_summaries(
                fetch_edgar(
                    store, tickers, start, end, data_dir, load_concepts(), client,
                    cik_lists={spec.ticker: spec.config.ciks for spec in specs
                               if spec.config.ciks},
                )
            )

        def news() -> None:
            key = secret("FINNHUB_API_KEY")
            if key is None:
                typer.echo("  skipped: FINNHUB_API_KEY is not set")
                return
            start, end = _news_range(resolved)
            client = FinnhubClient(
                key, max_requests_per_minute=settings.finnhub_max_requests_per_minute
            )
            _print_news_summaries(
                fetch_news(
                    store, tickers, start, end, client, window_days=settings.news_window_days,
                    max_history_days=settings.news_max_history_days,
                    per_request_cap=settings.news_per_request_cap,
                )
            )

        def macro() -> None:
            key = secret("FRED_API_KEY")
            if key is None:
                typer.echo("  skipped: FRED_API_KEY is not set")
                return
            start, end = macro_range(
                fred_today(), *grid_lengths(settings, fred_today()),
                settings.macro_history_days_before_grid,
            )
            client = FredClient(key, max_requests_per_second=settings.fred_max_requests_per_second)
            for summary in fetch_macro(store, load_macro_series(), start, end, client):
                ranges = ", ".join(summary.ranges_fetched) if summary.ranges_fetched else "none"
                typer.echo(
                    f"global/{summary.series_id}: ranges fetched: {ranges}; rows written="
                    f"{summary.rows_written}"
                )
                for reason in [*summary.missing, *summary.errors]:
                    typer.echo(f"  {reason}")

        def fed() -> None:
            email = secret("SEC_USER_AGENT_EMAIL")
            if email is None:
                typer.echo("  skipped: SEC_USER_AGENT_EMAIL is not set")
                return
            start, end = macro_range(
                date.today(), *grid_lengths(settings, date.today()),
                settings.macro_history_days_before_grid,
            )
            summary = fetch_spf(store, start, end, SPFClient(email), data_dir / "cache")
            typer.echo(
                "  SPF: nothing to fetch" if summary.nothing_to_fetch else
                f"  SPF: releases due {', '.join(summary.releases_due) or 'none'}; rows written "
                f"{summary.rows_written}"
            )
            for reason in [*summary.missing, *summary.errors]:
                typer.echo(f"  {reason}")

        def score() -> None:
            feature_settings = load_feature_config()
            config = feature_settings["news"]
            scorer = None
            for ticker in tickers:
                pending = news_items_to_score(
                    store, ticker, str(config["model_revision"]), datetime.now(timezone.utc)
                )
                if not pending.empty and scorer is None:
                    scorer = _news_scorer(
                        str(config["model_id"]), str(config["model_revision"]),
                        int(config["batch_size"]), int(config["max_length"]),
                    )
                summary = score_news_items(
                    store, ticker,
                    scorer if scorer is not None else _NoPendingScorer(config),
                    feature_settings,
                )
                typer.echo(f"  {ticker}: headlines scored: {summary.items_scored}")

        step("fetch prices", prices)
        step("fetch edgar", edgar)
        step("fetch news", news)
        step("fetch macro", macro)
        step("fetch fed", fed)
        step("features score-news", score)


def _universe_feature_builder(store: Store, universe: list[object]) -> object:
    """Build every module (then xs) for the whole universe at one as_of (training code)."""

    def build(as_of_day: date) -> str:
        service = FeatureService(store)
        cutoff = grid_as_of(as_of_day)
        run_id = store.begin_run("predict: features build (one as_of)")
        rows = build_feature_values(
            store, service, universe, [(as_of_day, cutoff)], set(BUILD_MODULES), run_id
        )
        store.end_run(run_id, f"feature_rows={rows}")
        sectors = {item.ticker.upper(): item.sector for item in universe}
        run_id = store.begin_run("predict: features build-xs (one as_of)")
        xs = build_cross_section(
            store, service, sectors, set(XS_BASE_MODULES), run_id, as_of=cutoff
        )
        xs_rows = 0 if xs is None else xs.row_count
        store.end_run(run_id, f"xs_rows={xs_rows}")
        return (
            f"{rows} feature rows for {len(universe)} tickers + global, {xs_rows} xs rows "
            f"(as_of {cutoff:%Y-%m-%d %H:%M} UTC)"
        )

    return build


def _interval_pool(combined: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward combined forecasts with their realized y_total (the interval pool)."""
    if combined.empty:
        return pd.DataFrame(
            columns=["phase", "label_status", "label_available_time", "y_total",
                     "y_total_hat", "status"]
        )
    left = combined.assign(
        grid_date=combined["grid_date"].map(lambda value: pd.Timestamp(value).date())
    )[["ticker", "grid_date", "y_total_hat", "status"]]
    right = frame[["ticker", "grid_date", "phase", "label_status", "label_available_time",
                   "y_total"]]
    return left.merge(right, on=["ticker", "grid_date"], how="inner")


def _dataset_check(bundle: object, loaded: object, combined: pd.DataFrame, forecast: object) -> (
    list[str]
):
    """Compare with the saved model on the stored dataset row of the same (ticker, grid date)."""
    frame = loaded.frame
    rows = frame.loc[(frame["ticker"] == forecast.ticker) & (frame["grid_date"] == forecast.as_of)]
    if rows.empty:
        return [f"Dataset check: {forecast.as_of} is not a grid date of the latest dataset "
                f"({loaded.paths['dataset'].stem}) for {forecast.ticker}; nothing to compare."]
    stored = bundle.model.predict(rows, bundle.build_id).iloc[0]
    lines = []
    if pd.isna(stored["y_total_hat"]) or forecast.y_total_hat is None:
        lines.append("Dataset check: no forecast on one side (nothing to compare).")
    else:
        diff = abs(float(stored["y_total_hat"]) - forecast.y_total_hat)
        verdict = "identical" if diff == 0.0 else f"DIFFERS by {diff:.3e}"
        lines.append(
            f"Dataset check: the saved model on the stored dataset row "
            f"({loaded.paths['dataset'].stem}) gives y_total_hat "
            f"{float(stored['y_total_hat']):+.6f}; this prediction {forecast.y_total_hat:+.6f}: "
            f"{verdict}."
        )
    label_until = bundle.info.get("label_until")
    row = rows.iloc[0]
    if label_until and row["label_status"] == "OK" and pd.Timestamp(
        row["label_available_time"]
    ) <= pd.Timestamp(label_until):
        lines.append(
            "WARNING: this row's label was in the final model's training data (in-sample); "
            "its error says nothing about skill."
        )
    if not combined.empty:
        walk = combined.loc[
            (combined["ticker"] == forecast.ticker)
            & (combined["grid_date"].map(lambda v: pd.Timestamp(v).date()) == forecast.as_of)
        ]
        if len(walk) and not pd.isna(walk["y_total_hat"].iloc[0]):
            lines.append(
                f"Walk-forward (out-of-sample) combined prediction stored for this row: "
                f"y_total_hat {float(walk['y_total_hat'].iloc[0]):+.6f} [{walk['status'].iloc[0]}]"
            )
    return lines


def _model_label_until(model_ids: set[str]) -> dict[str, str]:
    """Training cutoff (info.json label_until) of each saved model that still exists."""
    from stockforecast.models.registry import MODELS_DIR

    result = {}
    for model_id in model_ids:
        info = Path(MODELS_DIR) / str(model_id) / "info.json"
        if info.is_file():
            until = json.loads(info.read_text(encoding="utf-8")).get("label_until")
            if until:
                result[str(model_id)] = until
    return result


def _predict_score() -> None:
    from stockforecast.infer.predict import score_log
    from stockforecast.infer.render import score_lines
    from stockforecast.train.dataset import price_context

    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    with Store(data_dir, read_only=True) as store:
        log = store.read_prediction_log()
        if log.empty:
            typer.echo("prediction_log is empty; run `python -m stockforecast predict TICKER`.")
            return
        try:
            context = price_context(store)
        except DatasetError as error:
            typer.echo(f"ERROR: {error}", err=True)
            raise typer.Exit(1) from error
        result = score_log(store, log, context, _model_label_until(set(log["model_id"])))
    typer.echo(
        f"prediction_log: {len(log)} prediction(s); stored SPY prices until "
        f"{_ts(context.latest_price_time)}"
    )
    for line in score_lines(result):
        typer.echo(line)


@app.command("predict")
def predict_command(
    tickers: list[str] = typer.Argument(
        ..., metavar="TICKER... | score", help="Tickers to forecast, or 'score' alone."
    ),
    model: str = typer.Option("latest", "--model", help="Model id or 'latest'."),
    as_of: str = typer.Option(
        "latest-grid", "--as-of", help="latest-grid (default) or a grid Friday YYYY-MM-DD."
    ),
    no_fetch: bool = typer.Option(False, "--no-fetch", help="Use stored data only."),
    sector: str | None = typer.Option(None, "--sector", help="Sector of an outside ticker."),
    sector_etf: str | None = typer.Option(
        None, "--sector-etf", help="Sector ETF of an outside ticker."
    ),
) -> None:
    """Forecast tickers with a saved model, with integrity, freshness and skill report.

    `predict score` scores logged predictions whose target week has passed.
    """
    from stockforecast.infer.predict import (
        PredictError,
        config_warnings,
        core_features,
        ensure_universe_features,
        feature_status_rows,
        load_bundle,
        log_row,
        make_forecasts,
        outside_feature_rows,
        prediction_frame,
        registry_problems,
        resolve_as_of,
        resolve_tickers,
        target_week,
    )
    from stockforecast.infer.render import markdown, terminal_lines
    from stockforecast.models.registry import MODELS_DIR, ModelRegistryError, resolve
    from stockforecast.settings import DEFAULT_CONFIG_DIR
    from stockforecast.train.dataset import config_hashes

    if [item.lower() for item in tickers] == ["score"]:
        _predict_score()
        return
    resolved = load_settings()
    data_dir = _store_dir_or_fail(resolved)
    registry = _dataset_registry()
    horizon = resolved.settings.horizon_weeks
    now = datetime.now(timezone.utc)
    try:
        as_of_day = resolve_as_of(as_of, now)
        specs = resolve_tickers(tickers, resolved.tickers, sector, sector_etf)
        path = resolve(MODELS_DIR, model)
    except (PredictError, ModelRegistryError) as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error
    bundle = load_bundle(path)
    problems = registry_problems(bundle, registry)
    if problems:
        typer.echo(
            "ERROR: the model uses features the current registry does not define; refusing "
            "to predict: " + "; ".join(problems),
            err=True,
        )
        raise typer.Exit(1)
    week_start, week_end = target_week(as_of_day, horizon)
    typer.echo(
        f"Model {bundle.model_id}; as_of {as_of_day} (cutoff {_ts(grid_as_of(as_of_day))}); "
        f"target week {week_start}..{week_end}"
    )
    for warning in config_warnings(bundle, config_hashes(DEFAULT_CONFIG_DIR)):
        typer.echo(warning)
    for spec in specs:
        if spec.outside:
            typer.echo(f"WARNING: {spec.ticker} is outside the training universe: the model "
                       "never saw this company")
    if no_fetch:
        typer.echo("--no-fetch: using stored data only.")
    else:
        _predict_fetch(resolved, specs)

    loaded = _load_dataset_or_fail(data_dir)
    universe = resolved.tickers
    universe_symbols = [item.ticker.upper() for item in universe]
    created_at = now.replace(microsecond=0)
    try:
        with Store(data_dir) as store:
            note = ensure_universe_features(
                store, universe_symbols, as_of_day, registry,
                _universe_feature_builder(store, universe),
            )
            typer.echo(f"Features: {note}")
            outside_rows = {}
            if any(spec.outside for spec in specs):
                service = FeatureService(store)
                sectors = {item.ticker.upper(): item.sector for item in universe}
                for spec in specs:
                    if spec.outside:
                        outside_rows[spec.ticker] = outside_feature_rows(
                            store, service, spec, as_of_day, sectors
                        )
            core, core_source = core_features(bundle, data_dir)
            frame = prediction_frame(
                store, specs, as_of_day, registry, horizon, core, outside_rows
            )
            status = feature_status_rows(store, specs, as_of_day)
            if outside_rows:
                status = pd.concat(
                    [status, *[
                        pd.DataFrame(rows).assign(ticker=ticker)
                        for ticker, rows in outside_rows.items()
                    ]],
                    ignore_index=True,
                )
            combined = store.read_combined_predictions()
            pool = _interval_pool(combined, loaded.frame)
            from stockforecast.features.macro import MACRO_SERIES

            forecasts = make_forecasts(
                store, bundle, specs, frame, status, registry, pool, core_source,
                list(MACRO_SERIES), now,
            )
            for forecast in forecasts:
                forecast.checks += _dataset_check(bundle, loaded, combined, forecast)
                if forecast.status != "OK":
                    continue
                inserted, stored = store.log_prediction(log_row(forecast, created_at))
                forecast.checks.append(
                    f"prediction_log: added {stored['prediction_id']}"
                    if inserted
                    else (
                        f"prediction_log: already logged as {stored['prediction_id']} (created "
                        f"{stored['created_at']}, y_total_hat {stored['y_total_hat']:+.6f}, "
                        f"price_hat {stored['price_hat']:.2f}); no new row"
                    )
                )
    except (PredictError, DatasetError) as error:
        typer.echo(f"ERROR: {error}", err=True)
        raise typer.Exit(1) from error

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{created_at:%Y%m%dT%H%M%SZ}"
    refused = False
    for forecast in forecasts:
        typer.echo("")
        for line in terminal_lines(forecast, horizon):
            typer.echo(line)
        base = PREDICTIONS_DIR / f"{stamp}_{forecast.ticker}"
        base.with_suffix(".md").write_text(markdown(forecast, horizon), encoding="utf-8")
        base.with_suffix(".json").write_text(
            json.dumps(forecast.to_json(), indent=2) + "\n", encoding="utf-8"
        )
        typer.echo(f"Wrote {base}.md and .json")
        refused = refused or forecast.status == "REFUSED"
    if refused:
        raise typer.Exit(1)


# --------------------------------------------------------------------------- refresh


@app.command("refresh")
def refresh_cli(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the steps and what each would fetch or rebuild."
    ),
    skip_fetch: bool = typer.Option(False, "--skip-fetch", help="Skip step 2 (fetch)."),
    no_train: bool = typer.Option(
        False, "--no-train", help="Skip training, evaluation and promotion (steps 5-7)."
    ),
    predict: str | None = typer.Option(
        None, "--predict", help="Comma-separated tickers to forecast with the promoted model."
    ),
) -> None:
    """Update data, features, dataset, models, evaluation and the prediction log.

    Steps: universe check; fetch prices/edgar/macro/fed/news; features score-news,
    build, build-xs (incremental); dataset build + leak-check; train modules/combine/
    final; report eval; promotion of models/latest.json; predict score (+ --predict).
    Stops at the first failure; exit code 0 only on full success. Logs go to
    logs/refresh_<UTC ts>.log and .json; data/refresh.lock prevents concurrent runs.
    """
    from stockforecast.models.registry import MODELS_DIR
    from stockforecast.refresh import (
        RefreshContext,
        RefreshOptions,
        refresh_command,
        summary_lines,
    )

    resolved = load_settings()
    data_dir = Path(resolved.settings.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    tickers = tuple(
        item.strip().upper() for item in (predict or "").split(",") if item.strip()
    )
    options = RefreshOptions(
        dry_run=dry_run, skip_fetch=skip_fetch, no_train=no_train, predict=tickers
    )
    context = RefreshContext(
        echo=typer.echo,
        models_dir=MODELS_DIR,
        data_dir=data_dir,
        summarize=lambda result: summary_lines(result, MODELS_DIR, data_dir),
    )
    code = refresh_command(options, context)
    if code:
        raise typer.Exit(code)
