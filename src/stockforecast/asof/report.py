"""Read-only, data-driven point-in-time availability summaries."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

import pandas as pd

from stockforecast.asof.visible import latest_known, ledger_status, visible_observations
from stockforecast.calendar_utils import grid_as_of, weekly_grid
from stockforecast.ingest.edgar import FACT_DATASET, FILING_DATASET
from stockforecast.ingest.fred import FRED_DATASET, FRED_META_DATASET
from stockforecast.ingest.news import NEWS_DATASET
from stockforecast.ingest.prices import DATASET as PRICE_DATASET
from stockforecast.ingest.spf import SPF_DATASET
from stockforecast.store import Store

NONE = "NONE"
SEP_SERIES_IDS = frozenset({"FEDTARMD", "FEDTARMDLR", "FEDTARCTM", "FEDTARCTMLR"})


def parse_as_of(value: str) -> datetime:
    """Parse an ISO date or timestamp, treating bare dates as 21:00 UTC."""
    try:
        if "T" not in value and " " not in value:
            return datetime.combine(date.fromisoformat(value), datetime.min.time()).replace(
                hour=21, tzinfo=timezone.utc
            )
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("as_of must be YYYY-MM-DD or YYYY-MM-DDTHH:MM") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def discover_identities(
    store: Store, ticker: str, sector_key: str | None = None
) -> list[tuple[str, str, str]]:
    """Discover all observation and ledger identities applicable to a ticker."""
    identities = store.connection.execute(
        """
        SELECT scope, dataset, key FROM observations
        WHERE (scope = 'ticker' AND upper(key) = upper(?))
           OR (scope = 'sector' AND upper(key) = upper(?))
           OR scope = 'global'
        UNION
        SELECT scope, dataset, key FROM coverage
        WHERE (scope = 'ticker' AND upper(key) = upper(?))
           OR (scope = 'sector' AND upper(key) = upper(?))
           OR scope = 'global'
        ORDER BY scope, dataset, key
        """,
        [ticker, sector_key or "", ticker, sector_key or ""],
    ).fetchall()
    return [(str(scope), str(dataset), str(key)) for scope, dataset, key in identities]


def _value_text(row: Any) -> str:
    if row.value_num is not None:
        return str(row.value_num)
    return str(row.value_text)


def _ledger_summary(segments: list[Any]) -> str:
    return " | ".join(
        f"{item.status} {item.start}..{item.end}" + (f" ({item.reason})" if item.reason else "")
        for item in segments
    )


def availability_show(
    store: Store,
    ticker: str,
    as_of: datetime,
    *,
    sector_key: str | None = None,
    dataset: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Build the per-identity as-of view shown by ``asof show``."""
    if as_of.tzinfo is None:
        raise ValueError("as_of must be a timezone-aware datetime")
    cutoff = as_of.astimezone(timezone.utc)
    identities = discover_identities(store, ticker, sector_key)
    if dataset is not None:
        identities = [identity for identity in identities if identity[1] == dataset]
    rows: list[dict[str, Any]] = []
    for scope, dataset_name, key in identities:
        visible = visible_observations(store, cutoff, scope=scope, dataset=dataset_name, key=key)
        if (
            visible.empty
            and not store.connection.execute(
                "SELECT 1 FROM coverage WHERE scope = ? AND dataset = ? AND key = ? LIMIT 1",
                [scope, dataset_name, key],
            ).fetchone()
        ):
            continue
        latest_available = (
            visible.loc[visible["available_time"].idxmax()] if not visible.empty else None
        )
        event_latest = visible["event_time"].max() if not visible.empty else None
        coverage_start = store.connection.execute(
            "SELECT MIN(range_start) FROM coverage WHERE scope = ? AND dataset = ? AND key = ?",
            [scope, dataset_name, key],
        ).fetchone()[0]
        end_day = cutoff.date()
        start_day = (
            min(coverage_start, end_day)
            if coverage_start is not None and coverage_start <= end_day
            else end_day - timedelta(days=83)
        )
        segments = ledger_status(store, scope, dataset_name, key, start_day, end_day)
        latest_values = ""
        if scope == "global" and not visible.empty:
            latest_by_field = latest_known(store, cutoff, scope, dataset_name, key)
            latest_values = "; ".join(
                f"{row.field}={_value_text(row)} (age={row.age_days:.2f}d)"
                for row in latest_by_field.itertuples(index=False)
            )
        latest_filings = NONE
        if scope == "ticker" and not visible.empty:
            filing_rows = visible[
                visible["field"]
                .str.split(":", n=1)
                .str[0]
                .str.upper()
                .isin({"10-K", "10-K/A", "10-Q", "10-Q/A"})
            ].copy()
            if not filing_rows.empty:
                filing_rows["form"] = filing_rows["field"].str.split(":", n=1).str[0].str.upper()
                filing_rows["form"] = filing_rows["form"].str.replace("/A", "", regex=False)
                latest_forms = (
                    filing_rows.sort_values(["form", "available_time"])
                    .groupby("form", as_index=False, sort=True)
                    .tail(1)
                )
                latest_filings = "; ".join(
                    f"{row.form}={row.available_time}"
                    for row in latest_forms.sort_values("form").itertuples(index=False)
                )
        rows.append(
            {
                "scope": scope,
                "dataset": dataset_name,
                "key": key,
                "visible_rows": len(visible),
                "latest_event_time": event_latest if event_latest is not None else NONE,
                "latest_available_time": (
                    latest_available.available_time if latest_available is not None else NONE
                ),
                "age_days": (
                    float(latest_available.age_days) if latest_available is not None else NONE
                ),
                "ledger_status": _ledger_summary(segments),
                "latest_known_values": latest_values,
                "latest_filings": latest_filings,
            }
        )
    result = pd.DataFrame(
        rows,
        columns=[
            "scope",
            "dataset",
            "key",
            "visible_rows",
            "latest_event_time",
            "latest_available_time",
            "age_days",
            "ledger_status",
            "latest_known_values",
            "latest_filings",
        ],
    )
    if limit is not None:
        result = result.head(limit).reset_index(drop=True)
    return result


def _family(
    scope: str,
    dataset: str,
    key: str,
    configured_macro_ids: set[str],
    sep_keys: set[str],
) -> str | None:
    series_id = key.upper()
    if dataset == NEWS_DATASET and scope == "ticker":
        return "news"
    if dataset == FRED_DATASET and scope == "global" and series_id in sep_keys:
        return "sep"
    if dataset == FRED_DATASET and scope == "global" and series_id in configured_macro_ids:
        return "macro"
    if dataset == SPF_DATASET and scope == "global":
        return "spf"
    if dataset == FILING_DATASET and scope == "ticker":
        return "filings"
    if dataset == FACT_DATASET and scope == "ticker":
        return "fundamentals"
    if dataset == PRICE_DATASET and scope in {"ticker", "sector", "global"}:
        return "price"
    return None


def _visible_for_report(
    store: Store,
    cutoff: datetime,
    ticker: str,
    sector_key: str | None,
) -> pd.DataFrame:
    frames = [visible_observations(store, cutoff, scope="global")]
    frames.append(visible_observations(store, cutoff, scope="ticker", key=ticker))
    if sector_key:
        frames.append(visible_observations(store, cutoff, scope="sector", key=sector_key))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _age_text(value: Any) -> float | str:
    return round(float(value), 2) if value is not None else NONE


def _latest_row(frame: pd.DataFrame, by: str) -> Any | None:
    if frame.empty:
        return None
    return frame.sort_values([by, "available_time"]).iloc[-1]


def _survey_label(row: Any) -> str:
    if row is None:
        return NONE
    if isinstance(row.value_text, str):
        try:
            metadata = json.loads(row.value_text)
        except (TypeError, ValueError):
            metadata = {}
        if isinstance(metadata, dict) and metadata.get("survey"):
            return str(metadata["survey"])
    return str(row.event_time)


def _safe_column(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unknown"


def availability_report(
    store: Store,
    ticker: str,
    grid_dates: Iterable[date],
    *,
    sector_key: str | None = None,
    configured_macro_series: Iterable[Any] = (),
) -> pd.DataFrame:
    """Build one non-imputed availability row for each requested weekly date."""
    macro_series = list(configured_macro_series)
    configured_ids = {str(item.id).upper() for item in macro_series}
    sep_keys = SEP_SERIES_IDS & configured_ids
    macro_ids = configured_ids - sep_keys
    identities = discover_identities(store, ticker, sector_key)
    dataset_families: dict[str, set[str]] = {}
    for scope, dataset, key in identities:
        if dataset == FRED_META_DATASET:
            continue
        family = _family(scope, dataset, key, macro_ids, sep_keys)
        if family:
            dataset_families.setdefault(dataset, set()).add(family)
    has_news = any("news" in families for families in dataset_families.values())

    result_rows: list[dict[str, Any]] = []
    for grid_date in grid_dates:
        cutoff = grid_as_of(grid_date)
        visible = _visible_for_report(store, cutoff, ticker.upper(), sector_key)
        visible = visible.loc[visible["dataset"] != FRED_META_DATASET].copy()
        if visible.empty:
            visible["_family"] = pd.Series(dtype="object")
        else:
            visible["_family"] = [
                _family(row.scope, row.dataset, row.key, macro_ids, sep_keys)
                for row in visible.itertuples(index=False)
            ]
        row: dict[str, Any] = {"grid_date": grid_date.isoformat()}

        price = visible[
            (visible["_family"] == "price")
            & (visible["scope"] == "ticker")
            & (visible["key"].str.upper() == ticker.upper())
        ]
        latest_price = _latest_row(price, "event_time")
        row["price_latest_trading_date"] = (
            pd.Timestamp(latest_price.event_time).date().isoformat()
            if latest_price is not None
            else NONE
        )
        row["price_age_days"] = (
            _age_text(latest_price.age_days) if latest_price is not None else NONE
        )

        filings = visible[
            (visible["_family"] == "filings")
            & (visible["scope"] == "ticker")
            & (visible["key"].str.upper() == ticker.upper())
        ].copy()
        if filings.empty:
            row["fundamentals_latest_filing_available_time"] = NONE
            row["fundamentals_age_days"] = NONE
            row["filings_8k_form4_12w"] = NONE
        else:
            forms = filings["field"].str.split(":", n=1).str[0].str.upper()
            fundamental_filings = filings.loc[forms.isin({"10-K", "10-K/A", "10-Q", "10-Q/A"})]
            latest_filing = _latest_row(fundamental_filings, "available_time")
            row["fundamentals_latest_filing_available_time"] = (
                str(latest_filing.available_time) if latest_filing is not None else NONE
            )
            row["fundamentals_age_days"] = (
                _age_text(latest_filing.age_days) if latest_filing is not None else NONE
            )
            count_forms = forms.isin({"8-K", "8-K/A", "4", "4/A"})
            recent = filings["available_time"].ge(cutoff.replace(tzinfo=None) - timedelta(weeks=12))
            row["filings_8k_form4_12w"] = int((count_forms & recent).sum())

        macro = visible[
            (visible["_family"] == "macro")
            & (visible["scope"] == "global")
            & visible["key"].str.upper().isin(macro_ids)
        ]
        if not macro.empty:
            latest_by_series = (
                macro.sort_values(["key", "event_time", "available_time"])
                .groupby("key", as_index=False, sort=False)
                .tail(1)
            )
        else:
            latest_by_series = macro
        if latest_by_series.empty:
            row["macro_fresh_series"] = NONE
            row["macro_configured_series"] = len(macro_ids)
        else:
            fresh = int((latest_by_series["age_days"] <= 7).sum())
            row["macro_fresh_series"] = f"{fresh}/{len(macro_ids)}"
            row["macro_configured_series"] = len(macro_ids)

        spf = visible[(visible["_family"] == "spf") & (visible["scope"] == "global")]
        latest_spf = _latest_row(spf, "available_time")
        row["spf_latest_survey"] = _survey_label(latest_spf)
        row["spf_age_days"] = _age_text(latest_spf.age_days) if latest_spf is not None else NONE

        sep = visible[(visible["_family"] == "sep") & (visible["scope"] == "global")]
        latest_sep = _latest_row(sep, "available_time")
        row["sep_latest_vintage"] = (
            str(latest_sep.available_time) if latest_sep is not None else NONE
        )
        row["sep_age_days"] = _age_text(latest_sep.age_days) if latest_sep is not None else NONE

        if has_news:
            news = visible[
                (visible["_family"] == "news")
                & (visible["scope"] == "ticker")
                & (visible["key"].str.upper() == ticker.upper())
            ]
            if news.empty:
                row["news_count_4w"] = NONE
            else:
                last_four_weeks = news["available_time"].ge(
                    cutoff.replace(tzinfo=None) - timedelta(weeks=4)
                )
                article_ids = news.loc[last_four_weeks, "field"].str.rsplit(":", n=1).str[-1]
                row["news_count_4w"] = int(article_ids.nunique())

        for dataset in sorted({item[1] for item in identities} - {FRED_META_DATASET}):
            column = f"dataset_{_safe_column(dataset)}_visible_rows"
            dataset_rows = visible[visible["dataset"] == dataset]
            row[column] = len(dataset_rows) if not dataset_rows.empty else NONE
        result_rows.append(row)

    base_columns = [
        "grid_date",
        "price_latest_trading_date",
        "price_age_days",
        "fundamentals_latest_filing_available_time",
        "fundamentals_age_days",
        "filings_8k_form4_12w",
        "macro_fresh_series",
        "macro_configured_series",
        "spf_latest_survey",
        "spf_age_days",
        "sep_latest_vintage",
        "sep_age_days",
    ]
    if has_news:
        base_columns.append("news_count_4w")
    dynamic_columns = sorted({key for row in result_rows for key in row if key not in base_columns})
    return pd.DataFrame(result_rows, columns=base_columns + dynamic_columns)


def availability_none_summary(report: pd.DataFrame) -> dict[str, int]:
    """Count grid dates with no visible values by availability family."""
    families = {
        "price": ["price_latest_trading_date", "price_age_days"],
        "fundamentals": [
            "fundamentals_latest_filing_available_time",
            "fundamentals_age_days",
            "filings_8k_form4_12w",
        ],
        "macro": ["macro_fresh_series"],
        "SPF": ["spf_latest_survey", "spf_age_days"],
        "SEP": ["sep_latest_vintage", "sep_age_days"],
        "news": ["news_count_4w"],
    }
    summary: dict[str, int] = {}
    for family, columns in families.items():
        actual = [column for column in columns if column in report.columns]
        if actual:
            summary[family] = int(report[actual].eq(NONE).all(axis=1).sum())
    return summary


def default_availability_grid(
    today: date, warmup_weeks: int, window_weeks: int, step_weeks: int
) -> list[date]:
    """Select every Nth date from the configured Friday grid."""
    if step_weeks <= 0:
        raise ValueError("step_weeks must be greater than zero")
    return [item.date for item in weekly_grid(today, warmup_weeks, window_weeks)[::step_weeks]]


__all__ = [
    "availability_none_summary",
    "availability_report",
    "availability_show",
    "default_availability_grid",
    "discover_identities",
    "parse_as_of",
]
