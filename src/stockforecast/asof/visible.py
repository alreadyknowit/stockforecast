"""SQL-backed point-in-time observation lookups."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from stockforecast.store import Store


@dataclass(frozen=True)
class Segment:
    """One inclusive date interval and its coverage-ledger state."""

    start: date
    end: date
    status: str
    reason: str | None = None


@dataclass
class AsOfResult:
    """Visible observations together with coverage explaining gaps."""

    data: pd.DataFrame
    ledger: list[Segment]


def _utc_naive(as_of: datetime) -> datetime:
    if not isinstance(as_of, datetime) or as_of.tzinfo is None:
        raise ValueError("as_of must be a timezone-aware datetime")
    return as_of.astimezone(timezone.utc).replace(tzinfo=None)


def _base_filters(
    *,
    scope: str | None,
    dataset: str | None,
    key: str | None,
    field: str | None,
    field_prefix: str | None,
    event_from: date | None,
    event_to: date | None,
) -> tuple[list[str], list[Any]]:
    filters: list[str] = []
    parameters: list[Any] = []
    for column, value in (
        ("scope", scope),
        ("dataset", dataset),
        ("key", key),
        ("field", field),
    ):
        if value is not None:
            filters.append(f"{column} = ?")
            parameters.append(value)
    if field_prefix is not None:
        filters.append("starts_with(field, ?)")
        parameters.append(field_prefix)
    if event_from is not None:
        filters.append("event_time >= ?")
        parameters.append(pd.Timestamp(event_from).date())
    if event_to is not None:
        filters.append("event_time <= ?")
        parameters.append(pd.Timestamp(event_to).date())
    return filters, parameters


def _visible_query(filters: list[str], *, latest_event: bool) -> str:
    where = f" AND {' AND '.join(filters)}" if filters else ""
    query = f"""
        WITH vintage_ranked AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY scope, dataset, key, field, event_time
                ORDER BY available_time DESC, fetched_at DESC, observation_id DESC
            ) AS vintage_rank
            FROM observations
            WHERE available_time <= ? {where}
        ), visible AS (
            SELECT * EXCLUDE (vintage_rank)
            FROM vintage_ranked
            WHERE vintage_rank = 1
        )
    """
    if latest_event:
        query += """
            , event_ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY scope, dataset, key, field
                    ORDER BY event_time DESC, available_time DESC,
                             fetched_at DESC, observation_id DESC
                ) AS event_rank
                FROM visible
            )
            SELECT * EXCLUDE (event_rank),
                   (epoch(?::TIMESTAMP) - epoch(available_time)) / 86400.0 AS age_days
            FROM event_ranked
            WHERE event_rank = 1
            ORDER BY scope, dataset, key, field
        """
    else:
        query += """
            SELECT *,
                   (epoch(?::TIMESTAMP) - epoch(available_time)) / 86400.0 AS age_days
            FROM visible
            ORDER BY scope, dataset, key, field, event_time, available_time
        """
    return query


def visible_observations(
    store: Store,
    as_of: datetime,
    scope: str | None = None,
    dataset: str | None = None,
    key: str | None = None,
    field: str | None = None,
    field_prefix: str | None = None,
    event_from: date | None = None,
    event_to: date | None = None,
) -> pd.DataFrame:
    """Return the latest visible vintage for each observation identity."""
    cutoff = _utc_naive(as_of)
    filters, parameters = _base_filters(
        scope=scope,
        dataset=dataset,
        key=key,
        field=field,
        field_prefix=field_prefix,
        event_from=event_from,
        event_to=event_to,
    )
    return store.connection.execute(
        _visible_query(filters, latest_event=False), [cutoff, *parameters, cutoff]
    ).fetchdf()


def latest_known(
    store: Store,
    as_of: datetime,
    scope: str,
    dataset: str,
    key: str,
    field: str | None = None,
    field_prefix: str | None = None,
) -> pd.DataFrame:
    """Return each field's latest event known as of a cutoff, without inventing rows."""
    cutoff = _utc_naive(as_of)
    filters, parameters = _base_filters(
        scope=scope,
        dataset=dataset,
        key=key,
        field=field,
        field_prefix=field_prefix,
        event_from=None,
        event_to=None,
    )
    return store.connection.execute(
        _visible_query(filters, latest_event=True), [cutoff, *parameters, cutoff]
    ).fetchdf()


def ledger_status(
    store: Store,
    scope: str,
    dataset: str,
    key: str,
    start: date,
    end: date,
) -> list[Segment]:
    """Return coverage-ledger segments, including ranges never attempted."""
    if start > end:
        raise ValueError("start must be on or before end")
    return [
        Segment(start=left, end=right, status=status, reason=reason)
        for left, right, status, reason in store.coverage_segments(
            scope, dataset, key, start, end
        )
    ]


__all__ = [
    "AsOfResult",
    "Segment",
    "latest_known",
    "ledger_status",
    "visible_observations",
]
