"""When stored facts arrived: fetch-time metadata for incremental feature builds.

An incremental build must know whether a stored feature row could have seen
every fact visible at its cutoff. A row computed at ``computed_at`` for cutoff
``as_of`` is stale when some observation has ``fetched_at > computed_at`` and
``available_time <= as_of`` (late-arriving history, a newly added ticker, a
newly fetched vintage). This module returns those arrivals grouped by fetch run
(one group per scope, key and run): within a group the latest fetched_at and
the earliest available_time are kept, which can only over-report staleness,
never hide it.

FinBERT scores (news_sentiment) are derived but change news features, so their
arrivals are reported the same way, keyed by the news item's availability.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from stockforecast.asof.news import NEWS_DATASET, NEWS_FIELD_PREFIX
from stockforecast.store import Store

ARRIVAL_COLUMNS = ["scope", "key", "fetched_at", "available_time"]
# Series metadata (titles, last-updated stamps): never a feature input.
NON_INPUT_DATASETS = ("fred_meta",)


def _naive(value: datetime) -> datetime:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.to_pydatetime()


def observation_arrivals(store: Store, since: datetime) -> pd.DataFrame:
    """Observation groups fetched after ``since``: scope, key, fetched_at (max), available_time
    (min), one row per (scope, key, fetch run). Times are naive UTC."""
    return store.connection.execute(
        """
        SELECT scope, key, MAX(fetched_at) AS fetched_at, MIN(available_time) AS available_time
        FROM observations
        WHERE fetched_at > ? AND dataset NOT IN (SELECT unnest(?))
        GROUP BY scope, key, run_id
        """,
        [_naive(since), list(NON_INPUT_DATASETS)],
    ).fetchdf()


def sentiment_arrivals(store: Store, since: datetime, model_revision: str) -> pd.DataFrame:
    """Headline scores written after ``since`` (pinned revision), per ticker and minute:
    scope 'ticker', key, fetched_at = max scored_at, available_time = min availability of
    the scored news items."""
    if not store._has_table("news_sentiment"):  # noqa: SLF001 - store-internal helper
        return pd.DataFrame(columns=ARRIVAL_COLUMNS)
    return store.connection.execute(
        f"""
        SELECT 'ticker' AS scope, s.ticker AS key, MAX(s.scored_at) AS fetched_at,
               MIN(o.available_time) AS available_time
        FROM news_sentiment s
        JOIN observations o
          ON o.scope = 'ticker' AND o.dataset = '{NEWS_DATASET}' AND o.key = s.ticker
         AND o.field = '{NEWS_FIELD_PREFIX}' || s.news_id
        WHERE s.scored_at > ? AND s.model_revision = ?
        GROUP BY s.ticker, date_trunc('minute', s.scored_at)
        """,
        [_naive(since), model_revision],
    ).fetchdf()


__all__ = ["ARRIVAL_COLUMNS", "observation_arrivals", "sentiment_arrivals"]
