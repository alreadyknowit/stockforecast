"""Read-only access to stored feature values and price recency for train/ code.

Feature values are derived rows that already carry their own ``as_of`` cutoff;
this module only reads them so that modeling code never opens DuckDB itself.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from stockforecast.asof.visible import latest_known
from stockforecast.store import Store


def stored_feature_values(store: Store, tickers: list[str] | None = None) -> pd.DataFrame:
    """Return stored feature_values rows (optionally for some tickers), never filled."""
    values = store.read_feature_values()
    if tickers is not None and not values.empty:
        wanted = {item.upper() for item in tickers}
        values = values.loc[values["ticker"].isin(wanted)]
    return values.reset_index(drop=True)


def latest_available_time(
    store: Store,
    scope: str,
    dataset: str,
    key: str,
    field: str,
    now: datetime | None = None,
) -> datetime | None:
    """Return the available_time (UTC-aware) of the latest stored observation of a field."""
    cutoff = now or datetime.now(timezone.utc)
    rows = latest_known(store, cutoff, scope, dataset, key, field=field)
    if rows.empty:
        return None
    value = pd.Timestamp(rows["available_time"].iloc[0]).to_pydatetime()
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


__all__ = ["latest_available_time", "stored_feature_values"]
