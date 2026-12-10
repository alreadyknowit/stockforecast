"""In-memory point-in-time panels for repeated as-of feature evaluation."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd

from stockforecast.asof.ledger import LedgerView
from stockforecast.asof.returns import TotalReturnIndex, build_total_return_index
from stockforecast.store import Store


class AsOfPanel:
    """Load one observation identity once and expose visible vintages by cutoff."""

    def __init__(
        self,
        store: Store,
        scope: str,
        dataset: str,
        key: str,
        field_prefix: str | None = None,
    ) -> None:
        self.scope = scope
        self.dataset = dataset
        self.key = key
        self.field_prefix = field_prefix
        self._rows = store.query_observations(scope=scope, dataset=dataset, key=key)
        if field_prefix is not None and not self._rows.empty:
            self._rows = self._rows.loc[
                self._rows["field"].astype(str).str.startswith(field_prefix)
            ].copy()

    def at(self, as_of: datetime | date) -> pd.DataFrame:
        """Return rows equivalent to ``visible_observations`` for this identity."""
        cutoff = _utc_naive(as_of)
        if self._rows.empty:
            return self._rows.copy().assign(age_days=pd.Series(dtype="float64"))
        visible = self._rows.loc[self._rows["available_time"] <= cutoff].copy()
        if visible.empty:
            return visible.assign(age_days=pd.Series(dtype="float64"))
        identity = ["scope", "dataset", "key", "field", "event_time"]
        visible = visible.sort_values(
            [*identity, "available_time", "fetched_at", "observation_id"],
            kind="mergesort",
        ).drop_duplicates(identity, keep="last")
        visible["age_days"] = (
            cutoff - pd.to_datetime(visible["available_time"])
        ).dt.total_seconds() / 86400.0
        return visible.sort_values(
            ["scope", "dataset", "key", "field", "event_time", "available_time"],
            kind="mergesort",
        ).reset_index(drop=True)

    def split_rescaling_rows(self, after: date) -> pd.DataFrame:
        """Return split factors used only to undo provider retroactive price scaling.

        Future split actions are not exposed as model facts. The valuation layer
        may multiply a split-adjusted close by these ratios solely to reconstruct
        its actual share basis, as specified for market-cap calculations.
        """
        if self.dataset != "price_daily":
            raise ValueError("split rescaling metadata is only available for price_daily")
        if self._rows.empty:
            return self._rows.copy()
        rows = self._rows.loc[
            self._rows["field"].eq("split_ratio")
            & (pd.to_datetime(self._rows["event_time"]).dt.date > after)
        ].copy()
        if rows.empty:
            return rows
        identity = ["scope", "dataset", "key", "field", "event_time"]
        return (
            rows.sort_values(
                [*identity, "available_time", "fetched_at", "observation_id"],
                kind="mergesort",
            )
            .drop_duplicates(identity, keep="last")
            .reset_index(drop=True)
        )


    def total_return_index(
        self,
        as_of: datetime | date,
        start: date | None = None,
        end: date | None = None,
        calendar: list[date] | None = None,
        ledger: LedgerView | None = None,
    ) -> TotalReturnIndex:
        """Total-return index from rows visible at ``as_of`` (see ``asof.returns``).

        ``start`` defaults to the first visible row, ``end`` to the as_of date.
        Split rows with later ex-dates are read only to undo the provider's
        rescaling of the visible closes, never as facts.
        """
        if self.dataset != "price_daily":
            raise ValueError("a total-return index needs price_daily rows")
        rows = self.at(as_of)
        cutoff = _utc_naive(as_of)
        if end is None:
            end = cutoff.date()
        if start is None:
            start = (
                pd.Timestamp(rows["event_time"].min()).date() if not rows.empty else end
            )
        return build_total_return_index(
            self.key,
            rows,
            start,
            end,
            split_rows=self.split_rescaling_rows(min(end, cutoff.date())),
            calendar=calendar,
            ledger=ledger,
        )


def _utc_naive(value: datetime | date) -> datetime:
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, datetime.min.time(), tzinfo=timezone.utc)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("as_of must be a timezone-aware datetime or a date")
    return value.astimezone(timezone.utc).replace(tzinfo=None)


__all__ = ["AsOfPanel"]
